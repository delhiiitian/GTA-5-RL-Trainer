"""Remote Gymnasium environment on System B: 4-axis actions (steer, throttle, handbrake, fire) + task commands."""

from __future__ import annotations

import math
import socket
import os
import time
from collections import deque
from typing import Any, Callable, Optional

import gymnasium as gym
from pathlib import Path

import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

import random

from compute_brain.reward_engine import LocalRewardEngine
from compute_brain.scoreboard import ScoreBoard
from compute_brain.tasks import TASKS, TaskManager, task_one_hot_index
from shared.activities import ACTIVITY_SLOTS, ActivityRegistry
from shared.constraints import ConstraintSet
from shared.frame_profiles import FrameProfile, get_profile
from compute_brain.reward_matrix import REWARD_VEC_DIM, RewardMatrix, reward_vector
from shared.telemetry_schema import TELE_DIM, tele_array
from shared.rl_protocol import (
    hold_from_output,
    DEFAULT_RL_PORT,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    RLAction,
    TransportKind,
    clamp_float,
    configure_tcp_socket,
    pack_action,
    tcp_recv_packet,
    tcp_send_packet,
    unpack_observation,
    zmq_available,
)


class ServerConnectionLost(ConnectionError):
    """The Game PC server became unreachable (Wi-Fi off, server closed, timeout). Recovery already attempted."""


# Anything that means the socket/stream is no longer usable
_NET_ERRORS = (OSError, EOFError, ValueError)

VEC_BASE_DIM = 29
VEC_ACTIVITY_SLOTS = ACTIVITY_SLOTS  # one-hot of the chosen activity (a new activity takes a free slot: the size never changes)
VEC_LAST_ACTION_DIM = 6  # what the agent / human did in the previous decision (cheap short-term memory)
VEC_OBS_DIM = VEC_BASE_DIM + VEC_ACTIVITY_SLOTS + VEC_LAST_ACTION_DIM
DRILL_STAND_SEC = 25.0
DRILL_MOVE_SEC = 3.0
HIST_STEPS = 8  # decisions remembered (a GRU reads them)
HIST_DIM = 16
_OBJECTIVES = ("balanced", "calm", "rogue")


def build_vec_obs(
    raw: Optional[dict[str, Any]],
    objective: str,
    task: str = "free",
    recent_damage: float = 0.0,
    signals: Optional[dict[str, float]] = None,
    activity_id: int = 0,
    last_action: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compact telemetry vector fed next to the image (no map coordinates -> no memorisation).

    idx: 0 speed | 1 heading_diff | 2 road_dist | 3 on_road | 4 in_vehicle | 5 wanted | 6 nearest_veh |
    7 nearest_road | 8-10 objective one-hot | 11 stars_flashing | 12 nearest_cop_dist | 13 cop_angle |
    14 cops_nearby | 15 player_health | 16 has_gun | 17 nearest_ped_dist | 18 ped_angle |
    19 nearest vehicle angle (-1..1, camera-relative) | 20 its speed (/15 m/s) | 21 free distance ahead (walls) | 22 side with more room | 23 recent damage taken (decaying: 'I am being hit') |
    24 vehicle damage (0 healthy .. 1 dead) | 25 SMOKE level (0 until health < 400, then up to 1) |
    26 crashes in this vehicle (/5) | 27 what leaving the car would still cost (1 right after boarding, 0 after 3 min) |
    28 time on foot vs the free budget (/2) | 29-60 ACTIVITY one-hot (32 slots) | 61-66 previous action (6)
    """
    v = np.zeros(VEC_OBS_DIM, dtype=np.float32)
    raw = raw or {}

    def f(key: str, default: float = 0.0) -> float:
        try:
            val = raw.get(key, default)
            return float(default if val is None else val)
        except (TypeError, ValueError):
            return default

    def far(key: str, scale: float) -> float:
        d = f(key, -1.0)
        return 1.0 if d < 0.0 else min(d, scale) / scale

    v[0] = min(f("speed") / 25.0, 2.0)
    v[1] = max(-1.0, min(1.0, f("heading_diff") / 180.0))
    v[2] = min(max(f("road_dist"), 0.0), 20.0) / 10.0
    v[3] = 1.0 if raw.get("on_road", False) else 0.0
    v[4] = 1.0 if raw.get("in_vehicle", True) else 0.0
    v[5] = min(max(f("wanted_level"), 0.0), 5.0) / 5.0
    v[6] = far("nearest_veh_dist", 50.0)
    v[7] = far("nearest_road_dist", 50.0)
    if objective in _OBJECTIVES:
        v[8 + _OBJECTIVES.index(objective)] = 1.0
    v[11] = 1.0 if raw.get("stars_flashing", False) else 0.0
    v[12] = far("nearest_cop_dist", 80.0)
    v[13] = max(-1.0, min(1.0, f("nearest_cop_angle") / 180.0))
    v[14] = min(max(f("cops_nearby"), 0.0), 5.0) / 5.0
    v[15] = max(0.0, min(f("player_health", 200.0), 200.0)) / 200.0
    v[16] = 1.0 if raw.get("has_gun", False) else 0.0
    v[17] = far("nearest_ped_dist", 30.0)
    v[18] = max(-1.0, min(1.0, f("nearest_ped_angle") / 180.0))
    # 21 / 22: WALLS. 21 = free distance straight ahead (0 = wall in the face, 1 = 30 m free); 22 = which side has more room (+1 right ... -1 left).
    # (these two slots used to hold the foot / evade task flag, which the activity one-hot already says)
    if raw.get("clear_front") is not None:
        cf, cl, cr = (max(0.0, min(30.0, f(k, 30.0))) for k in ("clear_front", "clear_left", "clear_right"))
        v[21] = cf / 30.0
        v[22] = (cr - cl) / 30.0
    else:
        v[21] = 1.0
    # 19 / 20: WHERE the nearest usable vehicle is (side relative to the camera) and whether it is moving: a parked car is worth walking to
    if f("nearest_veh_dist", -1.0) >= 0.0:
        v[19] = max(-1.0, min(1.0, f("nearest_veh_angle") / 180.0))
        v[20] = max(0.0, min(1.0, f("nearest_veh_speed", 0.0) / 15.0))
    v[23] = max(0.0, min(1.0, float(recent_damage)))
    sg = signals or {}
    v[24] = float(sg.get("veh_damage", 0.0))
    v[25] = float(sg.get("smoke", 0.0))
    v[26] = float(sg.get("crashes", 0.0))
    v[27] = float(sg.get("exit_cost", 0.0))
    v[28] = float(sg.get("foot_time", 0.0))
    if 0 <= int(activity_id) < VEC_ACTIVITY_SLOTS:
        v[VEC_BASE_DIM + int(activity_id)] = 1.0
    if last_action is not None:
        la = np.asarray(last_action, dtype=np.float32).reshape(-1)[:VEC_LAST_ACTION_DIM]
        start = VEC_BASE_DIM + VEC_ACTIVITY_SLOTS
        v[start:start + la.size] = np.clip(la, -1.0, 1.0)
    return np.nan_to_num(v, nan=0.0, posinf=1.0, neginf=-1.0)


class RemoteGTAVEnv(gym.Env):
    """Gymnasium environment streaming stacked (4, 84, 160) uint8 frames. Action: [steer, throttle, handbrake, fire]."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_RL_PORT,
        transport: TransportKind = "tcp",
        frame_stack: int = 4,
        timeout_sec: float = 45.0,
        render_mode: Optional[str] = None,
        reward_engine: Optional[LocalRewardEngine] = None,
        max_recovery_retries: int = 8,
        vector_obs: bool = True,
        reward_scale: float = 1.0,
        task_manager: Optional[TaskManager] = None,
        wanted_inject_levels: tuple[int, int] = (2, 3),
        evade_reinject_sec: float = 20.0,
        reconnect_timeout_sec: float = 0.0,
        host_resolver: Optional[Callable[[], Optional[str]]] = None,
        scoreboard: Optional[ScoreBoard] = None,
        handshake_timeout_sec: float = 20.0,
        raw_dump_path: Optional[str] = None,
        action_repeat: int = 1,
        unit_rewards: bool = False,
        activities_path: Optional[str] = None,
        constraints_path: Optional[str] = None,
        use_hold: bool = True,
        frame_profile: Optional[str] = None,
        reward_system: str = "spec",
        matrix_path: Optional[str] = None,
        telemetry_log_path: Optional[str] = None,
        stats_port: Optional[int] = None,
        reward_vector: bool = False,
        coach_share: float = 0.0,
        shoot_drill: bool = False,
        focus: str = "",
        drive_max_hold_sec: float = 0.20,
        foot_max_hold_sec: float = 0.50,
    ) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self.transport: TransportKind = transport
        # picture profile (fast = 84x160 grey x4 | quality = 128x224 RGB x3 | hd = 180x320 RGB x2 | HxW[xC]); must match the Game PC
        self.profile: FrameProfile = get_profile(frame_profile)
        self.frame_h, self.frame_w, self.frame_channels = self.profile.height, self.profile.width, self.profile.channels
        self.frame_stack = self.profile.stack if frame_profile else max(1, int(frame_stack))
        self._frame_req = (self.frame_h, self.frame_w, self.frame_channels) if frame_profile else (0, 0, 0)
        self.timeout_sec = float(timeout_sec)
        self.render_mode = render_mode
        self.max_recovery_retries = max(0, int(max_recovery_retries))
        self.vector_obs = bool(vector_obs)
        self.reward_vector = bool(reward_vector) and self.vector_obs  # the agent also sees WHAT paid / cost in the last decision
        self._rwd = np.zeros(REWARD_VEC_DIM, dtype=np.float32)
        from compute_brain.coach import DrivingCoach

        from shared.focus import resolve as _resolve_focus

        self.focus_activity, self.focus_modes = _resolve_focus(focus) if focus else ("", ())  # e.g. 'drive calm': locked, only these agents learn
        self._focus_word_seen: Optional[str] = None
        self.shoot_drill = bool(shoot_drill)  # shoot practice: stand and scan 25 s, walk 3 s to a new spot, repeat
        self._drill_t0 = time.monotonic()
        self._drill_stand = False
        self.coach = DrivingCoach(coach_share) if coach_share > 0 else None  # scripted driving demonstrations for a share of the driving time
        self._coach_now = False
        # Training uses ~0.1 so +/-100 event rewards sit near the +/-1 per-step shaping scale.
        self.reward_scale = float(reward_scale)
        # Hold every decision for this many game ticks with no gap, so keys stay down like a person holding W
        self.action_repeat = max(1, int(action_repeat))
        # True: every scoring component counts +1 or -1 (per event, or per second for rates) instead of its point size
        self.unit_rewards = bool(unit_rewards)
        # reward_system 'matrix': reward = sum(weight[row, activity profile] x value of row) over ALL telemetry values (reward_matrix.py);
        # 'spec': the earlier hand-written rules (reward_engine.py). The engine still decides when an episode ends in both.
        self.matrix: Optional[RewardMatrix] = RewardMatrix(matrix_path) if reward_system == "matrix" else None
        from compute_brain.telemetry_log import TelemetryLog

        self.tlog: Optional[TelemetryLog] = TelemetryLog(telemetry_log_path) if telemetry_log_path else None
        from compute_brain.stats_broadcast import SessionStats, StatsBroadcaster

        self.session = SessionStats()
        self.progress = None
        if telemetry_log_path:  # reward-per-hour tables (hourly_progress.csv + _trend.csv), refreshed every 10 minutes
            from compute_brain.progress_report import PeriodicProgress

            self.progress = PeriodicProgress(telemetry_log_path, str(Path(telemetry_log_path).with_name("hourly_progress.csv")))
        self.stats_tx: Optional[StatsBroadcaster] = StatsBroadcaster(stats_port) if stats_port else None  # live HUD on the Game PC
        self.stats_extra: dict[str, Any] = {}  # filled by the training loop: agent, steps, updates, losses
        self.use_hold = bool(use_hold)  # the 6th action output = how long the Game PC keeps the keys down (with interrupts)
        self.drive_max_hold_sec = max(0.05, float(drive_max_hold_sec))
        self.foot_max_hold_sec = max(0.05, float(foot_max_hold_sec))
        self.registry = ActivityRegistry(activities_path)
        self.constraints = ConstraintSet(Path(constraints_path) if constraints_path else None)
        self._activity_id = 0
        self._chosen_activity_id = 0  # what the human / selector chose; _activity_id can temporarily be 'find a vehicle'
        self._no_vehicle_since: Optional[float] = None
        self._server_activity_id = 0  # what the Game PC reports (a human choice wins over the learned selector)
        self.selector = None  # SelectorRunner (--auto-activity)
        self._last_action = np.full(6, -1.0, dtype=np.float32)
        self._hist: deque = deque(maxlen=HIST_STEPS)
        self.task_manager = task_manager or TaskManager("free")
        self.wanted_inject_levels = wanted_inject_levels
        self.evade_reinject_sec = float(evade_reinject_sec)
        self._rng = random.Random()
        # 0 = wait forever for the Game PC to come back; otherwise give up (raise) after this many seconds
        self.reconnect_timeout_sec = max(0.0, float(reconnect_timeout_sec))
        # Called once when the connection drops so the trainer can save checkpoints before waiting
        self.on_connection_lost: Optional[Callable[[], None]] = None
        self.connection_losses = 0
        # After every (re)connect the env sends a harmless 'release controls' and waits this long for the reply.
        # A server that accepts TCP but never answers (stuck on an old / dead connection) is reported at once
        # instead of after a silent 45 s request timeout.
        self.handshake_timeout_sec = max(0.0, float(handshake_timeout_sec))
        self.scoreboard = scoreboard or ScoreBoard(resume=False)  # in-memory unless given file paths
        # Optional: returns the Game PC's current IP (e.g. after a hotspot / DHCP change), used while reconnecting
        self.host_resolver = host_resolver
        self._dmg_ema = 0.0  # decaying 'recently hurt' signal fed to the policy
        self.raw_dump_path = raw_dump_path
        self._raw_dumped_at = 0.0
        self.server_version: Optional[str] = None
        self._version_reported = False
        self.new_telemetry_seen = False  # has the Game PC ever sent the rich (V3.5+) telemetry?
        self._telemetry_steps_checked = 0
        self._telemetry_warned = False
        self.exit_hold_steps = 3  # the exit output must stay > 0.5 this many steps in a row (random noise rarely does)
        self.exit_cooldown_steps = 25
        self._exit_hold = 0
        self._exit_cooldown = 0
        self._pending_exit = False
        self._pending_wanted = -1
        self._evade_idle_sec = 0.0
        self.spec = EnvSpec(
            id="RemoteGTAV-v2",
            entry_point=RemoteGTAVEnv,
            nondeterministic=True,
            kwargs={
                "host": host,
                "port": port,
                "transport": transport,
                "frame_stack": self.frame_stack,
                "timeout_sec": self.timeout_sec,
                "render_mode": render_mode,
            },
        )

        # Channel-first stacked grayscale frames for Stable-Baselines3 CnnPolicy
        image_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.frame_stack * self.frame_channels, self.frame_h, self.frame_w),
            dtype=np.uint8,
        )
        if self.vector_obs:
            self.observation_space = spaces.Dict(
                {
                    "image": image_space,
                    "vec": spaces.Box(low=-2.0, high=2.0, shape=(VEC_OBS_DIM,), dtype=np.float32),
                    "tele": spaces.Box(low=-30.0, high=30.0, shape=(TELE_DIM,), dtype=np.float32),  # privileged, critic only
                    "hist": spaces.Box(low=-5.0, high=5.0, shape=(HIST_STEPS, HIST_DIM), dtype=np.float32),  # memory of recent decisions
                }
            )
            if self.reward_vector:
                self.observation_space.spaces["rwd"] = spaces.Box(low=0.0, high=1.0, shape=(REWARD_VEC_DIM,), dtype=np.float32)
        else:
            self.observation_space = image_space
        self._last_raw: Optional[dict[str, Any]] = None
        # Continuous [steering, throttle_brake, handbrake (>0.5 = Space / on-foot action), fire (>0.5 = auto-aimed shot),
        #             exit (driving: >0.5 a few decisions in a row = climb out; on foot: jump), hold (how long to keep pressing)]
        self.action_space = spaces.Box(
            low=np.full(6, -1.0, dtype=np.float32),
            high=np.full(6, 1.0, dtype=np.float32),
            dtype=np.float32,
        )

        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_frame: Optional[np.ndarray] = None
        self.reward_engine: LocalRewardEngine = reward_engine or LocalRewardEngine()
        self.reward_engine.unsmoothed_dt = self.use_hold and self.action_repeat == 1  # each step = the real time that passed
        self._tcp_sock: Optional[socket.socket] = None
        self._zmq_ctx = None
        self._zmq_sock = None

    def _connect(self, connect_timeout: Optional[float] = None) -> None:
        if self.transport == "zmq":
            if self._zmq_sock is not None:
                return
            if not zmq_available():
                raise RuntimeError("pyzmq is not installed; use transport='tcp' or install pyzmq.")
            import zmq

            self._zmq_ctx = zmq.Context()
            sock = self._zmq_ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.RCVTIMEO, int(self.timeout_sec * 1000))
            sock.setsockopt(zmq.SNDTIMEO, int(self.timeout_sec * 1000))
            sock.connect(f"tcp://{self.host}:{self.port}")
            self._zmq_sock = sock
            return

        if self._tcp_sock is not None:
            return
        sock = socket.create_connection(
            (self.host, self.port),
            timeout=connect_timeout if connect_timeout is not None else min(self.timeout_sec, 6.0),
        )
        configure_tcp_socket(sock, timeout_sec=self.timeout_sec)
        if self.handshake_timeout_sec > 0.0:
            try:
                sock.settimeout(self.handshake_timeout_sec)
                tcp_send_packet(sock, pack_action(RLAction(release_all=True, frame_req=self._frame_req)))
                unpack_observation(tcp_recv_packet(sock))
                sock.settimeout(self.timeout_sec)
            except _NET_ERRORS as exc:
                try:
                    sock.close()
                except OSError:
                    pass
                raise ConnectionError(
                    f"{self.host}:{self.port} accepted the connection but did not answer within "
                    f"{self.handshake_timeout_sec:.0f}s ({type(exc).__name__}). The Game PC server is stuck on an old/dead "
                    f"connection: restart run_rl_server.bat on the Game PC (and copy the updated rl_server.py)."
                ) from exc
        self._tcp_sock = sock

    def _drop_connection(self) -> None:
        """Forget dead sockets so the next _connect() builds fresh ones."""
        if self._tcp_sock is not None:
            try:
                self._tcp_sock.close()
            except OSError:
                pass
            self._tcp_sock = None
        if self._zmq_sock is not None:
            try:
                self._zmq_sock.close(linger=0)
            except Exception:
                pass
            self._zmq_sock = None
        if self._zmq_ctx is not None:
            try:
                self._zmq_ctx.term()
            except Exception:
                pass
            self._zmq_ctx = None

    def _wait_for_server(self) -> None:
        """Block until the Game PC accepts connections again (backoff 2s..15s)."""
        start = time.monotonic()
        delay = 2.0
        last_msg = 0.0
        attempt = 0
        while True:
            attempt += 1
            if self.host:
                try:
                    self._connect(connect_timeout=5.0)
                    print(f"[NET] Connected to {self.host}:{self.port} after {time.monotonic() - start:.0f}s", flush=True)
                    return
                except _NET_ERRORS as exc:
                    self._drop_connection()
                    print(f"[NET] {exc}", flush=True)
            if self.host_resolver is not None:
                # Search the network on EVERY failed attempt (beacon + scan), the IP may have changed
                print(f"[NET] {self.host or '(no host)'} not answering - searching the network for the Game PC ...", flush=True)
                try:
                    new_host = self.host_resolver()
                except Exception:
                    new_host = None
                if new_host and new_host != self.host:
                    print(f"[NET] Game PC found at {new_host} (was {self.host or 'unknown'})", flush=True)
                    self.host = new_host
                    continue  # try the new address right away
            waited = time.monotonic() - start
            if self.reconnect_timeout_sec > 0.0 and waited >= self.reconnect_timeout_sec:
                raise ServerConnectionLost(
                    f"Game PC {self.host}:{self.port} unreachable for {waited:.0f}s (limit {self.reconnect_timeout_sec:.0f}s)"
                )
            if attempt == 1 or time.monotonic() - last_msg >= 30.0:
                last_msg = time.monotonic()
                print(f"[NET] Still waiting for the Game PC ({waited:.0f}s). Start run_rl_server.bat on it. Ctrl+C to stop.", flush=True)
            time.sleep(delay)
            delay = min(8.0, delay * 1.4)

    def _handle_connection_loss(self, exc: BaseException) -> None:
        self.connection_losses += 1
        self._drop_connection()
        print(f"[NET] Lost connection to the Game PC ({type(exc).__name__}: {exc}). Saving progress...", flush=True)
        if self.on_connection_lost is not None:
            try:
                self.on_connection_lost()
                print("[NET] Progress saved. Waiting for the server to come back...", flush=True)
            except Exception as save_exc:  # a failed save must never kill the wait
                print(f"[NET] WARNING: save on disconnect failed ({save_exc})", flush=True)
        self._wait_for_server()

    def _rpc(self, action: RLAction, reconnect: bool = True):
        """One request/reply. On a network failure: save (callback), wait for the server, then raise
        ServerConnectionLost so the caller can abandon the half-finished step."""
        try:
            return self._rpc_once(action)
        except _NET_ERRORS as exc:
            if not reconnect:
                self._drop_connection()
                raise ServerConnectionLost(str(exc)) from exc
            self._handle_connection_loss(exc)
            raise ServerConnectionLost(str(exc)) from exc

    def _rpc_once(self, action: RLAction):
        if not self.host:
            raise ConnectionRefusedError("Game PC address not known yet")
        self._connect()
        if self._frame_req != (0, 0, 0) and tuple(action.frame_req) == (0, 0, 0):
            action.frame_req = self._frame_req  # tell the Game PC which picture (grey / colour, size) this trainer works with
        payload = pack_action(action)
        if self.transport == "zmq":
            assert self._zmq_sock is not None
            self._zmq_sock.send(payload)
            reply = self._zmq_sock.recv()
        else:
            assert self._tcp_sock is not None
            tcp_send_packet(self._tcp_sock, payload)
            reply = tcp_recv_packet(self._tcp_sock)
        return unpack_observation(reply)

    def _check_frame(self, frame: np.ndarray) -> None:
        want = (self.frame_h, self.frame_w) + ((3,) if self.frame_channels == 3 else ())
        if tuple(frame.shape) != want:
            raise RuntimeError(
                f"The Game PC sends {frame.shape[1]}x{frame.shape[0]} {'RGB' if frame.ndim == 3 else 'grey'} frames but this trainer expects "
                f"{self.frame_w}x{self.frame_h} {'RGB' if self.frame_channels == 3 else 'grey'} (profile '{self.profile.name}'). "
                f"Start BOTH with the same --frame-profile (server: run_rl_server.bat --frame-profile {self.profile.name})."
            )

    def _snapshot(self, frame: np.ndarray) -> None:
        """Every ~4 s the picture the agent sees is saved next to the telemetry log (latest_frame.jpg) for the stream commentator. Best effort."""
        now = time.monotonic()
        if not self.tlog or now - getattr(self, "_snap_at", 0.0) < 4.0:
            return
        self._snap_at = now
        try:
            from PIL import Image

            img = Image.fromarray(frame)
            scale = max(1, 448 // max(1, img.width))
            if scale > 1:
                img = img.resize((img.width * scale, img.height * scale), Image.BICUBIC)
            path = Path(self.tlog.path).with_name("latest_frame.jpg") if hasattr(self.tlog, "path") else None
            if path is not None:
                tmp = path.with_suffix(".tmp.jpg")
                img.convert("RGB").save(tmp, quality=88)
                os.replace(tmp, path)
        except Exception:
            pass

    def _stacked_obs(self):
        planes = [f.transpose(2, 0, 1) if f.ndim == 3 else f[None] for f in self._frames]
        img = np.concatenate(planes, axis=0).astype(np.uint8, copy=False)
        if not self.vector_obs:
            return img
        obs = {
            "image": img,
            "vec": build_vec_obs(
                self._last_raw, self.reward_engine.objective, self.task_manager.current, self._dmg_ema,
                self.reward_engine.obs_signals(self._last_raw),
                self._activity_id, self._last_action,
            ),
            "tele": tele_array(self._last_raw),
            "hist": self._hist_array(),
        }
        if self.reward_vector:
            obs["rwd"] = self._rwd.copy()
        return obs

    def _hist_array(self) -> np.ndarray:
        out = np.zeros((HIST_STEPS, HIST_DIM), dtype=np.float32)
        rows = list(self._hist)[-HIST_STEPS:]
        if rows:
            out[HIST_STEPS - len(rows):] = np.stack(rows)  # newest decision last, older ones padded with zeros in front
        return out

    _INTERRUPT_CODES = {"blocked": 1, "damage": 2, "person_near": 3, "vehicle_near": 4, "cop_near": 5, "wanted_change": 6,
                        "water": 7, "dead": 8, "vehicle_change": 9, "human": 10}

    def _push_hist(self, info: dict[str, Any], reward: float) -> None:
        """One row per decision: what was pressed, how fast we moved, how long the hold lasted and why it ended."""
        raw = self._last_raw or {}

        def f(key: str, default: float = 0.0) -> float:
            try:
                v = raw.get(key, default)
                return float(default if v is None else v)
            except (TypeError, ValueError):
                return default

        row = np.zeros(HIST_DIM, dtype=np.float32)
        row[:6] = self._last_action
        row[6] = min(f("speed") / 25.0, 2.0)
        row[7] = min(f("ped_speed") / 8.0, 2.0)
        row[8] = 1.0 if raw.get("in_vehicle", False) else 0.0
        row[9] = min(float(info.get("hold_sec_done", 0.0) or 0.0) / 4.0, 1.5)
        row[10] = self._INTERRUPT_CODES.get(str(info.get("interrupt", "")), 0) / 10.0
        row[11] = self._activity_id / float(ACTIVITY_SLOTS)
        row[12] = float(np.clip(reward, -1.0, 1.0))
        row[13] = min(f("wanted_level") / 5.0, 1.0)
        row[14] = max(0.0, min(f("player_health", 200.0), 200.0)) / 200.0
        row[15] = 1.0 if info.get("human") else 0.0
        self._hist.append(row)

    def _publish_stats(self, raw: dict[str, Any], reward: float, parts: dict[str, float], col: str, info: dict[str, Any], local_info: dict[str, Any]) -> None:
        """Session statistics + one HUD packet (at most every 0.5 s) for the Game PC overlay."""
        try:
            dt = self.reward_engine.current_dt
            if self.progress is not None:
                self.progress.tick()
            self.session.update(raw, reward, dt, parts, self.matrix.last_events if self.matrix is not None else {})
            if self.stats_tx is None:
                return
            a = self.registry.get(self._activity_id)
            top = sorted(parts.items(), key=lambda kv: -abs(kv[1]))[:5]
            payload = self.session.payload()
            payload.update({
                "activity": a.name if a else "-", "profile": col, "mode": "HUMAN" if info.get("human") else "AGENT",
                "reward": round(reward, 3), "top": [[k, round(v, 3)] for k, v in top],
                "stars": int(raw.get("wanted_level") or 0), "zone": raw.get("zone", ""), "hold": float(info.get("hold_sec_done") or 0.0),
                "interrupt": str(info.get("interrupt") or ""), "kmh": float(raw.get("speed") or 0.0) * 3.6 if raw.get("in_vehicle", True) else 0.0,
                "camp_s": round(self.matrix.camp_seconds()) if self.matrix is not None else 0,
                "dry_s": round(self.matrix.dry_seconds()) if self.matrix is not None else 0,
            })
            payload.update(self.stats_extra)
            self.stats_tx.maybe_send(self.host, payload)
        except Exception:
            pass  # statistics must never disturb the training

    def _profile_column(self) -> str:
        """The reward-matrix column of the active activity (a new profile is created on first use as a copy of its parent)."""
        a = self.registry.get(self._activity_id)
        if a is None:
            return "mix"
        if self.matrix is not None and a.profile not in self.matrix.columns:
            if self.matrix.ensure_column(a.profile, a.profile_from or "mix"):
                print(f"[MATRIX] new reward profile '{a.profile}' (copy of '{a.profile_from or 'mix'}'): edit its column in {self.matrix.path}", flush=True)
        return a.profile or "mix"

    def _hold_seconds(self, hold_out: float) -> float:
        """The agent's hold output -> seconds the Game PC keeps the keys down (log scale, capped by the activity)."""
        if not self.use_hold:
            return 0.0
        act = self.registry.get(self._activity_id)
        cap = float(act.max_hold_sec) if act is not None else 4.0
        if bool((self._last_raw or {}).get("in_vehicle", False)):
            cap = min(cap, self.drive_max_hold_sec)  # in a car cap low (~0.20 s -> 5-8 Hz) for high-speed steering reaction
        else:
            cap = min(cap, self.foot_max_hold_sec)   # on foot cap (~0.50 s -> 2-5 Hz) so crosshair aim stays responsive
        return hold_from_output(hold_out, cap)

    def _sync_activity(self, info: dict[str, Any]) -> None:
        """Adopt the Game PC's activity list / constraints and follow the activity chosen there."""
        payload = info.get("activities")
        if isinstance(payload, dict) and self.registry.update_from_payload(payload):
            print(f"[ACTIVITY] list updated from the Game PC ({len(self.registry.items)} activities, v{self.registry.version})", flush=True)
        cons = info.get("constraints")
        if isinstance(cons, dict):
            self.constraints.adopt(cons)
        if "focus" in info:  # chosen on the Game PC with F10 ("" = back to normal)
            word = str(info.get("focus") or "").strip().lower()
            if word != getattr(self, "_focus_word_seen", None):
                self._focus_word_seen = word
                from shared.focus import resolve as _resolve_focus

                self.focus_activity, self.focus_modes = _resolve_focus(word) if word else ("", ())
                print(f"[FOCUS] {'training only: ' + self.focus_activity if word else 'off: normal training'}", flush=True)
        if getattr(self, "focus_activity", ""):
            fa = self.registry.by_name(self.focus_activity)
            if fa is not None and self._chosen_activity_id != fa.id:
                self._apply_activity(fa.id)
            elif fa is None and not getattr(self, "_focus_warned", False):
                self._focus_warned = True
                print(f"[FOCUS] there is no activity called '{self.focus_activity}' (yet): waiting for the Game PC's list", flush=True)
            return
        aid = info.get("activity_id")
        if aid is not None and int(aid) != self._server_activity_id:
            self._server_activity_id = int(aid)
            self._apply_activity(int(aid))

    def _vehicle_recovery(self, raw: Optional[dict[str, Any]], human: bool) -> None:
        """A driving activity lost its car (wrecked, died and respawned, thrown out): switch to 'find a vehicle' until a car is
        entered again, then return to the chosen activity. Humans are never overridden (their steps are filtered instead)."""
        if raw is None:
            return
        if human:
            # a human is never switched INTO "find a vehicle", but once they sit in a car the temporary activity must end (not only when the agent resumes)
            if self._activity_id != self._chosen_activity_id and bool(raw.get("in_vehicle", False)):
                chosen_h = self.registry.get(self._chosen_activity_id)
                print(f"[ACTIVITY] vehicle found: back to {chosen_h.name if chosen_h else 'the chosen activity'}", flush=True)
                self._no_vehicle_since = None
                self._apply_activity(self._chosen_activity_id, recovery=True)
            return
        chosen = self.registry.get(self._chosen_activity_id)
        if chosen is None or chosen.requires != "vehicle":
            self._no_vehicle_since = None
            return
        in_vehicle = bool(raw.get("in_vehicle", True))
        now = time.monotonic()
        if in_vehicle:
            self._no_vehicle_since = None
            if self._activity_id != self._chosen_activity_id:
                print(f"[ACTIVITY] vehicle found: back to {chosen.name}", flush=True)
                self._apply_activity(self._chosen_activity_id, recovery=True)
            return
        if self._no_vehicle_since is None:
            self._no_vehicle_since = now
        if now - self._no_vehicle_since >= 1.5 and self._activity_id == self._chosen_activity_id:
            rec = self.registry.by_name(self.RECOVERY_ACTIVITY)
            if rec is not None and rec.id != self._activity_id:
                print(f"[ACTIVITY] no vehicle any more: looking for one ({rec.name}), then back to {chosen.name}", flush=True)
                self._apply_activity(rec.id, recovery=True)

    def _auto_activity(self, obs: Any, human: bool) -> None:
        """Learned selector: while nobody chose an activity (Game PC says mix), switch to what the situation looks like."""
        if self.selector is None or human or self._server_activity_id != 0 or not isinstance(obs, dict) or getattr(self, "focus_activity", ""):
            return
        try:
            pick = self.selector.propose(obs)
        except Exception:
            return
        if pick is not None and pick != self._activity_id:
            print(f"[SELECTOR] this looks like: {self.registry.get(pick).name if self.registry.get(pick) else pick}", flush=True)
            self._apply_activity(int(pick))

    RECOVERY_ACTIVITY = "find a vehicle"

    def _apply_activity(self, aid: int, recovery: bool = False) -> None:
        self._activity_id = aid
        if not recovery:
            self._chosen_activity_id = aid
            self._no_vehicle_since = None
        a = self.registry.get(aid)
        self.reward_engine.activity_rules = list(a.rewards) if (a is not None and aid != 0) else []
        self.reward_engine._act_prev = {}
        if a is None or aid == 0:
            self.task_manager.release()
            self.reward_engine.objective_lock = None
            print("[ACTIVITY] -> mix (the agent follows the normal task rotation)", flush=True)
        else:
            self.task_manager.force(a.task)
            self.reward_engine.objective_lock = a.objective
            print(f"[ACTIVITY] -> {a.name}  (task={a.task}, objective={a.objective}, requires={a.requires}, max hold {a.max_hold_sec:g}s"
                  f"{', imitation only' if a.imitation_only else ''})", flush=True)
        self.constraints.reset_edges()
        self._apply_task_change(self._last_raw)

    # fields only the updated in-game script sends (RLTelemetry.cs V3.5+)
    NEW_TELEMETRY_KEYS = ("ped_speed", "player_armor", "script_uptime_sec", "peds_nearby")

    def _report_server_version(self, info: dict[str, Any]) -> None:
        """Print which rl_server.py the Game PC runs (an old one sends no version at all)."""
        if self._version_reported:
            return
        self._version_reported = True
        self.server_version = info.get("server_version")
        if self.server_version:
            print(f"[ENV] Game PC rl_server.py version: {self.server_version}", flush=True)
        else:
            print(
                "[ENV] Game PC rl_server.py is an OLD version (it reports no version): copy the new "
                "game_connector/rl_server.py and shared/rl_protocol.py to the Game PC and restart run_rl_server.bat.",
                flush=True,
            )

    def _dump_raw(self, raw: dict[str, Any]) -> None:
        """Write the latest raw telemetry to a json file every ~3 s so you can SEE exactly what the Game PC sends."""
        if not self.raw_dump_path:
            return
        now = time.monotonic()
        if now - self._raw_dumped_at < 3.0:
            return
        self._raw_dumped_at = now
        try:
            import json

            with open(self.raw_dump_path, "w", encoding="utf-8") as fp:
                json.dump({"server_version": self.server_version, "rich_telemetry": self.new_telemetry_seen,
                           "fields": len(raw), "raw": raw}, fp, indent=1, default=str)
        except OSError:
            pass

    def _check_telemetry_version(self, raw: dict[str, Any]) -> None:
        """Tell the user loudly when the Game PC still runs an old RLTelemetry.cs / rl_server.py, instead of letting
        every new reward (body parts, headshots, zones, traffic, busted ...) silently read zero."""
        if self.new_telemetry_seen:
            return
        if any(k in raw for k in self.NEW_TELEMETRY_KEYS):
            self.new_telemetry_seen = True
            print("[TELEMETRY] Rich telemetry detected from the Game PC (body-part hits, zones, traffic, ...).", flush=True)
            return
        self._telemetry_steps_checked += 1
        if self._telemetry_steps_checked >= 25 and not self._telemetry_warned:
            self._telemetry_warned = True
            print(
                "\n[WARNING] The Game PC is NOT sending the new telemetry (none of "
                + ", ".join(self.NEW_TELEMETRY_KEYS)
                + " arrived). Hits by body part, damage dealt, headshots, zones, traffic ahead, busted, aircraft ... "
                "will all read 0 and earn nothing.\n"
                "  On the Game PC: copy RLTelemetry.cs + game_connector/rl_server.py + shared/rl_protocol.py, restart "
                "run_rl_server.bat, press Insert in GTA V (or restart the game), then open ScriptHookVDotNet.log and "
                "look for an error mentioning RLTelemetry.\n",
                flush=True,
            )

    def _agent_exit_request(self, exit_out: float) -> bool:
        """The agent asks to climb out of the vehicle. Needs a few consecutive steps; in the drive task only when
        the vehicle is in trouble (smoking)."""
        raw = self._last_raw or {}
        if self._exit_cooldown > 0:
            self._exit_cooldown -= 1
        if (not bool(raw.get("in_vehicle", False))) or exit_out <= 0.5 or self._exit_cooldown > 0:
            self._exit_hold = 0
            return False
        if self.task_manager.current == "drive" and self.reward_engine._vehicle_danger(
            raw.get("engine_health"), raw.get("body_health")
        ) <= 0.0:
            self._exit_hold = 0
            return False
        self._exit_hold += 1
        if self._exit_hold >= self.exit_hold_steps:
            self._exit_hold = 0
            self._exit_cooldown = self.exit_cooldown_steps
            return True
        return False

    # ------------------------------------------------------------------ tasks
    def _apply_task_change(self, raw: Optional[dict[str, Any]]) -> None:
        """Sync the reward engine and queue one-shot game commands for the new task."""
        task = self.task_manager.current
        self.reward_engine.set_task(task)
        self._evade_idle_sec = 0.0
        in_vehicle = bool((raw or {}).get("in_vehicle", True))
        wanted = int((raw or {}).get("wanted_level", 0) or 0)
        if task == "foot" and in_vehicle:
            self._pending_exit = True  # only when YOU command the foot-only task; random training never picks it
        if task == "evade" and wanted == 0:
            lo, hi = self.wanted_inject_levels
            self._pending_wanted = self._rng.randint(lo, hi)
        print(f"[TASK] -> {task}", flush=True)

    def _task_flags_for_step(self, raw: Optional[dict[str, Any]]) -> dict[str, Any]:
        """Per-step extras: task id, pending exit / wanted injection, evade re-injection after an escape."""
        task = self.task_manager.current
        extras: dict[str, Any] = {
            "task": self.task_manager.task_id,
            "no_auto_enter": task == "foot",
        }
        if task == "evade" and raw is not None:
            wanted = int(raw.get("wanted_level", 0) or 0)
            if wanted == 0 and self._pending_wanted < 0:
                self._evade_idle_sec += self.reward_engine.current_dt
                if self._evade_idle_sec >= self.evade_reinject_sec:
                    lo, hi = self.wanted_inject_levels
                    self._pending_wanted = self._rng.randint(lo, hi)
                    self._evade_idle_sec = 0.0
            else:
                self._evade_idle_sec = 0.0
        if self._pending_exit:
            extras["exit_vehicle"] = True
            self._pending_exit = False
        if self._pending_wanted >= 0:
            extras["set_wanted"] = self._pending_wanted
            self._pending_wanted = -1
        return extras

    def _rpc_retry(self, action: RLAction):
        """rpc that, after a connection loss + successful reconnect, simply sends the request again."""
        while True:
            try:
                return self._rpc(action)
            except ServerConnectionLost:
                if not (self._tcp_sock or self._zmq_sock):
                    raise  # reconnect failed for good (timeout reached)
                continue

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        self.scoreboard.end_episode()
        abandon_req = self.reward_engine.consume_abandon_flag()
        obs = self._rpc_retry(
            RLAction(steering=0.0, throttle_brake=0.0, handbrake=-1.0, reset=True, abandon=abandon_req)
        )
        info = dict(obs.info)
        retries = 0
        while (
            self.reward_engine.terminate_on_foot
            and isinstance(info.get("raw"), dict)
            and info["raw"].get("in_vehicle") is False
            and retries < self.max_recovery_retries
        ):
            retries += 1
            print(
                f"[ENV] Still on foot after recovery (attempt {retries}/{self.max_recovery_retries}); retrying vehicle search...",
                flush=True,
            )
            obs = self._rpc_retry(RLAction(steering=0.0, throttle_brake=0.0, handbrake=-1.0, reset=True))
            info = dict(obs.info)
        self._check_frame(obs.frame)
        self._last_frame = obs.frame
        self._frames.clear()
        self._hist.clear()
        self._rwd[:] = 0.0
        for _ in range(self.frame_stack):
            self._frames.append(obs.frame)
        self.reward_engine.on_reset(info.get("raw"))
        if self.matrix is not None:
            self.matrix.reset()
        self._last_raw = info.get("raw") if isinstance(info.get("raw"), dict) else None
        self._dmg_ema = 0.0
        self._exit_hold = 0
        self._exit_cooldown = 0
        self.task_manager.on_episode_start()
        self._apply_task_change(self._last_raw)
        return self._stacked_obs(), info

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """The coach (if any) may take this decision: it is then stored as a demonstration, not as the agent's own play."""
        self._coach_now = False
        if getattr(self, "coach", None) is not None:
            a = self.registry.get(self._activity_id)
            ca = self.coach.act(self._last_raw, a.name if a else "")
            if ca is not None:
                action, self._coach_now = ca, True
        self._drill_stand = False
        override = None
        if getattr(self, "shoot_drill", False) and not self._coach_now:
            a = self.registry.get(self._activity_id)
            raw = self._last_raw or {}
            if a is not None and a.name.lower().startswith("shoot") and not raw.get("in_vehicle", False) and not raw.get("is_dead"):
                ph = (time.monotonic() - self._drill_t0) % (DRILL_STAND_SEC + DRILL_MOVE_SEC)
                action = np.array(action, dtype=np.float32).reshape(-1).copy()
                action[1] = 0.0 if ph < DRILL_STAND_SEC else 0.8  # stand still and turn / aim / shoot with the agent's own steering; then a few steps to a new spot
                self._drill_stand = ph < DRILL_STAND_SEC
                override = [float(x) for x in action]
        obs, total, term, trunc, info = self._step_agent(action)
        if override is not None and isinstance(info, dict):
            info["executed_override"] = override  # what was really pressed: the replay buffer stores this, not the agent's raw output
        if self._coach_now and isinstance(info, dict) and not info.get("connection_lost"):
            info["human"] = True
            info["coach"] = True
            info["human_valid"] = bool(info.get("human_valid", True)) and not term and not bool((self._last_raw or {}).get("is_dead"))
            info["executed_action"] = [float(x) for x in np.asarray(action, dtype=np.float32).reshape(-1)]
        return obs, total, term, trunc, info

    def _step_agent(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """One agent decision = `action_repeat` back-to-back game ticks with the same keys held (rewards add up).
        The trainer's GPU work happens once per decision instead of once per tick, and nothing releases W between them."""
        total = 0.0
        n = self.action_repeat
        for k in range(n):
            obs, reward, term, trunc, info = self._step_once(action, push_frame=(k == n - 1), first=(k == 0))
            total += float(reward)
            if term or trunc or info.get("connection_lost") or info.get("human") or n == 1:
                last = getattr(self, "_last_frame", None)
                if k < n - 1 and not info.get("connection_lost") and last is not None:
                    self._frames.append(last)  # the repeat was cut short: this tick's frame still enters the stack
                    obs = self._stacked_obs()
                return obs, total, term, trunc, info
        return obs, total, term, trunc, info

    def _step_once(self, action: np.ndarray, push_frame: bool = True, first: bool = True) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if act_arr.size < 2:
            raise ValueError(f"Expected 2 to 4 action values, got {act_arr.size}")

        steer = clamp_float(float(act_arr[0]))
        throttle = clamp_float(float(act_arr[1]))
        handbrake = clamp_float(float(act_arr[2])) if act_arr.size >= 3 else -1.0
        fire = clamp_float(float(act_arr[3])) if act_arr.size >= 4 else -1.0
        exit_out = clamp_float(float(act_arr[4])) if act_arr.size >= 5 else -1.0
        hold_out = clamp_float(float(act_arr[5])) if act_arr.size >= 6 else -1.0

        # Sprint latch (on foot): exploration noise made the throttle flicker around the walk/sprint thresholds, so the
        # character stopped or dropped out of the sprint every other step and could never reach a 5 s run. Once the
        # agent commands a sprint it keeps sprinting until it clearly asks to stop (throttle below -0.15).
        on_foot_now = not bool((self._last_raw or {}).get("in_vehicle", True))
        if on_foot_now and not getattr(self, "_demo_announced", False):
            if getattr(self, "_foot_sprint", False) and throttle > -0.15:
                throttle = max(throttle, 0.5)
            self._foot_sprint = throttle > 0.35
        else:
            self._foot_sprint = False

        if self.task_manager.advance(self.reward_engine.current_dt):
            self._apply_task_change(self._last_raw)
        extras = self._task_flags_for_step(self._last_raw)
        if first and self._agent_exit_request(exit_out):
            extras["exit_vehicle"] = True
        if first:
            self._jump_cooldown = max(0, getattr(self, "_jump_cooldown", 0) - 1)
        if (first and exit_out > 0.5 and getattr(self, "_jump_cooldown", 0) == 0
                and not bool((self._last_raw or {}).get("in_vehicle", True))):
            # on foot the 'exit' output means JUMP (vault an obstacle); in a car it still means get out.
            # At most one jump every few decisions, so a noisy untrained policy cannot hop constantly.
            extras["jump"] = True
            self._jump_cooldown = 4
        try:
            obs = self._rpc(
                RLAction(steering=steer, throttle_brake=throttle, handbrake=handbrake, fire=fire,
                         hold_sec=self._hold_seconds(hold_out), **extras)
            )
        except ServerConnectionLost:
            if not (self._tcp_sock or self._zmq_sock):
                raise  # could not reconnect within reconnect_timeout_sec
            # Progress was saved and the link is back. End this episode (truncated, zero reward) so the
            # learner calls reset(); the interrupted transition is flagged and is not learned from.
            if len(self._frames) == 0:
                blank = np.zeros((self.frame_h, self.frame_w) + ((3,) if self.frame_channels == 3 else ()), dtype=np.uint8)
                for _ in range(self.frame_stack):
                    self._frames.append(blank)
            return self._stacked_obs(), 0.0, False, True, {
                "connection_lost": True,
                "telemetry_ok": False,
                "task": self.task_manager.current,
            }

        self._check_frame(obs.frame)
        self._last_frame = obs.frame
        self._snapshot(obs.frame)
        if len(self._frames) == 0:
            for _ in range(self.frame_stack):
                self._frames.append(obs.frame)
        elif push_frame:
            self._frames.append(obs.frame)  # only the last tick of a decision enters the stack (keeps the history spread out)

        info = dict(obs.info)
        self._report_server_version(info)
        self._sync_activity(info)
        self._vehicle_recovery(info.get("raw") if isinstance(info.get("raw"), dict) else None, bool(info.get("human_control")))
        self._last_action = np.clip(np.pad(act_arr[:6], (0, max(0, 6 - act_arr.size)), constant_values=-1.0), -1.0, 1.0).astype(np.float32)
        human = info.get("human_action") if info.get("human_control") else None
        if human is not None and len(human) >= 4:
            # The human is playing (demo key on the Game PC): what they pressed IS the action of this step.
            h = np.clip(np.asarray(list(human)[:6], dtype=np.float32), -1.0, 1.0)
            if h.size < 6:
                h = np.concatenate([h, np.full(6 - h.size, -1.0, np.float32)])
            steer, fire = float(h[0]), float(h[3])
            info["executed_action"] = h
            info["human"] = True
            info["human_valid"] = bool(info.get("human_valid", True))
            self._last_action = h.copy()
            if not getattr(self, "_demo_announced", False):
                self._demo_announced = True
                print("[DEMO] You are playing - these steps are recorded as demonstrations for the agent.", flush=True)
        elif getattr(self, "_demo_announced", False):
            self._demo_announced = False
            print("[DEMO] The agent plays again.", flush=True)
        if info.get("server_error") and info["server_error"] != getattr(self, "_last_server_error", None):
            self._last_server_error = info["server_error"]
            print(
                f"[ENV] The Game PC server reported an internal error (it recovered and keeps running): "
                f"{info['server_error']}",
                flush=True,
            )
        if "raw" in info and isinstance(info["raw"], dict):
            reward, terminated, truncated, local_info = self.reward_engine.evaluate(
                info["raw"], steering=steer, fire=fire
            )
            act_name = self.registry.get(self._activity_id).name if self.registry.get(self._activity_id) else ""
            pen, pen_names = self.constraints.penalty(info["raw"], act_name)
            if pen:
                local_info["constraint"] = pen_names
            if self.unit_rewards and "unit_reward" in local_info:
                local_info["points_raw"] = round(float(reward), 2)  # what the same step was worth in the old point scale
                reward = float(local_info["unit_reward"])
            if self.matrix is not None:
                local_info["points_raw"] = round(float(local_info.get("points_raw", reward)), 2)
                col = self._profile_column()
                extra = {"stall_sec": 0.0 if self._drill_stand else local_info.get("stall_sec"), "drill_stand": self._drill_stand}
                m_reward, parts = self.matrix.evaluate(info["raw"], col, self.reward_engine.current_dt, extra)
                reward = m_reward
                if self.reward_vector:
                    self._rwd = reward_vector(parts)
                local_info["matrix_column"] = col
                local_info["matrix_top"] = " ".join(f"{k}:{v:+.2f}" for k, v in sorted(parts.items(), key=lambda kv: -abs(kv[1]))[:5])
                local_info["matrix_reward"] = round(m_reward, 4)
                self._publish_stats(info["raw"], m_reward, parts, col, info, local_info)
                if self.tlog is not None:
                    a_now = self.registry.get(self._activity_id)
                    self.tlog.write(info["raw"], t=round(time.time(), 2), dt=round(self.reward_engine.current_dt, 3),
                                    activity=a_now.name if a_now else "", column=col, agent="human" if (info.get("human") or self._coach_now) else "agent",
                                    human=int(bool(info.get("human")) or self._coach_now), valid=int(bool(info.get("human_valid", True))),
                                    hold_sec=info.get("hold_sec_done", ""), interrupt=info.get("interrupt", ""), reward=round(m_reward, 4),
                                    top=local_info["matrix_top"], zone=info["raw"].get("zone", ""))
            reward += pen if (self.unit_rewards or self.matrix is not None) else 30.0 * pen  # a constraint is one unit event (about one hit in points)
            if "server_fps" in info:
                local_info["server_fps"] = info["server_fps"]
            self._last_raw = info["raw"]
            self._check_telemetry_version(info["raw"])
            self._dump_raw(info["raw"])
            self._dmg_ema = 0.8 * self._dmg_ema + min(float(local_info.get("health_lost", 0.0) or 0.0), 50.0) / 50.0
            local_info["reward_raw"] = reward
            local_info["telemetry_new"] = self.new_telemetry_seen
            local_info["task"] = self.task_manager.current
            local_info["activity_name"] = info.get("activity_name", "")
            local_info["hold_sec_done"] = info.get("hold_sec_done", "")
            local_info["interrupt"] = info.get("interrupt", "")
            if info.get("human"):
                local_info["human"] = True
                local_info["executed_action"] = info["executed_action"]
            self.scoreboard.on_step(reward, local_info, self.reward_engine.current_dt)
            local_info["points_episode"] = round(self.scoreboard.episode_points, 1)
            local_info["points_total"] = round(self.scoreboard.total_points, 1)
            self._push_hist(local_info, float(reward))
            obs_now = self._stacked_obs()
            self._auto_activity(obs_now, bool(info.get("human")))
            return obs_now, reward * self.reward_scale, terminated, truncated, local_info

        return (
            self._stacked_obs(),
            float(obs.reward) * self.reward_scale,
            bool(obs.terminated),
            bool(obs.truncated),
            info,
        )

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array" or self._last_frame is None:
            return None
        return np.repeat(self._last_frame[:, :, None], 3, axis=2)

    def release_controls(self) -> None:
        """Release all held inputs on System A immediately (useful before slow disk I/O)."""
        if self._tcp_sock is not None or self._zmq_sock is not None:
            try:
                self._rpc(RLAction(release_all=True), reconnect=False)
            except Exception:
                pass

    def close(self) -> None:
        self.release_controls()
        if getattr(self, "tlog", None) is not None:
            self.tlog.close()
        if getattr(self, "stats_tx", None) is not None:
            self.stats_tx.close()
        if getattr(self, "progress", None) is not None:
            self.progress.finish()

        if self._tcp_sock is not None:
            try:
                self._tcp_sock.close()
            except OSError:
                pass
            self._tcp_sock = None

        if self._zmq_sock is not None:
            try:
                self._zmq_sock.close(linger=0)
            except Exception:
                pass
            self._zmq_sock = None

        if self._zmq_ctx is not None:
            try:
                self._zmq_ctx.term()
            except Exception:
                pass
            self._zmq_ctx = None
