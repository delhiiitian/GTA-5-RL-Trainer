"""Phase 2 Lockstep RL server for System A (GTA V PC).

Adds 3-action driving ([steering, throttle_brake, handbrake]), vehicle damage/fire
bailout (< 300 EngineHealth / !IsDriveable -> press F), automatic on-foot carjack
recovery (turn toward nearest healthy vehicle, jump obstacles with Space, fend off
hostile peds with R/left click, enter with F), and wanted-level evasion shaping.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import math
import random
import select
import socket
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Protocol

import numpy as np
from PIL import Image

from game_connector.capture import ScreenCapturer
from game_connector.input_driver import _send_relative_mouse
from shared.activities import ActivityRegistry, step_fits
from shared.constraints import ConstraintSet
from shared.rl_protocol import (
    output_from_hold,
    DEFAULT_RL_PORT,
    DEFAULT_TELEMETRY_PORT,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    TransportKind,
    clamp_float,
    configure_tcp_socket,
    pack_observation,
    tcp_recv_packet,
    tcp_send_packet,
    unpack_action,
    zmq_available,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import dxcam
except ImportError:  # pragma: no cover
    dxcam = None  # type: ignore[assignment]

try:
    import vgamepad as vg
except ImportError:  # pragma: no cover
    vg = None  # type: ignore[assignment]

try:
    import pydirectinput

    pydirectinput.PAUSE = 0.0
    pydirectinput.FAILSAFE = False
except ImportError:  # pragma: no cover
    pydirectinput = None  # type: ignore[assignment]

try:
    import pygetwindow as gw
except ImportError:  # pragma: no cover
    gw = None  # type: ignore[assignment]

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rl_server")

DEFAULT_KEYBINDINGS_PATH = Path(__file__).resolve().parent.parent / "keybindings.json"

DEFAULT_KEYBINDINGS: dict[str, Any] = {
    "driving": {
        "accelerate": "w",
        "brake_reverse": "s",
        "steer_left": "a",
        "steer_right": "d",
        "handbrake": "space",
        "horn": "e",
        "headlights": "h",
        "cycle_camera": "v",
        "look_behind": "c",
        "duck_in_car": "x",
        "cinematic_camera": "r",
        "cinematic_slowmo": "l",
        "radio_wheel": "q",
        "lean_forward": "shift",
        "lean_backward": "ctrl",
        "exit_vehicle": "f",
    },
    "on_foot": {
        "move_forward": "w",
        "move_backward": "s",
        "move_left": "a",
        "move_right": "d",
        "sprint": "shift",
        "jump": "space",
        "enter_exit_vehicle": "f",
        "stealth_crouch": "ctrl",
        "melee_attack": "r",
        "melee_heavy": "o",
        "melee_dodge": "space",
        "take_cover": "q",
        "grenade_sticky": "g",
        "reload": "r",
        "look_behind": "c",
        "context_action": "e",
        "climb": "space",
    },
    "combat_mouse": {
        "aim_or_block": "right",
        "fire_or_punch": "left",
        "camera_sensitivity": 3.5,
    },
    "weapon_slots": {
        "weapon_wheel": "tab",
        "unarmed": "1",
        "melee": "2",
        "shotgun": "3",
        "heavy_weapon": "4",
        "special_weapon": "5",
        "pistol": "6",
        "smg": "7",
        "assault_rifle": "8",
        "sniper_rifle": "9",
    },
}


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        k: (_deep_merge_dicts(v, {}) if isinstance(v, dict) else v)
        for k, v in base.items()
    }
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dicts(out[k], v)
        else:
            out[k] = v
    return out


def load_keybindings(path: Optional[Path | str] = None) -> dict[str, Any]:
    """Load keybindings JSON merged onto built-in GTA V defaults."""
    merged = _deep_merge_dicts(DEFAULT_KEYBINDINGS, {})
    target = Path(path) if path is not None else DEFAULT_KEYBINDINGS_PATH
    if not target.exists():
        if path is not None:
            logger.warning("Keybindings file %s not found; using defaults.", target)
        return merged
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            merged = _deep_merge_dicts(merged, raw)
    except Exception as exc:
        logger.warning("Failed to parse keybindings file %s (%s); using defaults.", target, exc)
    return merged


@dataclass(slots=True)
class TelemetryPacket:
    """Normalized UDP telemetry snapshot from Phase 2 RLTelemetry.cs."""

    in_vehicle: bool = True
    speed: float = 0.0
    road_dist: float = 0.0
    on_road: bool = True
    heading_diff: float = 0.0
    crashed: bool = False
    body_health: float = 1000.0
    engine_health: float = 1000.0
    is_driveable: bool = True
    player_health: float = 200.0
    is_dead: bool = False
    wanted_level: int = 0
    stars_flashing: bool = False
    pos_x: Optional[float] = None
    pos_y: Optional[float] = None
    veh_id: int = -1
    nearest_road_dist: float = -1.0
    nearest_road_angle: float = 0.0
    nearest_veh_id: int = -1
    nearest_veh_dist: float = -1.0
    nearest_veh_angle: float = 0.0
    alt_veh_id: int = -1
    alt_veh_dist: float = -1.0
    alt_veh_angle: float = 0.0
    nearest_ped_dist: float = -1.0
    nearest_ped_angle: float = 0.0
    threat_combat: bool = False
    in_water: bool = False
    is_swimming: bool = False
    in_boat: bool = False
    entering_vehicle: bool = False
    cam_player_angle: float = 0.0
    cam_pitch: float = -8.0
    peds_hit: int = 0
    kills: int = 0
    vehs_hit: int = 0
    cops_nearby: int = 0
    nearest_cop_dist: float = -1.0
    nearest_cop_angle: float = 0.0
    cops_hit: int = 0
    cops_killed: int = 0
    has_gun: bool = False
    is_shooting: bool = False
    fire_target_dist: float = -1.0
    damage_dealt: float = 0.0
    hit_events: int = 0
    dead_seen: int = 0
    received_at: float = 0.0
    # Any field the in-game script sends that is not declared above (the script can grow without touching
    # this file): it is merged into the 'raw' dict the trainer receives.
    extra: dict = field(default_factory=dict)

    def to_raw(self) -> dict[str, Any]:
        raw = asdict(self)
        extra = raw.pop("extra", None) or {}
        for k, v in extra.items():
            raw.setdefault(k, v)
        return raw


class FrameGrabber(Protocol):
    def grab_gray(self) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


class Actuator(Protocol):
    def apply_step(
        self,
        steering: float,
        throttle_brake: float,
        duration_sec: float,
        handbrake: bool = False,
    ) -> None:
        ...

    def reset_vehicle(
        self, reverse_sec: float, forward_sec: float = 0.35, turn_dir: float = 0.0
    ) -> None:
        ...

    def bail_out_vehicle(self) -> None:
        ...

    def on_foot_step(
        self,
        turn_deg: float = 0.0,
        sprint: bool = False,
        walk: bool = False,
        jump: bool = False,
        tap_f: bool = False,
        melee: bool = False,
        hold_sec: float = 0.15,
    ) -> None:
        ...

    def release_all(self) -> None:
        ...

    def close(self) -> None:
        ...


# Weapons that swing instead of shoot: bare hands, knife, bat, crowbar, hammer, golf club, nightstick, machete, hatchet, knuckles,
# flashlight, dagger, bottle, switchblade, pool cue, wrench, battle axe (GTA V weapon hashes)
MELEE_WEAPON_HASHES = frozenset({
    0xA2719263, 0x99B507EA, 0x958A4A8F, 0x84BD7BFD, 0x4E875F73, 0x440E4788, 0x678B81B1, 0xDD5DF8D9, 0xF9DCBF2D, 0xD8DF3C3C,
    0x8BB05FD7, 0x92A27487, 0xF9E6AA4B, 0xDFE37640, 0x94117305, 0x19044EE0, 0xCD274149,
})
AUTO_UNSTICK_SEC = 2.0  # stuck (nearly stopped) this long: the server reverses by itself
FIRE_HOLD_MAX_SEC = 0.35  # longest decision while the agent is firing on foot
HANDBRAKE_MIN_KMH = 40.0  # handbrake only above this speed ...
HANDBRAKE_MIN_STEER = 0.6  # ... and while steering at least this hard (|steer| 0..1): a tight turn
SWING_MIN_GAP_SEC = 0.45  # one swing takes about this long: rapid clicking does not count as many swings


def appeared_cop(cur: Any, start: Any) -> bool:
    now = float(getattr(cur, "nearest_cop_dist", -1.0))
    then = float(getattr(start, "nearest_cop_dist", -1.0))
    return 0.0 <= now < 40.0 and (then < 0.0 or then > 60.0)


DEFAULT_COMMAND_PORT = 5557
SERVER_VERSION = "v5.8-2026-12-01"  # bump when rl_server.py changes; the trainer prints it


class ScriptCommandSender:
    """Fire-and-forget UDP commands to RLTelemetry.cs (fire / wanted level / loadout)."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_COMMAND_PORT) -> None:
        self.addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, **kv: Any) -> None:
        msg = ";".join(f"{k}={v}" for k, v in kv.items())
        try:
            self._sock.sendto(msg.encode("ascii"), self.addr)
        except OSError:
            pass

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


_TELEMETRY_FIELDS = frozenset(TelemetryPacket.__dataclass_fields__.keys())


class TelemetryListener:
    """Background UDP listener retaining the freshest telemetry packet."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_TELEMETRY_PORT) -> None:
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.25)
        self._bound_port = int(self._sock.getsockname()[1])
        self._lock = threading.Lock()
        self._latest: Optional[TelemetryPacket] = None
        self._stop_event = threading.Event()
        self._last_warn_at = 0.0
        self._last_cs_err_at = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True, name="telemetry-udp")
        self._thread.start()

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def _parse_and_store(self, raw: bytes) -> None:
        text = raw.decode("utf-8", errors="replace").strip().rstrip("\x00")
        payload = json.loads(text)
        if payload.get("err"):
            now = time.monotonic()
            if now - self._last_cs_err_at >= 5.0:
                self._last_cs_err_at = now
                logger.warning("RLTelemetry.cs reported C# error: %s", payload["err"])
        # One malformed value must never cost the whole packet: every field falls back to its default.
        def _f(key: str, default: float = 0.0) -> float:
            try:
                v = payload.get(key, default)
                return float(default if v is None else v)
            except (TypeError, ValueError):
                return float(default)

        def _i(key: str, default: int = 0) -> int:
            try:
                v = payload.get(key, default)
                return int(float(default if v is None else v))
            except (TypeError, ValueError, OverflowError):
                return int(default)

        def _b(key: str, default: bool = False) -> bool:
            v = payload.get(key, default)
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "t")
            return bool(default if v is None else v)

        def _fo(key: str) -> Optional[float]:
            try:
                return float(payload[key]) if key in payload else None
            except (TypeError, ValueError):
                return None

        pkt = TelemetryPacket(
            in_vehicle=_b("in_vehicle", True),
            speed=_f("speed", 0.0),
            road_dist=_f("road_dist", 0.0),
            on_road=_b("on_road", False),
            heading_diff=_f("heading_diff", 0.0),
            crashed=_b("crashed", False),
            body_health=_f("body_health", 1000.0),
            engine_health=_f("engine_health", 1000.0),
            is_driveable=_b("is_driveable", True),
            player_health=_f("player_health", 200.0),
            is_dead=_b("is_dead", False),
            wanted_level=_i("wanted_level", 0),
            stars_flashing=_b("stars_flashing", False),
            pos_x=_fo("pos_x"),
            pos_y=_fo("pos_y"),
            veh_id=_i("veh_id", -1),
            nearest_road_dist=_f("nearest_road_dist", -1.0),
            nearest_road_angle=_f("nearest_road_angle", 0.0),
            nearest_veh_id=_i("nearest_veh_id", -1),
            nearest_veh_dist=_f("nearest_veh_dist", -1.0),
            nearest_veh_angle=_f("nearest_veh_angle", 0.0),
            alt_veh_id=_i("alt_veh_id", -1),
            alt_veh_dist=_f("alt_veh_dist", -1.0),
            alt_veh_angle=_f("alt_veh_angle", 0.0),
            nearest_ped_dist=_f("nearest_ped_dist", -1.0),
            nearest_ped_angle=_f("nearest_ped_angle", 0.0),
            threat_combat=_b("threat_combat", False),
            in_water=_b("in_water", False),
            is_swimming=_b("is_swimming", False),
            in_boat=_b("in_boat", False),
            entering_vehicle=_b("entering_vehicle", False),
            cam_player_angle=_f("cam_player_angle", 0.0),
            cam_pitch=_f("cam_pitch", -8.0),
            peds_hit=_i("peds_hit", 0),
            kills=_i("kills", 0),
            vehs_hit=_i("vehs_hit", 0),
            cops_nearby=_i("cops_nearby", 0),
            nearest_cop_dist=_f("nearest_cop_dist", -1.0),
            nearest_cop_angle=_f("nearest_cop_angle", 0.0),
            cops_hit=_i("cops_hit", 0),
            cops_killed=_i("cops_killed", 0),
            has_gun=_b("has_gun", False),
            is_shooting=_b("is_shooting", False),
            fire_target_dist=_f("fire_target_dist", -1.0),
            damage_dealt=_f("damage_dealt", 0.0),
            hit_events=_i("hit_events", 0),
            dead_seen=_i("dead_seen", 0),
            received_at=time.monotonic(),
            extra={k: v for k, v in payload.items() if k not in _TELEMETRY_FIELDS and k != "err"},
        )
        if "hit_events" in payload and "veh_hit_events" not in payload:
            self._old_mod_packets = getattr(self, "_old_mod_packets", 0) + 1
            if self._old_mod_packets == 50:
                logger.warning("TELEMETRY MOD IS OLD: the packets have no 'veh_hit_events' - the RLTelemetry.cs that GTA V loads is not the current one "
                               "(shots at vehicles will count as misses). Copy game_computer/RLTelemetry.cs to <GTA V>/scripts/, delete any other RLTelemetry*.cs/.dll, press Insert.")
        elif "veh_hit_events" in payload:
            self._old_mod_packets = -10**9
        with self._lock:
            self._latest = pkt

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                raw, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            latest_raw = raw
            self._sock.setblocking(False)
            try:
                while True:
                    latest_raw, _ = self._sock.recvfrom(65535)
            except (BlockingIOError, socket.timeout, OSError):
                pass
            finally:
                try:
                    self._sock.settimeout(0.25)
                except OSError:
                    pass

            try:
                self._parse_and_store(latest_raw)
            except Exception as exc:
                now = time.monotonic()
                if now - self._last_warn_at >= 5.0:
                    self._last_warn_at = now
                    logger.warning("Malformed UDP telemetry packet (%s): %r", exc, latest_raw)

    def get_latest(self, max_age_sec: float = 2.0) -> Optional[TelemetryPacket]:
        with self._lock:
            pkt = self._latest
        if pkt is None:
            return None
        if (time.monotonic() - pkt.received_at) > max_age_sec:
            return None
        return pkt

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


class GrayscaleScreenGrabber:
    """Captures the GTA V window or monitor directly as a uint8 frame: grey (H, W) or, with color=True, RGB (H, W, 3)."""

    def __init__(
        self,
        window_title: str = "Grand Theft Auto V",
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        backend: Literal["auto", "dxcam", "mss"] = "auto",
        color: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.color = bool(color)  # True: frames are (H, W, 3) RGB instead of (H, W) grey
        self._camera = None
        self._mss_helper: Optional[ScreenCapturer] = None

        use_dxcam = backend == "dxcam" or (backend == "auto" and dxcam is not None)
        if use_dxcam and dxcam is not None:
            try:
                self._camera = dxcam.create(output_color="RGB" if self.color else "GRAY")
                self._backend_name = "dxcam"
                return
            except Exception as exc:
                logger.warning("dxcam init failed (%s), falling back to mss.", exc)

        self._mss_helper = ScreenCapturer(
            window_title=window_title,
            target_width=width,
            target_height=height,
        )
        self._backend_name = "mss"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def set_format(self, height: int, width: int, color: bool) -> None:
        """Switch the capture to the picture the trainer asked for (grey / colour, any size) without restarting anything."""
        if (int(height), int(width), bool(color)) == (self.height, self.width, self.color):
            return
        self.height, self.width, self.color = int(height), int(width), bool(color)
        if self._mss_helper is not None:
            for name, val in (("target_width", self.width), ("target_height", self.height)):
                if hasattr(self._mss_helper, name):
                    setattr(self._mss_helper, name, val)
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            try:
                self._camera = dxcam.create(output_color="RGB" if self.color else "GRAY")
            except Exception as exc:  # fall back to the other capture path
                logger.warning("dxcam re-init failed (%s); using mss", exc)
                self._camera = None
                self._mss_helper = ScreenCapturer(window_title="Grand Theft Auto V", target_width=self.width, target_height=self.height)
        logger.info("Picture switched by the trainer: %dx%d %s", self.height, self.width, "RGB" if self.color else "grey")

    @property
    def frame_shape(self) -> tuple[int, ...]:
        return (self.height, self.width, 3) if self.color else (self.height, self.width)

    def _resize_color(self, arr: np.ndarray, is_bgra: bool) -> np.ndarray:
        """RGB frame at the profile size (dxcam gives RGB, mss gives BGRA)."""
        rgb = arr[:, :, 2::-1] if is_bgra else arr[:, :, :3]
        if rgb.shape[:2] != (self.height, self.width):
            if cv2 is not None:
                rgb = cv2.resize(np.ascontiguousarray(rgb), (self.width, self.height), interpolation=cv2.INTER_AREA)
            else:
                rgb = np.asarray(Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").resize((self.width, self.height), Image.Resampling.BILINEAR))
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def _resize_gray(self, gray_or_bgra: np.ndarray, is_gray: bool) -> np.ndarray:
        if cv2 is not None:
            gray = gray_or_bgra if is_gray else cv2.cvtColor(gray_or_bgra, cv2.COLOR_BGRA2GRAY)
            if gray.shape != (self.height, self.width):
                gray = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)
            return np.asarray(gray, dtype=np.uint8)

        mode = "L" if is_gray else "RGB"
        if not is_gray:
            raw_img = Image.fromarray(gray_or_bgra[:, :, :3][:, :, ::-1], mode="RGB").convert("L")
        else:
            raw_img = Image.fromarray(gray_or_bgra, mode=mode)
        if raw_img.size != (self.width, self.height):
            raw_img = raw_img.resize((self.width, self.height), Image.Resampling.BILINEAR)
        return np.asarray(raw_img, dtype=np.uint8)

    def grab_gray(self) -> np.ndarray:
        if self._camera is not None:
            frame = self._camera.grab()
            if frame is not None:
                arr = np.asarray(frame)
                if self.color and arr.ndim == 3 and arr.shape[2] >= 3:
                    return self._resize_color(arr, is_bgra=False)
                if arr.ndim == 3 and arr.shape[2] == 1:
                    arr = arr[:, :, 0]
                return self._resize_gray(arr, is_gray=(arr.ndim == 2))

        assert self._mss_helper is not None
        sct = self._mss_helper._ensure_sct()
        region = self._mss_helper._find_region()
        shot = sct.grab(region)
        bgra = np.asarray(shot, dtype=np.uint8)
        if self.color:
            return self._resize_color(bgra, is_bgra=True)
        return self._resize_gray(bgra, is_gray=False)

    def close(self) -> None:
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            self._camera = None
        if self._mss_helper is not None:
            self._mss_helper.close()
            self._mss_helper = None


class HybridDrivingActuator:
    """Executes driving [steering, throttle, handbrake] plus on-foot bailout/carjack/melee."""

    def __init__(
        self,
        backend: Literal["auto", "vgamepad", "keyboard"] = "auto",
        window_title: str = "Grand Theft Auto V",
        auto_focus: bool = True,
        keybindings: Optional[dict[str, Any]] = None,
    ) -> None:
        self._gamepad = None
        self._held_keys: set[str] = set()
        self._backend_name = "keyboard"
        self._reset_turn_sign = 1.0
        self._unstick_cycle = 0
        self._last_veh_toggle_at = 0.0
        self.window_title = window_title
        self.auto_focus = auto_focus
        self._last_focus_check = 0.0
        self._last_focus_warn = 0.0

        kb = load_keybindings() if keybindings is None else keybindings
        drv = {**DEFAULT_KEYBINDINGS["driving"], **(kb.get("driving") or {})}
        foot = {**DEFAULT_KEYBINDINGS["on_foot"], **(kb.get("on_foot") or {})}
        combat = {**DEFAULT_KEYBINDINGS["combat_mouse"], **(kb.get("combat_mouse") or {})}
        self.key_accelerate = str(drv["accelerate"])
        self.key_brake = str(drv["brake_reverse"])
        self.key_left = str(drv["steer_left"])
        self.key_right = str(drv["steer_right"])
        self.key_handbrake = str(drv["handbrake"])
        self.key_foot_forward = str(foot["move_forward"])
        self.key_sprint = str(foot["sprint"])
        self.key_jump = str(foot["jump"])
        self.key_enter_exit = str(foot["enter_exit_vehicle"])
        self.key_melee = str(foot["melee_attack"])
        self.weapon_keys = {**DEFAULT_KEYBINDINGS.get("weapon_slots", {}), **(kb.get("weapon_slots") or {})}
        self.camera_sensitivity = float(combat["camera_sensitivity"])

        use_vg = backend == "vgamepad" or (backend == "auto" and vg is not None)
        if use_vg and vg is not None:
            try:
                self._gamepad = vg.VX360Gamepad()
                self._backend_name = "vgamepad"
                return
            except Exception as exc:
                logger.warning("vgamepad init failed (%s), falling back to keyboard.", exc)

        if pydirectinput is None:
            self._backend_name = "noop"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def _foreground_title(self) -> str:
        if not hasattr(ctypes, "windll"):
            return self.window_title
        try:
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            if not hwnd:
                return ""
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
            return buf.value
        except Exception:
            return ""

    def _ensure_game_focus(self, force: bool = False) -> None:
        if self._gamepad is not None or pydirectinput is None or not hasattr(ctypes, "windll"):
            return
        now = time.monotonic()
        if not force and (now - self._last_focus_check) < 2.0:
            return
        self._last_focus_check = now
        fg = self._foreground_title()
        if self.window_title.lower() in fg.lower():
            return
        if self.auto_focus and gw is not None:
            try:
                for win in gw.getWindowsWithTitle(self.window_title):
                    if not win.isMinimized:
                        win.activate()
                        time.sleep(0.05)
                        fg = self._foreground_title()
                        if self.window_title.lower() in fg.lower():
                            logger.info("Focused '%s' window for DirectInput.", fg)
                            return
            except Exception:
                pass
        if (now - self._last_focus_warn) >= 5.0:
            self._last_focus_warn = now
            logger.warning(
                "Foreground window is %r (not %r) — click inside GTA V or run as Admin!",
                fg,
                self.window_title,
            )

    def _sync_keys(self, target: set[str]) -> None:
        if pydirectinput is None:
            self._held_keys = set(target)
            return
        if target:
            self._ensure_game_focus()
        for key in list(self._held_keys - target):
            pydirectinput.keyUp(key)
        for key in list(target - self._held_keys):
            pydirectinput.keyDown(key)
        self._held_keys = set(target)

    def click_fire(self, hold: float = 0.05) -> None:
        """One left-click: fires the weapon along the crosshair (only meaningful while aiming with the right button)."""
        if pydirectinput is None:
            return
        try:
            pydirectinput.mouseDown(button="left")
            time.sleep(max(0.02, hold))
            pydirectinput.mouseUp(button="left")
        except Exception:
            pass

    def set_aim(self, on: bool) -> None:
        """Hold / release the right mouse button (GTA aim) so the pistol is raised while the agent is shooting."""
        on = bool(on)
        if on == getattr(self, "_aim_held", False) or pydirectinput is None:
            self._aim_held = on if pydirectinput is None else getattr(self, "_aim_held", False)
            return
        try:
            if on:
                self._ensure_game_focus()
                pydirectinput.mouseDown(button="right")
            else:
                pydirectinput.mouseUp(button="right")
            self._aim_held = on
        except Exception:  # never let an input glitch kill the server loop
            self._aim_held = False

    def _tap_key(self, key: str, hold: float = 0.06) -> None:
        if pydirectinput is None:
            return
        self._ensure_game_focus()
        pydirectinput.keyDown(key)
        time.sleep(hold)
        pydirectinput.keyUp(key)

    def face(self, turn_deg: float) -> None:
        """Turn the camera (and with it the player) by up to ~45 degrees per tick towards a signed angle."""
        dx = int(max(-160, min(160, round(float(turn_deg) * self.camera_sensitivity))))
        if dx:
            _send_relative_mouse(dx, 0)

    def melee_press(self) -> None:
        """The melee attack key (R): punches with bare hands, swings a bat / knife."""
        self._tap_key(self.key_melee, hold=0.06)

    def equip(self, slot: str) -> None:
        """Take a weapon out with its slot key from keybindings.json (weapon_slots): 'pistol', 'smg', 'unarmed' ..."""
        key = self.weapon_keys.get(slot)
        if key:
            self._tap_key(str(key), hold=0.06)

    def apply_step(
        self,
        steering: float,
        throttle_brake: float,
        duration_sec: float,
        handbrake: bool = False,
    ) -> None:
        steer = clamp_float(steering)
        throttle = clamp_float(throttle_brake)
        tick = max(0.01, float(duration_sec))

        if self._gamepad is not None:
            self._gamepad.left_joystick_float(x_value_float=steer, y_value_float=0.0)
            self._gamepad.right_trigger_float(value_float=max(0.0, throttle))
            self._gamepad.left_trigger_float(value_float=max(0.0, -throttle))
            if handbrake:
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
            else:
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
            self._gamepad.update()
            time.sleep(tick)
            return

        base_keys: set[str] = set()
        if throttle > 0.15:
            base_keys.add(self.key_accelerate)
        elif throttle < -0.15:
            base_keys.add(self.key_brake)
        if handbrake:
            base_keys.add(self.key_handbrake)

        steer_mag = abs(steer)
        if steer_mag <= 0.15:
            self._sync_keys(base_keys)
            time.sleep(tick)
            return

        steer_key = self.key_left if steer < 0.0 else self.key_right
        self._sync_keys(base_keys | {steer_key})
        if steer_mag >= 0.85:
            time.sleep(tick)
            return

        hold_sec = tick * steer_mag
        rest_sec = max(0.0, tick - hold_sec)
        time.sleep(hold_sec)
        if rest_sec > 0.002:
            self._sync_keys(base_keys)
            time.sleep(rest_sec)

    def apply_on_foot_step(
        self,
        steering: float,
        throttle_brake: float,
        duration_sec: float,
        action_btn: bool = False,
        jump: bool = False,
        near_ped: bool = False,
        near_veh: bool = False,
        entering_vehicle: bool = False,
        cam_player_angle: float = 0.0,
        cam_pitch: float = -8.0,
        unstick_mode: bool = False,
        allow_board: bool = True,
        aim_pitch: Optional[float] = None,
    ) -> None:
        """Execute one continuous RL action step while on foot (mouse + W normally; A/D/S only to unstick).

        aim_pitch (-1..1) is the agent's look-up/down command: the camera is driven toward -8 + 30 * aim_pitch degrees
        (-38 = looking down at the ground, +22 = looking up). None keeps the old fixed eye-level camera."""
        tick = max(0.01, float(duration_sec))
        if entering_vehicle:
            self.release_all()
            time.sleep(tick)
            return

        steer = clamp_float(steering)
        throttle = clamp_float(throttle_brake)
        now = time.monotonic()

        # Closed-loop camera alignment behind player's back & eye-level pitch
        align_yaw_err = float(cam_player_angle) if abs(cam_player_angle) > 12.0 else 0.0
        pitch_err = (-8.0 - float(cam_pitch)) if (cam_pitch < -18.0 or cam_pitch > 10.0) else 0.0
        if aim_pitch is not None:
            target_pitch = -8.0 + 30.0 * clamp_float(aim_pitch)
            err = target_pitch - float(cam_pitch)
            # Aiming needs a fine crosshair (a head at 10 m is only ~3 degrees): small dead band while the aim button
            # is held, a wider one while just walking so the camera does not jitter.
            band = 0.7 if getattr(self, "_aim_held", False) else 2.5
            pitch_err = err if abs(err) > band else 0.0

        if self._gamepad is not None:
            move_fwd = throttle if throttle > 0.12 else 0.0
            turn_cam = clamp_float((1.0 if (throttle < -0.35 and abs(steer) <= 0.25) else steer) + (align_yaw_err / 45.0))
            pitch_cam = clamp_float(pitch_err / 35.0)
            self._gamepad.left_joystick_float(x_value_float=(steer if unstick_mode else 0.0), y_value_float=(throttle if unstick_mode else move_fwd))
            self._gamepad.right_joystick_float(x_value_float=turn_cam, y_value_float=pitch_cam)
            if throttle > 0.35:
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            else:
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            self._gamepad.update()
            if allow_board and (action_btn or jump) and near_veh and (not jump) and (now - self._last_veh_toggle_at) >= 4.0:
                self._last_veh_toggle_at = now
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                self._gamepad.update()
                time.sleep(0.08)
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                self._gamepad.update()
            elif action_btn and near_ped and (not jump):
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                self._gamepad.update()
                time.sleep(0.06)
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                self._gamepad.update()
            elif jump or (action_btn and unstick_mode):
                self.trigger_jump(hold=0.10)
            time.sleep(tick)
            return

        self._ensure_game_focus()
        # Mouse + W by default so player always faces away from camera; A/D/S only when unstick_mode=True
        dx_steer = 0
        if throttle < -0.25 and abs(align_yaw_err) <= 12.0:
            turn_sign = -1.0 if steer < -0.05 else 1.0
            dx_steer = int(round(turn_sign * min(140.0, max(60.0, (0.5 + abs(steer)) * 28.0 * self.camera_sensitivity))))
        elif abs(steer) > 0.10:
            dx_steer = int(max(-110, min(110, round(steer * 28.0 * self.camera_sensitivity))))
        dx_align = int(max(-160, min(160, round(align_yaw_err * 0.85 * self.camera_sensitivity)))) if align_yaw_err != 0.0 else 0
        dx = int(max(-180, min(180, dx_steer + dx_align)))
        dy = int(max(-55, min(55, round(-pitch_err * 0.7 * self.camera_sensitivity)))) if pitch_err != 0.0 else 0
        if dx != 0 or dy != 0:
            _send_relative_mouse(dx, dy)

        keys: set[str] = set()
        if unstick_mode:
            if throttle > 0.12:
                keys.add(self.key_foot_forward)
                if throttle > 0.35:
                    keys.add(self.key_sprint)
            elif throttle < -0.25:
                keys.add(self.key_brake)
            if abs(steer) > 0.35:
                keys.add(self.key_left if steer < 0.0 else self.key_right)
        else:
            if throttle > 0.12:
                keys.add(self.key_foot_forward)
                if throttle > 0.35:
                    keys.add(self.key_sprint)
        self._sync_keys(keys)

        # Auto-board when walking straight into a healthy unlocked vehicle or pressing action near it
        should_board = allow_board and near_veh and (not jump) and (action_btn or throttle > 0.15)
        if should_board and (now - self._last_veh_toggle_at) >= 2.0:
            self._last_veh_toggle_at = now
            self._sync_keys(set())
            self._tap_key(self.key_enter_exit, hold=0.08)
        elif action_btn and near_ped and (not jump):
            self._tap_key(self.key_melee, hold=0.06)
        elif jump or (action_btn and unstick_mode):
            # The 'action' output no longer jumps by itself: the policy was holding it ~always, so the player hopped
            # constantly. Jumps now come only from the server's own obstacle recovery (unstick_mode) or an explicit jump.
            self.trigger_jump(hold=0.10)

        time.sleep(tick)

    def reset_on_foot(self, turn_deg: float = 0.0, back_sec: float = 0.35, fwd_sec: float = 0.45) -> None:
        """Back off a wall, rotate camera away, jump clear, and step forward on foot."""
        self.release_all()
        if back_sec <= 0.0 and fwd_sec <= 0.0:
            return
        if abs(turn_deg) > 10.0:
            pan_deg = max(-150.0, min(150.0, float(turn_deg)))
        else:
            pan_deg = 120.0 * self._reset_turn_sign
            self._reset_turn_sign *= -1.0

        if self._gamepad is not None:
            if back_sec > 0.0:
                self._gamepad.left_joystick_float(x_value_float=0.0, y_value_float=-0.8)
                self._gamepad.right_joystick_float(x_value_float=1.0 if pan_deg > 0 else -1.0, y_value_float=0.0)
                self._gamepad.update()
                time.sleep(back_sec)
            if fwd_sec > 0.0:
                self._gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.8)
                self._gamepad.right_joystick_float(x_value_float=0.0, y_value_float=0.0)
                self._gamepad.update()
                self.trigger_jump(hold=0.10)
                time.sleep(fwd_sec)
            self.release_all()
            return

        self._ensure_game_focus()
        if back_sec > 0.0:
            self._sync_keys({self.key_brake})
            time.sleep(back_sec)
            self._sync_keys(set())
        dx = int(max(-420, min(420, round(pan_deg * self.camera_sensitivity))))
        if dx != 0:
            _send_relative_mouse(dx, 0)
        if fwd_sec > 0.0:
            self._sync_keys({self.key_foot_forward})
            self.trigger_jump(hold=0.10)
            time.sleep(fwd_sec)
        self.release_all()

    def reset_vehicle(
        self, reverse_sec: float, forward_sec: float = 0.35, turn_dir: float = 0.0
    ) -> None:
        self.release_all()
        if reverse_sec <= 0.0:
            return

        mode = self._unstick_cycle % 4
        self._unstick_cycle += 1

        # Cycle across 4 multi-directional escape moves:
        # 0: reverse left + fwd right | 1: reverse right + fwd left
        # 2: reverse straight + fwd left | 3: reverse wiggle (left+right) + fwd right
        if mode == 0:
            turn_sign = 1.0 if abs(turn_dir) > 0.1 and turn_dir > 0.0 else (-1.0 if abs(turn_dir) > 0.1 else -1.0)
        elif mode == 1:
            turn_sign = 1.0
        elif mode == 2:
            turn_sign = 0.0
        else:
            turn_sign = 1.0

        fwd_sec = max(forward_sec, 0.45)

        if self._gamepad is not None:
            if mode == 3:
                half_rev = max(0.01, reverse_sec * 0.55)
                self._gamepad.left_joystick_float(x_value_float=-0.9, y_value_float=0.0)
                self._gamepad.right_trigger_float(value_float=0.0)
                self._gamepad.left_trigger_float(value_float=0.85)
                self._gamepad.update()
                time.sleep(half_rev)
                self._gamepad.left_joystick_float(x_value_float=0.9, y_value_float=0.0)
                self._gamepad.update()
                time.sleep(half_rev)
            else:
                self._gamepad.left_joystick_float(x_value_float=-turn_sign * 0.9, y_value_float=0.0)
                self._gamepad.right_trigger_float(value_float=0.0)
                self._gamepad.left_trigger_float(value_float=0.85)
                self._gamepad.update()
                time.sleep(reverse_sec * (1.25 if mode == 2 else 1.0))
            self.release_all()
            if fwd_sec > 0.0:
                time.sleep(0.06)
                fwd_sign = -1.0 if mode == 2 else turn_sign
                turn_fwd = fwd_sec * 0.65
                straight_fwd = max(0.05, fwd_sec - turn_fwd)
                self._gamepad.left_joystick_float(x_value_float=fwd_sign * 0.9, y_value_float=0.0)
                self._gamepad.right_trigger_float(value_float=0.65)
                self._gamepad.left_trigger_float(value_float=0.0)
                self._gamepad.update()
                time.sleep(turn_fwd)
                self._gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
                self._gamepad.update()
                time.sleep(straight_fwd)
                self.release_all()
                time.sleep(0.06)
            return

        if mode == 3:
            half_rev = max(0.01, reverse_sec * 0.55)
            self._sync_keys({self.key_brake, self.key_left})
            time.sleep(half_rev)
            self._sync_keys({self.key_brake, self.key_right})
            time.sleep(half_rev)
        elif mode == 2:
            self._sync_keys({self.key_brake})
            time.sleep(reverse_sec * 1.25)
        else:
            rev_key = self.key_left if turn_sign > 0.0 else self.key_right
            self._sync_keys({self.key_brake, rev_key})
            time.sleep(reverse_sec)
        self.release_all()
        if fwd_sec > 0.0:
            time.sleep(0.06)
            fwd_sign = -1.0 if mode == 2 else turn_sign
            fwd_key = self.key_right if fwd_sign > 0.0 else self.key_left
            turn_fwd = fwd_sec * 0.65
            straight_fwd = max(0.05, fwd_sec - turn_fwd)
            self._sync_keys({self.key_accelerate, fwd_key})
            time.sleep(turn_fwd)
            self._sync_keys({self.key_accelerate})
            time.sleep(straight_fwd)
            self.release_all()
            time.sleep(0.06)

    def bail_out_vehicle(self) -> None:
        """Exit a dying/burning vehicle via F (or Xbox Y)."""
        self.release_all()
        if self._gamepad is not None:
            self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
            self._gamepad.update()
            time.sleep(0.08)
            self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
            self._gamepad.update()
            return
        self._tap_key(self.key_enter_exit, hold=0.08)

    def trigger_jump(self, hold: float = 0.12) -> None:
        """Trigger an on-foot jump/vault, briefly releasing sprint so GTA V registers Space cleanly."""
        if self._gamepad is not None:
            self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
            self._gamepad.update()
            time.sleep(max(0.04, hold))
            self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
            self._gamepad.update()
            return
        prev_held = set(self._held_keys)
        if self.key_sprint in prev_held or self.key_jump in prev_held:
            self._sync_keys(prev_held - {self.key_sprint, self.key_jump})
            time.sleep(0.02)
        self._tap_key(self.key_jump, hold=max(0.04, hold))
        if prev_held:
            self._sync_keys(prev_held)

    def on_foot_step(
        self,
        turn_deg: float = 0.0,
        sprint: bool = False,
        walk: bool = False,
        jump: bool = False,
        tap_f: bool = False,
        melee: bool = False,
        hold_sec: float = 0.15,
    ) -> None:
        """Apply one on-foot survival step (pan camera, walk/sprint, jump, punch, hijack)."""
        if self._gamepad is not None:
            steer_x = clamp_float(turn_deg / 60.0)
            move_y = 1.0 if (walk or sprint) else 0.0
            self._gamepad.left_joystick_float(x_value_float=steer_x, y_value_float=move_y)
            if sprint:
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            else:
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            self._gamepad.update()
            if jump:
                self.trigger_jump(hold=0.12)
            if melee:
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                self._gamepad.update()
                time.sleep(0.06)
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                self._gamepad.update()
            if tap_f:
                self._gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                self._gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                self._gamepad.update()
                time.sleep(0.08)
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                self._gamepad.update()
            time.sleep(max(0.02, hold_sec))
            return

        self._ensure_game_focus()
        effective_turn = 0.0 if abs(turn_deg) < 6.0 else turn_deg
        dx = int(max(-160, min(160, round(effective_turn * self.camera_sensitivity))))
        if dx != 0:
            _send_relative_mouse(dx, 0)

        keys: set[str] = set()
        if walk or sprint:
            keys.add(self.key_foot_forward)
        if sprint:
            keys.add(self.key_sprint)
        self._sync_keys(keys)

        if jump:
            self.trigger_jump(hold=0.12)
        if melee:
            self._tap_key(self.key_melee, hold=0.06)
        if tap_f:
            self._sync_keys(set())
            self._tap_key(self.key_enter_exit, hold=0.08)

        time.sleep(max(0.02, hold_sec))

    def release_all(self) -> None:
        self.set_aim(False)  # never leave the right mouse button held
        if self._gamepad is not None:
            try:
                self._gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
                self._gamepad.right_joystick_float(x_value_float=0.0, y_value_float=0.0)
                self._gamepad.right_trigger_float(value_float=0.0)
                self._gamepad.left_trigger_float(value_float=0.0)
                self._gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                self._gamepad.update()
            except Exception:
                pass
        self._sync_keys(set())

    def close(self) -> None:
        self.release_all()


class DrivingRewardTracker:
    """Computes step rewards and crash/offroad/stuck/damage termination flags."""

    def __init__(
        self,
        terminate_on_crash: bool = True,
        terminate_offroad_steps: int = 0,
        terminate_stuck_steps: int = 40,
        min_engine_health: float = 300.0,
        min_body_health: float = 300.0,
        max_episode_steps: int = 1500,
    ) -> None:
        self.terminate_on_crash = terminate_on_crash
        self.terminate_offroad_steps = terminate_offroad_steps
        self.terminate_stuck_steps = terminate_stuck_steps
        self.min_engine_health = min_engine_health
        self.min_body_health = min_body_health
        self.max_episode_steps = max_episode_steps
        self.prev_health: Optional[float] = None
        self.prev_engine_health: Optional[float] = None
        self.prev_wanted_level: int = 0
        self.prev_steer: float = 0.0
        self._pos_history: deque[tuple[float, float]] = deque(maxlen=20)
        self._long_pos_history: deque[tuple[float, float]] = deque(maxlen=80)
        self._recent_cells: deque[tuple[int, int]] = deque(maxlen=32)
        self._zone_camp_steps: int = 0
        self.episode_start_pos: Optional[tuple[float, float]] = None
        self.episode_max_disp: float = 0.0
        self.stuck_anchor_pos: Optional[tuple[float, float]] = None
        self.stuck_resets_same_spot: int = 0
        self.last_terminated_low_travel: bool = False
        self.offroad_steps = 0
        self.stuck_steps = 0
        self.episode_steps = 0
        self.crash_grace_until = 0.0

    def on_reset(self, pkt: Optional[TelemetryPacket], grace_sec: float = 4.0) -> None:
        self.prev_health = pkt.body_health if pkt is not None else None
        self.prev_engine_health = pkt.engine_health if pkt is not None else None
        self.prev_wanted_level = pkt.wanted_level if pkt is not None else 0
        self.prev_steer = 0.0
        self._pos_history.clear()
        self._long_pos_history.clear()
        self._zone_camp_steps = 0
        self.episode_start_pos = None
        self.episode_max_disp = 0.0
        if pkt is not None and pkt.pos_x is not None and pkt.pos_y is not None:
            self._pos_history.append((pkt.pos_x, pkt.pos_y))
            self._long_pos_history.append((pkt.pos_x, pkt.pos_y))
            self.episode_start_pos = (pkt.pos_x, pkt.pos_y)
            cell = (int(math.floor(pkt.pos_x / 10.0)), int(math.floor(pkt.pos_y / 10.0)))
            if cell not in self._recent_cells:
                self._recent_cells.append(cell)
        self.last_terminated_low_travel = False
        self.offroad_steps = 0
        self.stuck_steps = 0
        self.episode_steps = 0
        self.crash_grace_until = time.monotonic() + max(0.0, grace_sec)

    def should_abandon_stuck_car(self, pkt: Optional[TelemetryPacket]) -> bool:
        """True when consecutive episodes keep ending within 10m without making progress."""
        if pkt is None or not pkt.in_vehicle or not self.last_terminated_low_travel:
            return False
        if pkt.pos_x is not None and pkt.pos_y is not None:
            if self.stuck_anchor_pos is None:
                self.stuck_anchor_pos = (pkt.pos_x, pkt.pos_y)
                self.stuck_resets_same_spot = 1
            else:
                moved = math.hypot(pkt.pos_x - self.stuck_anchor_pos[0], pkt.pos_y - self.stuck_anchor_pos[1])
                if moved < 2.0:
                    self.stuck_resets_same_spot += 1
                else:
                    self.stuck_anchor_pos = (pkt.pos_x, pkt.pos_y)
                    self.stuck_resets_same_spot = 1
        else:
            self.stuck_resets_same_spot += 1

        if self.stuck_resets_same_spot >= 4:
            self.stuck_resets_same_spot = 0
            self.stuck_anchor_pos = None
            return True
        return False

    def needs_vehicle_recovery(self, pkt: Optional[TelemetryPacket]) -> bool:
        if pkt is None:
            return False
        if pkt.is_dead or not pkt.in_vehicle:
            return True
        if not pkt.is_driveable:
            return True
        if pkt.engine_health < self.min_engine_health or pkt.body_health < self.min_body_health:
            return True
        return False

    def evaluate(
        self, pkt: Optional[TelemetryPacket], steering: float = 0.0
    ) -> tuple[float, bool, bool, dict[str, Any]]:
        self.episode_steps += 1
        truncated = self.max_episode_steps > 0 and self.episode_steps >= self.max_episode_steps

        if pkt is None:
            return 0.0, False, truncated, {
                "telemetry_ok": False,
                "in_vehicle": None,
                "episode_steps": self.episode_steps,
            }

        if pkt.is_dead or not pkt.in_vehicle:
            return -15.0, True, truncated, {
                "telemetry_ok": True,
                "in_vehicle": pkt.in_vehicle,
                "is_dead": pkt.is_dead,
                "wanted_level": pkt.wanted_level,
                "pos_x": round(pkt.pos_x, 2) if pkt.pos_x is not None else None,
                "pos_y": round(pkt.pos_y, 2) if pkt.pos_y is not None else None,
                "episode_steps": self.episode_steps,
            }

        health_drop = 0.0 if self.prev_health is None else max(0.0, self.prev_health - pkt.body_health)
        eng_drop = 0.0 if self.prev_engine_health is None else max(0.0, self.prev_engine_health - pkt.engine_health)
        escaped_police = self.prev_wanted_level > 0 and pkt.wanted_level == 0
        self.prev_health = pkt.body_health
        self.prev_engine_health = pkt.engine_health
        self.prev_wanted_level = pkt.wanted_level

        in_grace = (time.monotonic() < self.crash_grace_until) and (self.episode_steps <= 4)
        is_crash = (not in_grace) and (pkt.crashed or health_drop > 1.0 or eng_drop > 5.0)
        is_wrecked = (
            (not pkt.is_driveable)
            or (pkt.engine_health < self.min_engine_health)
            or (pkt.body_health < self.min_body_health)
        )

        # Rolling displacement, long-window circling check & 10m grid novelty
        net_disp = None
        long_disp = None
        cell: Optional[tuple[int, int]] = None
        new_zone = False
        if pkt.pos_x is not None and pkt.pos_y is not None:
            if self.episode_start_pos is None:
                self.episode_start_pos = (pkt.pos_x, pkt.pos_y)
            travel = math.hypot(pkt.pos_x - self.episode_start_pos[0], pkt.pos_y - self.episode_start_pos[1])
            if travel > self.episode_max_disp:
                self.episode_max_disp = travel
            self._pos_history.append((pkt.pos_x, pkt.pos_y))
            self._long_pos_history.append((pkt.pos_x, pkt.pos_y))
            if len(self._pos_history) >= self._pos_history.maxlen:
                x0, y0 = self._pos_history[0]
                net_disp = math.hypot(pkt.pos_x - x0, pkt.pos_y - y0)
            if len(self._long_pos_history) >= self._long_pos_history.maxlen:
                lx0, ly0 = self._long_pos_history[0]
                long_disp = math.hypot(pkt.pos_x - lx0, pkt.pos_y - ly0)
            cell = (int(math.floor(pkt.pos_x / 10.0)), int(math.floor(pkt.pos_y / 10.0)))
            if cell not in self._recent_cells:
                self._recent_cells.append(cell)
                new_zone = True
                self._zone_camp_steps = 0
            else:
                self._zone_camp_steps += 1

        hiding_unseen = pkt.wanted_level > 0 and pkt.stars_flashing
        spotted_wanted = pkt.wanted_level > 0 and not pkt.stars_flashing

        circling_in_place = (long_disp is not None and long_disp < 8.0) or (self._zone_camp_steps >= 35)
        not_moving = (pkt.speed < 1.5) or (net_disp is not None and net_disp < 2.5) or circling_in_place
        if not not_moving and self.episode_max_disp >= 10.0:
            self.stuck_resets_same_spot = 0
            self.stuck_anchor_pos = None

        alignment = math.cos(math.radians(pkt.heading_diff))
        speed_weight = 0.40 if spotted_wanted else 0.30
        # Zero speed reward when trapped in one place or driving circles inside visited cells
        cramped = (net_disp is not None and net_disp < 2.5) or (long_disp is not None and long_disp < 8.0) or (self._zone_camp_steps >= 25)
        effective_speed = 0.0 if cramped else pkt.speed
        reward = float(effective_speed * alignment * speed_weight)

        if new_zone and not hiding_unseen:
            reward += 1.5
        elif not hiding_unseen and self._zone_camp_steps >= 25:
            # Penalize looping/circling inside already-visited 10m map cells
            zone_scale = 1.0 + min(4.0, (self._zone_camp_steps - 25) / 15.0)
            reward -= 0.25 * zone_scale

        # Smooth steering bonus / anti-zig-zag penalty when moving
        steer_delta = abs(float(steering) - self.prev_steer)
        self.prev_steer = float(steering)
        if effective_speed > 3.0:
            reward -= 0.05 * steer_delta

        if escaped_police:
            reward += 20.0

        off_road = (not pkt.on_road) or (pkt.road_dist > 5.0)
        if hiding_unseen:
            # Police lost sight (stars flashing): hiding quietly helps clear wanted level
            if pkt.speed < 2.0:
                reward += 0.35
            self.offroad_steps = 0
        elif off_road:
            self.offroad_steps += 1
            reward -= 1.5
        else:
            self.offroad_steps = 0
            if effective_speed >= 4.0 and alignment > 0.65:
                reward += 0.25

        terminated = False
        if is_crash or is_wrecked:
            reward -= 10.0
            if self.terminate_on_crash or is_wrecked:
                terminated = True

        if self.terminate_offroad_steps > 0 and self.offroad_steps >= self.terminate_offroad_steps:
            reward -= 5.0
            terminated = True

        # Escalating non-movement penalty unless hiding unseen from police
        is_stuck = False
        if hiding_unseen:
            self.stuck_steps = 0
        elif (not in_grace) and not_moving:
            self.stuck_steps += 1
            stall_scale = 1.0 + min(4.0, self.stuck_steps / 5.0)
            base_stall = 0.6 if spotted_wanted else 0.3
            reward -= base_stall * stall_scale
            if self.terminate_stuck_steps > 0 and self.stuck_steps >= self.terminate_stuck_steps:
                reward -= 8.0
                terminated = True
                is_stuck = True
        else:
            self.stuck_steps = 0

        if terminated and (is_stuck or self.episode_max_disp < 10.0):
            self.last_terminated_low_travel = True

        age_ms = max(0.0, (time.monotonic() - pkt.received_at) * 1000.0)
        info = {
            "telemetry_ok": True,
            "speed": round(pkt.speed, 3),
            "net_disp": round(net_disp, 2) if net_disp is not None else None,
            "max_disp": round(self.episode_max_disp, 2),
            "long_disp": round(long_disp, 2) if long_disp is not None else None,
            "zone_camp": self._zone_camp_steps,
            "new_zone": new_zone,
            "pos_x": round(pkt.pos_x, 2) if pkt.pos_x is not None else None,
            "pos_y": round(pkt.pos_y, 2) if pkt.pos_y is not None else None,
            "trapped_resets": self.stuck_resets_same_spot,
            "road_dist": round(pkt.road_dist, 3),
            "on_road": pkt.on_road,
            "heading_diff": round(pkt.heading_diff, 2),
            "crashed": is_crash,
            "wrecked": is_wrecked,
            "stuck": is_stuck,
            "stuck_steps": self.stuck_steps,
            "hiding_unseen": hiding_unseen,
            "escaped_police": escaped_police,
            "body_health": round(pkt.body_health, 1),
            "engine_health": round(pkt.engine_health, 1),
            "wanted_level": pkt.wanted_level,
            "stars_flashing": pkt.stars_flashing,
            "in_vehicle": pkt.in_vehicle,
            "veh_id": pkt.veh_id,
            "offroad_steps": self.offroad_steps,
            "episode_steps": self.episode_steps,
            "telemetry_age_ms": round(age_ms, 2),
        }
        return float(reward), terminated, truncated, info


class RLBridgeServer:
    """Lockstep RPC server with Phase 2 vehicle survival & auto-carjack supervisor."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_RL_PORT,
        telemetry_port: int = DEFAULT_TELEMETRY_PORT,
        transport: TransportKind = "tcp",
        step_tick_sec: float = 0.050,
        reset_reverse_sec: float = 1.1,
        reset_forward_sec: float = 0.22,
        allow_reverse: bool = False,
        auto_recover_vehicle: bool = True,
        recovery_timeout_sec: float = 20.0,
        terminate_on_crash: bool = True,
        terminate_offroad_steps: int = 0,
        terminate_stuck_steps: int = 40,
        max_episode_steps: int = 1500,
        grabber: Optional[FrameGrabber] = None,
        actuator: Optional[Actuator] = None,
        telemetry: Optional[TelemetryListener] = None,
        commands: Optional[Any] = None,
        command_port: int = DEFAULT_COMMAND_PORT,
        crosshair_fire: bool = True,
        human: Optional[Any] = None,
        menu: Optional[Any] = None,
        activities: Optional[ActivityRegistry] = None,
        constraints: Optional[ConstraintSet] = None,
        demo_max_hold_sec: float = 4.0,
    ) -> None:
        self.host = host
        self.menu = menu  # ActivityMenu (which activity is being practised)
        self.activities = activities if activities is not None else ActivityRegistry()
        self.constraints = constraints if constraints is not None else ConstraintSet()
        self.demo_max_hold_sec = float(demo_max_hold_sec)
        self._pack_count = 0
        self._swings = 0  # melee swings / punches attempted (agent clicks and human presses), cumulative; goes into raw['swings']
        self._last_swing_at = 0.0
        self._sent_versions: tuple[int, int] = (-1, -1)
        self._invalid_until = 0.0
        self._last_demo_pos: Optional[tuple[float, float]] = None
        self.human = human  # HumanRecorder: press the demo key in game to take over; the agent learns from it
        self._demo_released = False
        # True: fire = left mouse click while aiming (right mouse held): the bullet goes where the crosshair points.
        # False: the in-game script shoots the nearest target by itself (old auto-aim).
        self.crosshair_fire = bool(crosshair_fire)
        self.commands = commands if commands is not None else ScriptCommandSender(port=command_port)
        self.task_id: int = 0
        self.request_errors: int = 0
        self._last_exit_at: float = 0.0
        self.port = port
        self.transport = transport
        self.step_tick_sec = max(0.0, step_tick_sec)
        self.reset_reverse_sec = max(0.0, reset_reverse_sec)
        self.reset_forward_sec = max(0.0, reset_forward_sec)
        self.allow_reverse = allow_reverse
        self.auto_recover_vehicle = auto_recover_vehicle
        self.recovery_timeout_sec = max(1.0, float(recovery_timeout_sec))
        self.grabber = grabber or GrayscaleScreenGrabber()
        self.actuator = actuator or HybridDrivingActuator()
        self.telemetry = telemetry or TelemetryListener(host="127.0.0.1", port=telemetry_port)
        self.tracker = DrivingRewardTracker(
            terminate_on_crash=terminate_on_crash,
            terminate_offroad_steps=terminate_offroad_steps,
            terminate_stuck_steps=terminate_stuck_steps,
            max_episode_steps=max_episode_steps,
        )
        self.stop_event = threading.Event()
        self._bound_port: int = port
        self._recent_step_times: deque[float] = deque(maxlen=30)
        self._missing_telem_steps = 0
        self._abandoned_veh_ids: dict[int, float] = {}
        self._foot_last_pos: Optional[tuple[float, float]] = None
        self._foot_still_steps: int = 0
        self._foot_hist: deque[tuple[float, float]] = deque(maxlen=12)

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def recover_into_healthy_vehicle(self, force_abandon: bool = False) -> dict[str, Any]:
        """Bail out of wrecked or hopelessly stuck cars, survive threats, and hijack a new car."""
        pkt = self.telemetry.get_latest()
        if not force_abandon and not self.tracker.needs_vehicle_recovery(pkt):
            return {"recovered": False}

        now_m = time.monotonic()
        self._abandoned_veh_ids = {
            vid: ts for vid, ts in self._abandoned_veh_ids.items() if (now_m - ts) < 18.0
        }
        abandoned_id = pkt.veh_id if (force_abandon and pkt is not None and pkt.veh_id >= 0) else -1
        if abandoned_id >= 0:
            if len(self._abandoned_veh_ids) > 16:
                self._abandoned_veh_ids.clear()
            self._abandoned_veh_ids[abandoned_id] = now_m

        logger.info("Starting vehicle recovery (abandon=%s in_veh=%s eng_hp=%.1f body_hp=%.1f dead=%s)",
                    force_abandon,
                    pkt.in_vehicle if pkt else None,
                    pkt.engine_health if pkt else -1.0,
                    pkt.body_health if pkt else -1.0,
                    pkt.is_dead if pkt else False)
        started_at = time.monotonic()
        deadline = started_at + self.recovery_timeout_sec
        fallback_allow_abandoned_after = min(12.0, 0.5 * self.recovery_timeout_sec)
        last_bail_at = 0.0
        last_hijack_at = 0.0
        prev_dist = -1.0
        last_foot_pos: Optional[tuple[float, float]] = None
        foot_stuck_iters = 0
        wall_detour_iters = 0
        wall_escape_turn = 0.0
        wall_attempts = 0
        stall_iters = 0
        # Only sprint away from a driveway/alley if we are actually bailing out of a stuck car
        walked_clear = not (pkt is not None and pkt.in_vehicle)
        actions_taken = {"abandoned": force_abandon, "bailed": False, "melee": 0, "jumps": 0, "hijacks": 0}

        while time.monotonic() < deadline and not self.stop_event.is_set():
            pkt = self.telemetry.get_latest()
            if pkt is None:
                time.sleep(0.1)
                continue

            if pkt.is_dead:
                self.actuator.release_all()
                time.sleep(0.25)
                continue

            now_m = time.monotonic()
            allow_abandoned_fallback = (now_m - started_at) >= fallback_allow_abandoned_after
            active_abandoned = {
                vid: ts for vid, ts in self._abandoned_veh_ids.items() if (now_m - ts) < 18.0
            }
            self._abandoned_veh_ids = active_abandoned

            if pkt.in_vehicle:
                is_abandoned_car = (
                    not allow_abandoned_fallback
                    and pkt.veh_id >= 0
                    and pkt.veh_id in active_abandoned
                )
                is_healthy = pkt.is_driveable and pkt.engine_health >= self.tracker.min_engine_health and pkt.body_health >= self.tracker.min_body_health
                if is_healthy and (not is_abandoned_car or actions_taken["hijacks"] >= 1):
                    self.actuator.release_all()
                    logger.info("Recovered inside healthy vehicle id=%d (eng_hp=%.1f body_hp=%.1f)", pkt.veh_id, pkt.engine_health, pkt.body_health)
                    return {"recovered": True, **actions_taken}
                if (now_m - last_bail_at) >= 3.2:
                    self.actuator.bail_out_vehicle()
                    last_bail_at = now_m
                    actions_taken["bailed"] = True
                    time.sleep(1.4)
                    continue
                time.sleep(0.2)
                continue

            # GTA V is currently running the enter-vehicle door/seat animation: do not tap F or sprint
            if pkt.entering_vehicle:
                self.actuator.release_all()
                time.sleep(0.15)
                continue

            # Walk toward the paved road when abandoning so we leave walled driveways/alleys
            if force_abandon and not walked_clear:
                turn_out = pkt.nearest_road_angle if pkt.nearest_road_dist > 3.0 else 0.0
                self.actuator.on_foot_step(turn_deg=turn_out, sprint=True, hold_sec=0.8)
                walked_clear = True
                continue

            # On foot: check melee threats first (angry ped pulling player out)
            if pkt.threat_combat and 0.0 <= pkt.nearest_ped_dist <= 3.0:
                self.actuator.on_foot_step(
                    turn_deg=pkt.nearest_ped_angle,
                    melee=True,
                    hold_sec=0.14,
                )
                actions_taken["melee"] += 1
                continue

            # Prefer nearest non-abandoned vehicle, falling back to alt_veh (and nearest after timeout)
            target_dist = -1.0
            target_angle = 0.0
            if pkt.nearest_veh_id >= 0 and pkt.nearest_veh_id not in active_abandoned and pkt.nearest_veh_dist >= 0.0:
                target_dist, target_angle = pkt.nearest_veh_dist, pkt.nearest_veh_angle
            elif pkt.alt_veh_id >= 0 and pkt.alt_veh_id not in active_abandoned and pkt.alt_veh_dist >= 0.0:
                target_dist, target_angle = pkt.alt_veh_dist, pkt.alt_veh_angle
            elif allow_abandoned_fallback and pkt.nearest_veh_dist >= 0.0:
                target_dist, target_angle = pkt.nearest_veh_dist, pkt.nearest_veh_angle
            elif pkt.nearest_veh_dist >= 0.0 and pkt.nearest_veh_id < 0:
                # Telemetry did not supply handle IDs (e.g., simplified mock)
                target_dist, target_angle = pkt.nearest_veh_dist, pkt.nearest_veh_angle

            # Detect on-foot blockage from actual (pos_x, pos_y) progress and detour around walls
            pos_jump = False
            if pkt.pos_x is not None and pkt.pos_y is not None:
                if last_foot_pos is not None:
                    moved_dist = math.hypot(pkt.pos_x - last_foot_pos[0], pkt.pos_y - last_foot_pos[1])
                    if moved_dist < 0.45:
                        foot_stuck_iters += 1
                        if foot_stuck_iters >= 3:
                            pos_jump = True
                            foot_stuck_iters = 0
                            wall_attempts += 1
                            sweep_angles = (80.0, -105.0, 135.0, -160.0)
                            wall_escape_turn = sweep_angles[(wall_attempts - 1) % len(sweep_angles)]
                            wall_detour_iters = 4
                    else:
                        foot_stuck_iters = 0
                        last_foot_pos = (pkt.pos_x, pkt.pos_y)
                        if moved_dist >= 1.5:
                            wall_attempts = 0
                else:
                    last_foot_pos = (pkt.pos_x, pkt.pos_y)

            if wall_detour_iters > 0 and not (0.0 <= target_dist <= 3.2):
                first_detour = wall_detour_iters == 4
                if first_detour:
                    actions_taken["jumps"] += 1
                self.actuator.on_foot_step(
                    turn_deg=wall_escape_turn if first_detour else 0.0,
                    sprint=True,
                    jump=first_detour,
                    hold_sec=0.25,
                )
                wall_detour_iters -= 1
                continue

            # Navigate toward chosen vehicle, or sprint along street until a vehicle spawns
            if target_dist >= 0.0:
                if prev_dist > 0.0 and abs(prev_dist - target_dist) < 0.25 and target_dist > 3.8:
                    stall_iters += 1
                else:
                    stall_iters = 0
                prev_dist = target_dist

                do_jump = pos_jump or (stall_iters >= 4)
                if do_jump:
                    stall_iters = 0
                    actions_taken["jumps"] += 1

                if target_dist <= 3.8:
                    hijack_tries_here = actions_taken["hijacks"]
                    if (now_m - last_hijack_at) >= 3.8:
                        self.actuator.on_foot_step(
                            turn_deg=target_angle,
                            walk=(hijack_tries_here >= 2),
                            jump=False,
                            tap_f=True,
                            hold_sec=0.05,
                        )
                        last_hijack_at = time.monotonic()
                        actions_taken["hijacks"] += 1
                        # Wait up to 3.6s (and longer if entering_vehicle stays True) without pressing F twice
                        entry_wait_until = min(deadline, last_hijack_at + 3.6)
                        while time.monotonic() < entry_wait_until and not self.stop_event.is_set():
                            cur_pkt = self.telemetry.get_latest()
                            if cur_pkt is not None and (cur_pkt.in_vehicle or cur_pkt.is_dead):
                                break
                            time.sleep(0.1)
                    else:
                        time.sleep(0.15)
                else:
                    self.actuator.on_foot_step(
                        turn_deg=(target_angle + 30.0) if do_jump else target_angle,
                        sprint=target_dist > 7.0,
                        walk=target_dist <= 7.0,
                        jump=do_jump,
                        hold_sec=0.28 if do_jump else 0.14,
                    )
            elif pkt.nearest_road_dist > 3.5:
                if pos_jump:
                    actions_taken["jumps"] += 1
                self.actuator.on_foot_step(
                    turn_deg=(pkt.nearest_road_angle + 35.0) if pos_jump else pkt.nearest_road_angle,
                    sprint=True,
                    jump=pos_jump,
                    hold_sec=0.30 if pos_jump else 0.25,
                )
            else:
                if pos_jump:
                    actions_taken["jumps"] += 1
                self.actuator.on_foot_step(
                    turn_deg=45.0 if pos_jump else 0.0,
                    sprint=True,
                    jump=pos_jump,
                    hold_sec=0.35 if pos_jump else 0.25,
                )

        self.actuator.release_all()
        return {"recovered": False, **actions_taken}

    def _process_request(self, raw_req: bytes) -> bytes:
        action = unpack_action(raw_req)
        fh, fw, fc = action.frame_req
        if fh > 0 and fw > 0:
            set_format = getattr(self.grabber, "set_format", None)
            if callable(set_format):
                try:
                    set_format(fh, fw, fc == 3)
                except Exception as exc:
                    logger.warning("Could not switch the picture to %dx%dx%d: %s", fh, fw, fc, exc)

        if action.release_all:
            self.actuator.release_all()
            frame = self.grabber.grab_gray()
            pkt = self.telemetry.get_latest()
            return self._pack(
                frame,
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"released": True, "telemetry_ok": pkt is not None},
            )

        if self.human is not None and getattr(self.human, "active", False):
            return self._demo_step(action)
        self._demo_released = False

        if action.reset:
            self._recent_step_times.clear()
            self._foot_last_pos = None
            self._foot_still_steps = 0
            self._foot_hist.clear()
            pre_pkt = self.telemetry.get_latest()
            rec_info: dict[str, Any] = {}
            abandon_stuck = self.auto_recover_vehicle and (
                action.abandon or self.tracker.should_abandon_stuck_car(pre_pkt)
            )
            if abandon_stuck or (self.auto_recover_vehicle and self.tracker.needs_vehicle_recovery(pre_pkt)):
                rec_info = self.recover_into_healthy_vehicle(force_abandon=abandon_stuck)
                pre_pkt = self.telemetry.get_latest()
            elif (not self.auto_recover_vehicle) and pre_pkt is not None and pre_pkt.in_vehicle and (
                action.abandon or self.tracker.needs_vehicle_recovery(pre_pkt)
            ):
                # In unified RL mode, bail out once cleanly and let RL agent control on-foot play
                self.actuator.bail_out_vehicle()
                rec_info = {"bailed": True}
                time.sleep(min(0.4, max(0.0, self.step_tick_sec * 4.0)))
                pre_pkt = self.telemetry.get_latest()

            if not rec_info.get("recovered") and not rec_info.get("bailed") and (pre_pkt is None or pre_pkt.in_vehicle):
                self.actuator.reset_vehicle(
                    self.reset_reverse_sec, self.reset_forward_sec, turn_dir=0.0
                )
            elif (
                not rec_info.get("recovered")
                and pre_pkt is not None
                and (not pre_pkt.in_vehicle)
                and (not pre_pkt.is_dead)
                and self.reset_reverse_sec > 0.0
            ):
                reset_foot_fn = getattr(self.actuator, "reset_on_foot", None)
                if callable(reset_foot_fn):
                    turn_out = pre_pkt.nearest_road_angle if abs(pre_pkt.nearest_road_angle) > 25.0 else 0.0
                    reset_foot_fn(turn_deg=turn_out, back_sec=0.35, fwd_sec=0.45)

            pkt = self.telemetry.get_latest()
            self.tracker.on_reset(pkt)
            frame = self.grabber.grab_gray()
            info: dict[str, Any] = {"reset": True, "telemetry_ok": pkt is not None, "server_version": SERVER_VERSION, **rec_info}
            if pkt is not None:
                info["raw"] = pkt.to_raw()
                info["speed"] = round(pkt.speed, 3)
                info["road_dist"] = round(pkt.road_dist, 3)
                info["on_road"] = pkt.on_road
                info["engine_health"] = round(pkt.engine_health, 1)
                info["pos_x"] = round(pkt.pos_x, 2) if pkt.pos_x is not None else None
                info["pos_y"] = round(pkt.pos_y, 2) if pkt.pos_y is not None else None
            return self._pack(frame, reward=0.0, terminated=False, truncated=False, info=info)

        throttle_cmd = action.throttle_brake
        pre_pkt = self.telemetry.get_latest()
        if pre_pkt is not None and pre_pkt.in_vehicle:
            self._veh_seen_at = time.monotonic()
        if pre_pkt is not None:
            hp_now = float(pre_pkt.player_health)
            hp_was = getattr(self, "_hp_prev", None)
            if hp_was is not None and hp_now < hp_was - 2.0:
                self._hurt_at = time.monotonic()  # somebody just hurt the player
            self._hp_prev = hp_now
        self.task_id = action.task
        if action.set_wanted >= 0:
            self.commands.send(wanted=action.set_wanted)
        if action.exit_vehicle and pre_pkt is not None and pre_pkt.in_vehicle and (time.monotonic() - self._last_exit_at) > 2.0:
            self._last_exit_at = time.monotonic()
            self.actuator.release_all()
            self.actuator.bail_out_vehicle()
            time.sleep(min(0.6, max(0.1, self.step_tick_sec * 6.0)))
            pre_pkt = self.telemetry.get_latest()
        def _apply_tick(first: bool, pre_pkt: Any) -> None:
            """Press the agent's action for ONE tick (called repeatedly while the action is held)."""
            throttle_cmd = action.throttle_brake
            on_foot_fn = getattr(self.actuator, "apply_on_foot_step", None)
            if pre_pkt is not None and not pre_pkt.in_vehicle and not pre_pkt.is_dead and callable(on_foot_fn):
                if pre_pkt.pos_x is not None and pre_pkt.pos_y is not None:
                    if self._foot_last_pos is not None:
                        foot_disp = math.hypot(pre_pkt.pos_x - self._foot_last_pos[0], pre_pkt.pos_y - self._foot_last_pos[1])
                        if foot_disp < 0.15 and throttle_cmd > 0.12 and not pre_pkt.entering_vehicle:
                            self._foot_still_steps += 1
                        elif foot_disp >= 0.25:
                            self._foot_still_steps = 0
                            self._foot_last_pos = (pre_pkt.pos_x, pre_pkt.pos_y)
                    else:
                        self._foot_last_pos = (pre_pkt.pos_x, pre_pkt.pos_y)
                        self._foot_still_steps = 0
                    # Sliding / wiggling along a wall moves a little every step: also look at a 12-step window
                    self._foot_hist.append((pre_pkt.pos_x, pre_pkt.pos_y))
                    if len(self._foot_hist) == self._foot_hist.maxlen and throttle_cmd > 0.12 and not pre_pkt.entering_vehicle:
                        hx = [p[0] for p in self._foot_hist]
                        hy = [p[1] for p in self._foot_hist]
                        if math.hypot(max(hx) - min(hx), max(hy) - min(hy)) < 1.2:
                            self._foot_still_steps = max(self._foot_still_steps, 8)
                want_fire = action.fire > 0.5
                retaliate = self._retaliation(pre_pkt)
                cop_turn = None if retaliate is not None else self._cop_engage(pre_pkt)
                if cop_turn is not None:
                    want_fire = True  # police are shooting at the player (or this is rogue mode): face the officer and shoot back
                    turn_to = getattr(self.actuator, "face", None)
                    if callable(turn_to) and abs(cop_turn) > 15.0:
                        turn_to(cop_turn)
                if retaliate is not None:
                    # somebody is hitting the player (often from behind, while the agent runs): stop, turn round to the attacker and hit back
                    throttle_cmd = 0.0
                    want_fire = True
                    turn_to = getattr(self.actuator, "face", None)
                    if callable(turn_to) and abs(retaliate) > 15.0:
                        turn_to(retaliate)
                assist = None if (retaliate is not None or cop_turn is not None) else self._vehicle_approach(pre_pkt)
                steer_cmd = 0.0 if retaliate is not None else float(action.steering)
                jump_cmd = bool(action.jump and first)
                if assist is not None:
                    ang, dist_v = assist
                    turn_to = getattr(self.actuator, "face", None)
                    if abs(ang) > 8.0 and callable(turn_to):
                        turn_to(max(-45.0, min(45.0, ang)))  # camera (and so the player) towards the car
                    steer_cmd = 0.0
                    moving = float(pre_pkt.to_raw().get("nearest_veh_speed") or 0.0) > 1.5
                    throttle_cmd = 0.9 if (dist_v > 8.0 or moving) else 0.4  # run to it (keep running while it moves), walk the last metres to a parked one
                    jump_cmd = bool(first and self._foot_still_steps >= 6)  # blocked by a fence / kerb on the way to the car: hop over it
                    want_fire = False
                    self._assist_exec = [max(-1.0, min(1.0, ang / 28.0)) if abs(ang) > 8.0 else 0.0, throttle_cmd, float(action.handbrake), -1.0, -1.0, float(output_from_hold(float(getattr(action, "hold_sec", 0.4))))]
                if first:
                    self._weapon_manager(pre_pkt, want_fire)  # take the right weapon out (after a death everything is holstered)
                if want_fire:
                    shield = self.constraints.blocks_fire(dict(pre_pkt.to_raw(), x_under_attack=self._under_attack(pre_pkt)), self._act_name())
                    if shield:
                        want_fire = False  # a constraint forbids this shot: it never reaches the game
                        self._last_shield = shield
                set_aim = getattr(self.actuator, "set_aim", None)
                if callable(set_aim):
                    set_aim(want_fire)  # raise the gun while the agent wants to shoot, lower it otherwise
                on_foot_fn(
                    steering=steer_cmd,
                    throttle_brake=throttle_cmd,
                    duration_sec=self.step_tick_sec,
                    # On foot the 'handbrake' output is the look up/down command (it used to be an action button that
                    # made the player jump); boarding still happens by walking into a car.
                    action_btn=False,
                    aim_pitch=float(action.handbrake),
                    jump=jump_cmd,
                    near_ped=(0.0 <= pre_pkt.nearest_ped_dist <= 2.5),
                    near_veh=(0.0 <= pre_pkt.nearest_veh_dist <= 4.2),
                    entering_vehicle=pre_pkt.entering_vehicle,
                    cam_player_angle=pre_pkt.cam_player_angle,
                    cam_pitch=pre_pkt.cam_pitch,
                    unstick_mode=(self._foot_still_steps >= 8),
                    allow_board=not action.no_auto_enter,
                )
                if want_fire:
                    click = getattr(self.actuator, "click_fire", None)
                    if self.crosshair_fire and callable(click):
                        if self._weapon_is_melee(pre_pkt):
                            act_l = self._act_name().lower()
                            if self._close_melee(pre_pkt) or not act_l or act_l.startswith("mix"):
                                if callable(getattr(self.actuator, "melee_press", None)):
                                    self.actuator.melee_press()  # bare hands / pulled-out close combat: melee key (R)
                                else:
                                    click()
                                self._register_swing(pre_pkt)
                        else:
                            click()  # a real shot along the crosshair: the policy must also AIM (camera yaw/pitch) to hit
                    else:
                        # Auto-aimed shot at the best target (cops first when wanted); the policy decides WHEN to shoot
                        self.commands.send(fire=1)
            else:
                set_aim = getattr(self.actuator, "set_aim", None)
                if callable(set_aim):
                    set_aim(False)
                self._foot_last_pos = None
                self._foot_still_steps = 0
                self._foot_hist.clear()
                if pre_pkt is not None and pre_pkt.in_vehicle:
                    cam_yaw = float(getattr(pre_pkt, "cam_player_angle", 0.0) or 0.0)
                    cam_p = float(getattr(pre_pkt, "cam_pitch", -8.0) or -8.0)
                    need_yaw = abs(cam_yaw) > 18.0 and (throttle_cmd >= -0.25 or abs(cam_yaw) > 60.0)
                    need_pitch = cam_p < -22.0 or cam_p > 12.0
                    if (need_yaw or need_pitch) and (time.monotonic() - getattr(self, "_last_veh_cam_at", 0.0)) >= 0.14:
                        raw_sens = getattr(self.actuator, "camera_sensitivity", 3.5)
                        sens = float(raw_sens) if isinstance(raw_sens, (int, float)) else 3.5
                        dx_veh = int(max(-75, min(75, round(cam_yaw * 0.65 * sens)))) if need_yaw else 0
                        dy_veh = 0
                        if need_pitch:
                            # Keep driving camera from getting stuck overhead looking down at the roof
                            pitch_err = -8.0 - cam_p
                            dy_veh = int(max(-45, min(45, round(-pitch_err * 0.6 * sens))))
                        if dx_veh != 0 or dy_veh != 0:
                            self._last_veh_cam_at = time.monotonic()
                            _send_relative_mouse(dx_veh, dy_veh)
                speed_now = pre_pkt.speed if (pre_pkt is not None and pre_pkt.in_vehicle) else 0.0
                _agent_steer = float(action.steering)
                _agent_throttle = float(throttle_cmd)
                throttle_cmd = self._gate_reverse(throttle_cmd, pre_pkt)  # reverse ONLY when slow/stuck & blocked ahead
                steer_drv = _agent_steer
                if time.monotonic() < getattr(self, "_auto_reverse_until", 0.0) and getattr(self, "_auto_unstick_steer", None) is not None:
                    steer_drv = float(self._auto_unstick_steer)
                if (abs(throttle_cmd - _agent_throttle) > 0.05 or abs(steer_drv - _agent_steer) > 0.05) and not getattr(self, "_assist_exec", None):
                    self._assist_exec = [float(steer_drv), float(throttle_cmd), float(action.handbrake), float(action.fire), -1.0,
                                         float(output_from_hold(float(getattr(action, "hold_sec", 0.4))))]  # the replay stores the key that was REALLY pressed

                # the handbrake (space) is for a TIGHT TURN AT SPEED only (a drift / hairpin): fast enough and steering hard. Anywhere else it
                # just kills the speed, so the press never reaches the game.
                use_handbrake = (action.handbrake > 0.5) and (speed_now * 3.6 >= HANDBRAKE_MIN_KMH) and (abs(float(steer_drv)) >= HANDBRAKE_MIN_STEER)
                if action.jump and first:
                    trigger = getattr(self.actuator, "trigger_jump", None)
                    if callable(trigger):
                        trigger()
                self.actuator.apply_step(
                    steer_drv, throttle_cmd, self.step_tick_sec, handbrake=use_handbrake
                )

        ticks = 1
        if action.hold_sec > 0.0 and action.fire > 0.5 and pre_pkt is not None and not pre_pkt.in_vehicle:
            action.hold_sec = min(float(action.hold_sec), FIRE_HOLD_MAX_SEC)  # one shot per decision: the reward and the picture then belong together
        if action.hold_sec > 0.0:
            ticks = max(1, min(900, int(round(action.hold_sec / max(self.step_tick_sec, 0.01)))))
        t_hold0 = time.monotonic()
        start_pkt = pre_pkt
        trail: list[tuple[float, float, float]] = []
        interrupt: Optional[str] = None
        _apply_tick(True, pre_pkt)
        done_ticks = 1
        for _k in range(1, ticks):
            cur = self.telemetry.get_latest()
            interrupt = self._hold_interrupt(start_pkt, cur, time.monotonic() - t_hold0, trail, action.throttle_brake)
            if interrupt:
                break
            _apply_tick(False, cur)
            done_ticks += 1
        frame = self.grabber.grab_gray()
        pkt = self.telemetry.get_latest()

        if pkt is None:
            self._missing_telem_steps += 1
            if self._missing_telem_steps in (1, 30) or self._missing_telem_steps % 100 == 0:
                logger.warning(
                    "No UDP telemetry arriving on 127.0.0.1:%d (missing for %d steps).",
                    self.telemetry.bound_port,
                    self._missing_telem_steps,
                )
        else:
            self._missing_telem_steps = 0

        reward, terminated, truncated, info = self.tracker.evaluate(pkt, steering=action.steering)
        info["server_version"] = SERVER_VERSION
        if getattr(self, "_assist_exec", None) is not None:
            info["executed_override"] = list(self._assist_exec)  # the trainer stores what was really pressed
            info["assist"] = "vehicle"
            self._assist_exec = None
        info["hold_ticks"] = done_ticks
        info["hold_sec_done"] = round(time.monotonic() - t_hold0, 3)
        if interrupt:
            info["interrupt"] = interrupt
        if pkt is not None:
            info["raw"] = pkt.to_raw()
        if terminated or truncated:
            # Release held keys right away so car stops spinning/pushing while GPU computes or resets
            self.actuator.release_all()
        now = time.monotonic()
        self._recent_step_times.append(now)
        if len(self._recent_step_times) >= 2:
            dt = self._recent_step_times[-1] - self._recent_step_times[0]
            if dt > 0:
                info["server_fps"] = round((len(self._recent_step_times) - 1) / dt, 2)
        if pkt is not None and (self.tracker.episode_steps % 10 == 0 or terminated):
            logger.info(
                "Step %d | Spd=%.1f Disp=%s MaxDisp=%.1fm Pos=(%s,%s) | Road=%.2fm(On=%s,Hdg=%.0f) | Eng=%.0f Body=%.0f | Stars=%d(Flash=%s) | Crash=%s Stuck=%d | R=%+.2f",
                self.tracker.episode_steps,
                pkt.speed * 3.6,
                f"{info.get('net_disp'):.1f}m" if info.get("net_disp") is not None else "-",
                info.get("max_disp", 0.0),
                f"{pkt.pos_x:.1f}" if pkt.pos_x is not None else "-",
                f"{pkt.pos_y:.1f}" if pkt.pos_y is not None else "-",
                pkt.road_dist,
                pkt.on_road,
                pkt.heading_diff,
                pkt.engine_health,
                pkt.body_health,
                pkt.wanted_level,
                pkt.stars_flashing,
                info.get("crashed", False),
                info.get("stuck_steps", 0),
                reward,
            )
        return self._pack(frame, reward=reward, terminated=terminated, truncated=truncated, info=info)

    def _pack(self, frame: np.ndarray, reward: float = 0.0, terminated: bool = False, truncated: bool = False,
              info: Optional[dict[str, Any]] = None) -> bytes:
        """pack_observation + the activity / constraint information every reply carries."""
        info = info if info is not None else {}
        try:
            self._pack_count += 1
            if self._pack_count % 40 == 0:
                self.activities.reload_if_changed()
                self.constraints.reload()
            info["human_mode"] = bool(getattr(self.human, "active", False))
            if isinstance(info.get("raw"), dict):
                info["raw"]["swings"] = self._swings
            cur = self.menu.current if self.menu is not None else None
            info["activity_id"] = int(self.menu.current_id) if self.menu is not None else 0
            if self.menu is not None and getattr(self.menu, "focus", None) is not None:
                info["focus"] = self.menu.focus  # F10 choice: the trainer locks the activity and trains only the matching agent
            info["activity_name"] = cur.name if cur is not None else "mix"
            versions = (self.activities.version, self.constraints.version)
            if self._pack_count % 60 == 1 or versions != self._sent_versions:
                info["activities"] = self.activities.to_payload()
                info["constraints"] = self.constraints.to_payload()
                self._sent_versions = versions
        except Exception:
            pass
        return pack_observation(frame, reward=reward, terminated=terminated, truncated=truncated, info=info)

    @staticmethod
    def _weapon_of(pkt: Any) -> int:
        try:
            return int((pkt.to_raw() if pkt is not None else {}).get("weapon_hash") or 0)
        except (TypeError, ValueError):
            return 0

    def _under_attack(self, pkt: Any) -> bool:
        """Hurt in the last 4 s, or somebody is flagged as attacking the player."""
        if pkt is None:
            return False
        try:
            return (time.monotonic() - getattr(self, "_hurt_at", -99.0)) < 4.0 or float(pkt.to_raw().get("attackers") or 0) > 0
        except (TypeError, ValueError):
            return False

    def _act_name(self) -> str:
        return (self.menu.current.name if self.menu is not None and getattr(self.menu, "current", None) is not None else "")

    def _vehicle_approach(self, pkt: Any) -> Optional[tuple[float, float]]:
        """(turn degrees, distance) while the 'find a vehicle' activity is on and a parked / slow vehicle is in reach, else None.
        The agent used to run past cars without ever boarding one (0 boardings in 10 000 decisions): this walks the player to the car
        (camera turned to it, no jumping) and the boarding happens by walking into it. The executed keys are reported to the trainer
        as the action, so they are learned like a demonstration."""
        if pkt is None or pkt.in_vehicle or pkt.is_dead or pkt.entering_vehicle:
            return None
        if not self._act_name().lower().startswith("find"):
            return None
        raw = pkt.to_raw()
        d = float(raw.get("nearest_veh_dist") if raw.get("nearest_veh_dist") is not None else -1.0)
        if not (0.0 <= d <= 60.0):
            return None
        return float(raw.get("nearest_veh_angle") or 0.0), d  # a moving vehicle is chased too; the chase ends only when it is out of reach (> 60 m)

    def _cop_engage(self, pkt: Any) -> Optional[float]:
        """None, or the turn (degrees) to face the nearest police officer and shoot him: only in ROGUE mode, or in self-defence (the
        police are hurting the player). The agent keeps moving (it is a ranged fight, not a melee)."""
        if pkt is None or pkt.in_vehicle or pkt.is_dead:
            return None
        raw = pkt.to_raw()
        cop_d = float(raw.get("nearest_cop_dist") if raw.get("nearest_cop_dist") is not None else -1.0)
        act = self._act_name().lower()
        if not (0.0 <= cop_d <= 40.0):
            return None
        if int(raw.get("wanted_level") or 0) <= 0 and act != "rogue agent":
            return None
        if not ("rogue" in act or self._under_attack(pkt)):
            return None
        return float(raw.get("nearest_cop_angle") or 0.0)

    def _retaliation(self, pkt: Any) -> Optional[float]:
        """None, or the turn (degrees, signed) to face the person who is attacking the player: he is within 4 m, and the player was hurt in the
        last 4 s or he is flagged as an attacker. Police are never fought back (constraint)."""
        if pkt is None or pkt.in_vehicle or pkt.is_dead:
            return None
        raw = pkt.to_raw()
        ped_d = float(raw.get("nearest_ped_dist") if raw.get("nearest_ped_dist") is not None else -1.0)
        cop_d = float(raw.get("nearest_cop_dist") if raw.get("nearest_cop_dist") is not None else -1.0)
        if not (0.0 <= ped_d <= 4.0) or (0.0 <= cop_d <= 6.0 and int(raw.get("wanted_level") or 0) > 0):
            return None
        hurt = (time.monotonic() - getattr(self, "_hurt_at", -99.0)) < 4.0
        if not (hurt or float(raw.get("attackers") or 0) > 0):
            return None
        return float(raw.get("nearest_ped_angle") or 0.0)

    def _weapon_is_melee(self, pkt: Any) -> bool:
        return self._weapon_of(pkt) in MELEE_WEAPON_HASHES

    def _close_melee(self, pkt: Any) -> bool:
        """True only in 'fight bare hands' or right after being pulled out of a vehicle with someone in arm's reach (<= 2.5 m)."""
        if pkt is None or pkt.in_vehicle or pkt.is_dead:
            return False
        name = self._act_name().lower()
        if "bare" in name or "fight" in name:
            return True
        raw = pkt.to_raw()
        ped_d = float(raw.get("nearest_ped_dist") if raw.get("nearest_ped_dist") is not None else -1.0)
        now = time.monotonic()
        pulled_out = (now - getattr(self, "_veh_seen_at", -99.0)) < 20.0 and (now - self._last_exit_at) > 20.0
        return 0.0 <= ped_d <= 2.5 and pulled_out

    def _weapon_manager(self, pkt: Any, wants_fire: bool) -> None:
        """Take the right weapon out. After a death / respawn the hands are empty (the telemetry mod hands the guns back, but they stay
        holstered): an agent that wants to shoot gets a gun; in 'fight bare hands' or pulled-out close combat it gets fists. Weapon keys
        come from keybindings.json -> weapon_slots. At most one switch per 2.5 s."""
        now = time.monotonic()
        if now - getattr(self, "_last_equip_at", 0.0) < 2.5:
            return
        weapon = self._weapon_of(pkt)
        if weapon == 0:
            return  # selected weapon unknown (old telemetry mod): do nothing
        equip = getattr(self.actuator, "equip", None)
        if not callable(equip):
            return
        raw = pkt.to_raw() if pkt is not None else {}
        melee_now = weapon in MELEE_WEAPON_HASHES
        if self._close_melee(pkt):
            if not melee_now:
                self._last_equip_at = now
                equip("unarmed")
        else:
            # gun choice: a gun slot that did not change the weapon last time is not owned -> skipped; the gun is swapped every ~90 s
            pend = getattr(self, "_equip_pending", None)
            dead = getattr(self, "_slot_missing", set())
            if pend and weapon == pend[1]:
                dead.add(pend[0])  # the key did nothing: that weapon is not in the inventory
                self._slot_missing = dead
            self._equip_pending = None
            swap = (now - getattr(self, "_gun_since", 0.0)) > 90.0
            if melee_now or swap:
                options = [k for k in ("pistol", "smg", "assault_rifle", "shotgun", "sniper_rifle") if k not in dead and k in getattr(self.actuator, "weapon_keys", {"pistol": 1})]
                if not options:
                    dead.clear()
                    options = ["pistol"]
                if not melee_now and len(options) > 1:
                    options = [k for k in options if k != getattr(self, "_gun_slot", "")] or options
                slot = random.choice(options)
                self._last_equip_at = now
                self._gun_since = now
                self._gun_slot = slot
                self._equip_pending = (slot, weapon)
                equip(slot)

    def _register_swing(self, pkt: Any, presses: int = 1) -> None:
        """An attack press while holding bare hands or a melee weapon is a swing (at most one per animation)."""
        try:
            weapon = int((pkt.to_raw() if pkt is not None else {}).get("weapon_hash") or 0)
        except (TypeError, ValueError):
            return
        now = time.monotonic()
        if weapon in MELEE_WEAPON_HASHES and presses > 0 and (now - self._last_swing_at) >= SWING_MIN_GAP_SEC:
            self._swings += 1
            self._last_swing_at = now

    def _gate_reverse(self, throttle: float, pkt: Any, update: bool = True) -> float:
        """Driving rule: above ~5.4 km/h (1.5 m/s) drive forward unless braking for traffic/obstacles ahead. Reversing is ONLY for
        low speeds (<= 1.5 m/s, ~3-6 km/h) when genuinely stuck & blocked in front. When stuck from the back (open front >= 6 m),
        recovers FORWARD with left/right wheel cut instead of reversing into the rear obstacle. `--allow-reverse` switches this off."""
        if self.allow_reverse or pkt is None or not getattr(pkt, "in_vehicle", False):
            return throttle
        now = time.monotonic()
        raw_t = pkt.to_raw() if hasattr(pkt, "to_raw") else {}
        cf_v = raw_t.get("clear_front")
        cf = float(cf_v) if cf_v is not None else None
        if now < getattr(self, "_auto_reverse_until", 0.0):
            un_thr = float(getattr(self, "_auto_unstick_throttle", -0.8))
            if update and un_thr < 0.0 and cf is not None and cf >= 6.0:
                un_thr = 0.8
                self._auto_unstick_throttle = 0.8
            return un_thr  # active recovery manoeuvre finishes cleanly even while speed crosses 1.5 m/s
        slow = float(pkt.speed) < 1.5  # <= 5.4 km/h (~3-6 km/h low-speed window where reversing / unstick applies)
        if update:
            if slow:
                if getattr(self, "_veh_slow_since", None) is None:
                    self._veh_slow_since = now
            else:
                self._veh_slow_since = None
                self._auto_unstick_steer = None
        since = getattr(self, "_veh_slow_since", None)
        stuck = slow and since is not None and (now - since) >= 1.0
        # an agent stuck against a wall would sit forever: after AUTO_UNSTICK_SEC recover with forward/reverse + left/right wheel cut
        traffic = float(raw_t.get("traffic_ahead_dist") if raw_t.get("traffic_ahead_dist") is not None else -1.0)
        if (slow and since is not None and (now - since) >= AUTO_UNSTICK_SEC and throttle > -0.1 and not (0.0 <= traffic < 8.0)
                and not getattr(pkt, "stars_flashing", False)):
            cyc = int(getattr(self, "_unstick_cycle", 0))
            _fw = raw_t.get("veh_fwd_speed")
            fwd_now = float(pkt.speed if _fw is None else _fw)
            go_fwd = (cf is not None and cf >= 6.0) or (fwd_now < -0.2) or (cyc % 2 == 1)
            cl_v, cr_v = raw_t.get("clear_left"), raw_t.get("clear_right")
            if cl_v is not None and cr_v is not None and abs(float(cr_v) - float(cl_v)) > 1.5:
                steer_unstick = 0.85 if float(cr_v) >= float(cl_v) else -0.85
            else:
                steer_unstick = -0.85 if (cyc % 2) else 0.85
            thr_unstick = 0.8 if go_fwd else -0.8
            if update:
                self._reverse_until = 0.0 if go_fwd else (now + 1.5)
                self._auto_reverse_until = now + 2.0
                self._auto_unstick_throttle = thr_unstick
                self._auto_unstick_steer = steer_unstick
                self._unstick_cycle = cyc + 1
            return thr_unstick
        if throttle >= 0.0:
            if update:
                self._reverse_until = 0.0
                self._auto_unstick_steer = None
            return throttle
        _fw = raw_t.get("veh_fwd_speed")
        fwd = float(pkt.speed if _fw is None else _fw)  # an exact 0.0 is a real value (sliding), not "missing"
        if fwd > 1.5:  # > 5.4 km/h: play forward on open road; allow S only for braking when traffic/obstacle is ahead
            if update:
                self._reverse_until = 0.0
            obstacle_ahead = (0.0 <= traffic < 12.0) or (cf is not None and cf < 12.0)
            if cf is not None and not obstacle_ahead:
                return 0.25
            return throttle
        if fwd < -0.2 and slow and cf is not None and cf >= 6.0:
            if update:
                self._reverse_until = 0.0
            return 0.5  # pinned/stuck from behind while front is open -> move forward, don't keep reversing
        if stuck:
            if cf is not None and cf >= 6.0:
                if update:
                    self._reverse_until = 0.0
                return 0.5  # clear ahead -> move forward instead of backing up
            if update:
                self._reverse_until = now + 1.5  # short manoeuvre to back away from front obstacle
            return throttle
        if now < getattr(self, "_reverse_until", 0.0):
            return throttle
        return 0.0

    def _hold_interrupt(self, start: Any, cur: Any, elapsed: float, trail: list, throttle_cmd: float) -> Optional[str]:
        """Why a held action should stop early (None = keep holding). This is 'run until something shows up'."""
        if cur is None or start is None:
            return None
        if getattr(self.human, "active", False):
            return "human"
        if cur.is_dead:
            return "dead"
        if bool(cur.in_vehicle) != bool(start.in_vehicle) or bool(cur.entering_vehicle) != bool(start.entering_vehicle):
            return "vehicle_change"
        if int(cur.wanted_level) != int(start.wanted_level):
            return "wanted_change"
        if bool(getattr(cur, "in_water", False)) != bool(getattr(start, "in_water", False)):
            return "water"
        if float(cur.player_health) < float(start.player_health) - 8.0 or float(cur.body_health) < float(start.body_health) - 60.0:
            return "damage"
        if cur.pos_x is not None and cur.pos_y is not None:
            now = time.monotonic()
            trail.append((now, float(cur.pos_x), float(cur.pos_y)))
            while trail and now - trail[0][0] > 1.2:
                trail.pop(0)
            if elapsed >= 1.2 and throttle_cmd > 0.12 and len(trail) >= 2 and not cur.entering_vehicle:
                if math.hypot(trail[-1][1] - trail[0][1], trail[-1][2] - trail[0][2]) < 0.5:
                    return "blocked"
        if not cur.in_vehicle:
            def appeared(dist_now: float, dist_then: float, near: float) -> bool:
                return 0.0 <= dist_now < near and (dist_then < 0.0 or dist_then > near * 1.6)
            if appeared(cur.nearest_ped_dist, start.nearest_ped_dist, 7.0):
                return "person_near"
            if appeared(cur.nearest_veh_dist, start.nearest_veh_dist, 6.0):
                return "vehicle_near"
        if appeared_cop(cur, start):
            return "cop_near"
        return None

    def _demo_step(self, action: RLAction) -> bytes:
        """The human is playing: send no inputs and report what the human did as ONE agent-style decision.

        A decision lasts until the human changes what they are doing (other keys, other mouse direction), an interrupt
        fires (damage, something appears, blocked...) or the activity's maximum hold is reached, so 'I run until I see
        the car' becomes one long macro with the matching hold value, exactly like the agent's own actions."""
        if not self._demo_released:
            self._demo_released = True
            self.actuator.release_all()
        tick = max(0.01, self.step_tick_sec)
        act = self.menu.current if self.menu is not None else None
        max_hold = min(self.demo_max_hold_sec, float(act.max_hold_sec) if act is not None else self.demo_max_hold_sec)
        start_pkt = self.telemetry.get_latest()
        t0 = time.monotonic()
        trail: list[tuple[float, float, float]] = []
        interrupt: Optional[str] = None
        if action.reset:
            time.sleep(tick)  # a reset request in human mode only refreshes the observation: nothing is moved
        else:
            self.human.start_window()
            sig0 = None
            while True:
                time.sleep(0.03)
                el = time.monotonic() - t0
                sig = self.human.window_signature()
                if sig0 is None:
                    sig0 = sig
                if not getattr(self.human, "active", False):
                    break
                if el >= 0.12 and sig != sig0:
                    break
                if el >= max_hold:
                    break
                cur = self.telemetry.get_latest()
                w_held = any(k == "w" for k in sig if isinstance(k, str))
                interrupt = self._hold_interrupt(start_pkt, cur, el, trail, 1.0 if w_held else 0.0)
                if interrupt and interrupt != "human":
                    break
                interrupt = None
        elapsed = max(tick, time.monotonic() - t0)
        pre = self.telemetry.get_latest()
        in_vehicle = bool(pre is not None and pre.in_vehicle)
        human_action = self.human.read_action(
            in_vehicle=in_vehicle,
            cam_pitch=float(pre.cam_pitch) if pre is not None else -8.0,
            elapsed=elapsed, tick_sec=tick,
        )
        if in_vehicle and human_action[1] < 0.0:
            human_action[1] = self._gate_reverse(float(human_action[1]), pre, update=False)
        presses = self.human.take_attacks() if hasattr(self.human, "take_attacks") else 0
        if presses:
            self._register_swing(pre, presses)
        frame = self.grabber.grab_gray()
        pkt = self.telemetry.get_latest()
        # ---- is this decision usable as training data?  (noise: death, arrest, cut-scene, respawn jump, wrong activity)
        valid, reason = True, ""
        raw = pkt.to_raw() if pkt is not None else {}
        now = time.monotonic()
        if pkt is None:
            valid, reason = False, "no telemetry"
        else:
            filt = self.constraints.is_filtered(raw, act.name if act is not None else "")
            if filt:
                valid, reason = False, filt
                self._invalid_until = now + 3.0  # also skip the few seconds after it (respawn / fade-in)
            if pkt.pos_x is not None and pkt.pos_y is not None:
                if self._last_demo_pos is not None and math.hypot(pkt.pos_x - self._last_demo_pos[0], pkt.pos_y - self._last_demo_pos[1]) > 60.0:
                    self._invalid_until = now + 3.0  # teleported: hospital respawn or a mission warp
                self._last_demo_pos = (pkt.pos_x, pkt.pos_y)
            if valid and now < self._invalid_until:
                valid, reason = False, "just after a respawn / cut-scene"
            if valid and not step_fits(act, in_vehicle):
                valid, reason = False, "off-activity (" + (act.requires if act is not None else "") + " expected)"
            if valid and human_action[3] > 0.5 and self.constraints.blocks_fire(dict(raw, x_under_attack=self._under_attack(pkt)), act.name if act is not None else ""):
                valid, reason = False, "shot at a protected target"
        info: dict[str, Any] = {
            "human_control": True,
            "human_action": [round(float(x), 4) for x in human_action],
            "human_valid": bool(valid),
            "human_reason": reason,
            "hold_sec_done": round(elapsed, 3),
            "telemetry_ok": pkt is not None,
            "server_version": SERVER_VERSION,
        }
        if interrupt:
            info["interrupt"] = interrupt
        if action.reset:
            info["reset"] = True
            self.tracker.on_reset(pkt)
        if pkt is not None:
            info["raw"] = raw
        return self._pack(frame, reward=0.0, terminated=False, truncated=False, info=info)

    def serve_forever(self, ready_event: Optional[threading.Event] = None) -> None:
        if self.transport == "zmq":
            self._serve_zmq(ready_event)
        else:
            self._serve_tcp(ready_event)

    @staticmethod
    def _enable_keepalive(conn: socket.socket) -> None:
        """Detect a trainer that vanished without closing (Wi-Fi off) within ~20 s."""
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if hasattr(conn, "ioctl") and hasattr(socket, "SIO_KEEPALIVE_VALS"):
                conn.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 3000))  # Windows: idle 10 s, interval 3 s
        except (OSError, ValueError, AttributeError):
            pass

    def _safe_process(self, req: bytes) -> bytes:
        """_process_request that can never raise: an internal error becomes an error reply (the trainer keeps
        going, the server stays up) and the held keys are released so the character does not run away."""
        try:
            return self._process_request(req)
        except Exception as exc:
            self.request_errors += 1
            logger.exception("Error while processing a request (#%d): %s", self.request_errors, exc)
            try:
                self.actuator.release_all()
            except Exception:
                pass
            return self._pack(
                np.zeros(getattr(self.grabber, "frame_shape", (84, 160)), np.uint8),
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"server_error": f"{type(exc).__name__}: {exc}", "telemetry_ok": False,
                      "request_errors": self.request_errors},
            )

    def _serve_tcp(self, ready_event: Optional[threading.Event] = None) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(1)
        srv.settimeout(0.5)
        self._bound_port = int(srv.getsockname()[1])
        logger.info("Waiting for RL trainer connection on tcp://%s:%d...", self.host, self._bound_port)
        if ready_event is not None:
            ready_event.set()

        try:
            while not self.stop_event.is_set():
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                logger.info("Trainer connected from %s:%d", addr[0], addr[1])
                configure_tcp_socket(conn, timeout_sec=10.0)
                self._enable_keepalive(conn)
                with conn:
                    while not self.stop_event.is_set():
                        try:
                            req = tcp_recv_packet(conn)
                        except socket.timeout:
                            # A reconnecting trainer may be queued behind a dead (half-open) connection
                            if select.select([srv], [], [], 0)[0]:
                                logger.info("New trainer connection pending; dropping idle one.")
                                break
                            continue
                        except (ConnectionError, OSError):
                            break
                        rep = self._safe_process(req)
                        try:
                            tcp_send_packet(conn, rep)
                        except OSError:
                            logger.warning("Trainer connection dropped while sending a reply; waiting for a new one.")
                            break

                logger.info("Trainer disconnected (%s:%d) — releasing controls.", addr[0], addr[1])
                self.actuator.release_all()
        finally:
            try:
                srv.close()
            except OSError:
                pass
            self.close()

    def _serve_zmq(self, ready_event: Optional[threading.Event] = None) -> None:
        if not zmq_available():
            raise RuntimeError("pyzmq is not installed; use --transport tcp or install pyzmq.")
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.bind(f"tcp://{self.host}:{self.port}")
        sock.setsockopt(zmq.RCVTIMEO, 500)
        endpoint = sock.getsockopt_string(zmq.LAST_ENDPOINT)
        self._bound_port = int(endpoint.rsplit(":", 1)[-1])
        logger.info("Waiting for RL trainer connection on %s (ZeroMQ REP)...", endpoint)
        if ready_event is not None:
            ready_event.set()

        try:
            while not self.stop_event.is_set():
                try:
                    req = sock.recv()
                except zmq.Again:
                    continue
                rep = self._safe_process(req)
                sock.send(rep)
        finally:
            self.actuator.release_all()
            sock.close(linger=0)
            ctx.term()
            self.close()

    def stop(self) -> None:
        self.stop_event.set()

    def close(self) -> None:
        self.actuator.close()
        self.grabber.close()
        self.telemetry.close()
        try:
            self.commands.close()
        except Exception:
            pass


def _local_ipv4_hints() -> list[str]:
    ips: list[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


BEACON_PORT = 5558
BEACON_MAGIC = "GTAVRL1"


def _broadcast_targets() -> list[str]:
    """Directed /24 broadcasts for every local IPv4 plus the limited broadcast address."""
    targets = ["255.255.255.255"]
    for ip in _local_ipv4_hints():
        parts = ip.split(".")
        if len(parts) == 4:
            targets.append(".".join(parts[:3] + ["255"]))
    return targets


class DiscoveryBeacon:
    """Broadcasts 'GTAVRL1;{json}' on UDP 5558 every 2 s so the trainer can find this PC without an IP."""

    def __init__(self, rl_port: int, beacon_port: int = BEACON_PORT, interval_sec: float = 2.0) -> None:
        self.rl_port = int(rl_port)
        self.beacon_port = int(beacon_port)
        self.interval_sec = max(0.2, float(interval_sec))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="discovery-beacon")
        self._thread.start()

    def _loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            while not self._stop.is_set():
                msg = BEACON_MAGIC + ";" + json.dumps(
                    {"service": "gta-rl", "port": self.rl_port, "host": socket.gethostname(), "version": SERVER_VERSION}
                )
                for target in _broadcast_targets():
                    try:
                        sock.sendto(msg.encode("utf-8"), (target, self.beacon_port))
                    except OSError:
                        pass
                self._stop.wait(self.interval_sec)
        finally:
            sock.close()

    def stop(self) -> None:
        self._stop.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Lockstep RL Server for System A (GTA V PC)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_RL_PORT)
    parser.add_argument("--telemetry-port", type=int, default=DEFAULT_TELEMETRY_PORT)
    parser.add_argument("--transport", choices=("tcp", "zmq"), default="tcp")
    parser.add_argument("--tick-ms", type=float, default=35.0)
    parser.add_argument("--reset-reverse-sec", type=float, default=1.1)
    parser.add_argument("--reset-forward-sec", type=float, default=0.22)
    parser.add_argument("--allow-reverse", action="store_true")
    parser.add_argument("--auto-recover", action="store_true", help="Enable legacy scripted on-foot carjack loop")
    parser.add_argument("--no-auto-recover", action="store_true", help="Deprecated no-op (RL foot mode is default)")
    parser.add_argument("--capture", choices=("auto", "dxcam", "mss"), default="auto")
    parser.add_argument("--controller", choices=("auto", "vgamepad", "keyboard"), default="auto")
    parser.add_argument("--window", default="Grand Theft Auto V")
    parser.add_argument("--keybindings", default=None, help="Path to keybindings JSON file")
    parser.add_argument("--no-crash-done", action="store_true")
    parser.add_argument("--offroad-done-steps", type=int, default=0)
    parser.add_argument("--stuck-done-steps", type=int, default=40)
    parser.add_argument("--auto-aim", action="store_true",
                        help="Old behaviour: the in-game script shoots the nearest target (default: aim with the crosshair)")
    parser.add_argument("--demo-key", default=None,
                        help="Key that hands the keyboard and mouse to you (teach the agent). Default: \"agent_takeover\" in keybindings.json, else F11")
    parser.add_argument("--frame-profile", default="fast",
                        help="Picture sent to the trainer: fast (84x160 grey), quality (128x224 RGB), hd (180x320 RGB) or HxW[xC]. Must match the trainer")
    parser.add_argument("--no-demo", action="store_true", help="Disable the human demonstration mode")
    parser.add_argument("--no-stats", action="store_true", help="No live training HUD / [STATS] console lines")
    parser.add_argument("--stats-port", type=int, default=5559, help="UDP port the trainer streams its statistics to")
    parser.add_argument("--stats-print-sec", type=float, default=10.0, help="print a [STATS] line in this console every N seconds (0 = off)")
    parser.add_argument("--no-overlay", action="store_true", help="No on-screen activity overlay (console menu only)")
    parser.add_argument("--demo-max-hold", type=float, default=4.0, help="Longest single human decision in demo mode (seconds)")
    parser.add_argument("--no-beacon", action="store_true", help="Disable the LAN discovery broadcast (UDP 5558)")
    args = parser.parse_args()

    try:  # a click in this console (QuickEdit) freezes every print() and with it the whole server + F10/F11: switch it off
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)  # clear ENABLE_QUICK_EDIT_MODE, set ENABLE_EXTENDED_FLAGS
    except Exception:
        pass

    try:
        ctypes.windll.kernel32.SetConsoleTitleW(f"GTA RL server {SERVER_VERSION}")  # the version is in the window title ...
    except Exception:
        pass
    print("=" * 64 + f"\n  GTA RL SERVER  build {SERVER_VERSION}\n" + "=" * 64, flush=True)  # ... in the first console line ...

    auto_recover = bool(args.auto_recover) and not bool(args.no_auto_recover)
    keybindings = load_keybindings(args.keybindings)

    base_dir = Path(__file__).resolve().parent.parent
    activities = ActivityRegistry(base_dir / "activities.json")
    constraints = ConstraintSet(base_dir / "constraints.json")
    if not (base_dir / "activities.json").exists():
        activities.save()
    menu = None
    shared_human: dict[str, Any] = {}  # the recorder/menu are created once and reused when the supervisor rebuilds the server

    def build() -> tuple["RLBridgeServer", Optional["DiscoveryBeacon"]]:
        nonlocal menu
        human = shared_human.get("rec")
        if human is None and not args.no_demo:
            try:
                from game_connector.human_input import HumanRecorder

                demo_key = args.demo_key or str(keybindings.get("agent_takeover") or "f11")
                from game_connector.activity_menu import ActivityMenu, ActivityOverlay

                stats = None
                if not args.no_stats:
                    from game_connector.stats_hud import StatsListener, console_line

                    stats = StatsListener(port=args.stats_port)
                    if stats.ok and args.stats_print_sec > 0:
                        def _print_stats() -> None:
                            last_print = 0.0
                            while True:
                                time.sleep(1.0)
                                if stats.age() < 5.0 and time.monotonic() - last_print >= args.stats_print_sec:
                                    last_print = time.monotonic()
                                    print(console_line(stats.latest), flush=True)

                        threading.Thread(target=_print_stats, daemon=True, name="stats-print").start()
                overlay = None if args.no_overlay else ActivityOverlay(stats_source=stats, version=SERVER_VERSION)
                menu = ActivityMenu(activities, overlay=overlay)
                human = HumanRecorder(toggle_key=demo_key, menu=menu)
                shared_human["rec"] = human
                logger.info("Human demonstration mode: press %s in the game to take over and teach the agent", demo_key.upper())
            except Exception as exc:  # the server must start even if this cannot
                logger.warning("Human demonstration mode unavailable: %s", exc)
        from shared.frame_profiles import get_profile

        prof = get_profile(args.frame_profile)
        grabber = GrayscaleScreenGrabber(window_title=args.window, backend=args.capture, width=prof.width,
                                         height=prof.height, color=prof.channels == 3)
        logger.info("Picture profile '%s': %dx%d %s (the trainer must use --frame-profile %s)", prof.name, prof.height, prof.width,
                    "RGB" if prof.channels == 3 else "grey", args.frame_profile)
        actuator = HybridDrivingActuator(backend=args.controller, window_title=args.window, keybindings=keybindings)
        telemetry = TelemetryListener(host="127.0.0.1", port=args.telemetry_port)
        logger.info(
            "Initialized capture=%s actuator=%s telemetry=127.0.0.1:%d auto_recover=%s LAN_IPs=%s",
            grabber.backend_name,
            actuator.backend_name,
            telemetry.bound_port,
            auto_recover,
            _local_ipv4_hints() or ["unknown"],
        )
        server = RLBridgeServer(
            host=args.host,
            port=args.port,
            telemetry_port=args.telemetry_port,
            transport=args.transport,
            step_tick_sec=args.tick_ms / 1000.0,
            reset_reverse_sec=args.reset_reverse_sec,
            reset_forward_sec=args.reset_forward_sec,
            allow_reverse=args.allow_reverse,
            auto_recover_vehicle=auto_recover,
            terminate_on_crash=not args.no_crash_done,
            terminate_offroad_steps=args.offroad_done_steps,
            terminate_stuck_steps=args.stuck_done_steps,
            grabber=grabber,
            actuator=actuator,
            telemetry=telemetry,
            crosshair_fire=not args.auto_aim,
            human=human,
            menu=menu,
            activities=activities,
            constraints=constraints,
            demo_max_hold_sec=args.demo_max_hold,
        )
        beacon = None if args.no_beacon else DiscoveryBeacon(rl_port=args.port)
        if beacon is not None:
            logger.info("LAN discovery beacon on UDP %d (trainer finds this PC automatically with --host auto)", BEACON_PORT)
        return server, beacon

    # Supervisor: if the server dies for ANY reason (capture backend error, socket error, bug) it is rebuilt and
    # restarted automatically, so a crash here is never mistaken for a trainer problem. Ctrl+C exits cleanly.
    restarts = 0
    while True:
        server = None
        beacon = None
        started = time.monotonic()
        try:
            server, beacon = build()
            server.serve_forever()
            if server.stop_event.is_set():
                break
            logger.error("RL server loop ended unexpectedly.")
        except KeyboardInterrupt:
            logger.info("Shutting down RL server...")
            break
        except Exception:
            logger.exception("RL server crashed")
        finally:
            if beacon is not None:
                beacon.stop()
            if server is not None:
                server.stop()
                try:
                    server.close()
                except Exception:
                    pass
        if time.monotonic() - started > 60.0:
            restarts = 0  # it ran fine for a while: this is a new failure, not a crash loop
        restarts += 1
        delay = min(30.0, 2.0 * restarts)
        logger.warning("Restarting the RL server automatically in %.0f s (restart #%d). Ctrl+C to quit.", delay, restarts)
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            logger.info("Shutting down RL server...")
            break


if __name__ == "__main__":
    main()
