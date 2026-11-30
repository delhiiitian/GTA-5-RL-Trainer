"""End-to-end tests for Phase 2 RLBridgeServer, RemoteGTAVEnv, recovery, and SB3 training."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO, SAC

_GAME_DIR = Path(__file__).resolve().parents[2] / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

from compute_brain.remote_gtav_env import RemoteGTAVEnv
from compute_brain.train_rl import (
    _iter_feature_extractors,
    find_latest_checkpoint,
    resolve_training_device,
    run_random_test,
    train_agent,
)
from game_connector.rl_server import HybridDrivingActuator, RLBridgeServer, TelemetryListener, load_keybindings
from shared.rl_protocol import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    RLAction,
    pack_action,
    pack_observation,
    unpack_action,
    unpack_observation,
)


class _MockGrabber:
    def grab_gray(self) -> np.ndarray:
        return np.full((FRAME_HEIGHT, FRAME_WIDTH), 120, dtype=np.uint8)

    def close(self) -> None:
        pass


class _MockActuator:
    def __init__(self) -> None:
        self.steps: list[tuple[float, float, bool]] = []
        self.resets = 0
        self.bailed = 0
        self.jumps = 0
        self.released = 0
        self.last_reset_timings = (0.0, 0.0, 0.0)
        self.foot_steps: list[dict[str, object]] = []

    def apply_step(
        self,
        steering: float,
        throttle_brake: float,
        duration_sec: float,
        handbrake: bool = False,
    ) -> None:
        self.steps.append((steering, throttle_brake, handbrake))

    def reset_vehicle(
        self, reverse_sec: float, forward_sec: float = 0.35, turn_dir: float = 0.0
    ) -> None:
        self.resets += 1
        self.last_reset_timings = (reverse_sec, forward_sec, turn_dir)

    def bail_out_vehicle(self) -> None:
        self.bailed += 1

    def trigger_jump(self, hold: float = 0.12) -> None:
        self.jumps += 1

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
        self.foot_steps.append(
            {
                "turn_deg": turn_deg,
                "sprint": sprint,
                "walk": walk,
                "jump": jump,
                "tap_f": tap_f,
                "melee": melee,
            }
        )

    def release_all(self) -> None:
        self.released += 1

    def close(self) -> None:
        pass


def _start_mock_server() -> tuple[RLBridgeServer, _MockActuator, threading.Thread]:
    grabber = _MockGrabber()
    actuator = _MockActuator()
    telemetry = TelemetryListener(host="127.0.0.1", port=0)
    server = RLBridgeServer(
        host="127.0.0.1",
        port=0,
        transport="tcp",
        step_tick_sec=0.0,
        reset_reverse_sec=0.0,
        reset_forward_sec=0.0,
        recovery_timeout_sec=5.0,
        grabber=grabber,
        actuator=actuator,
        telemetry=telemetry,
    )
    ready = threading.Event()
    thread = threading.Thread(target=server.serve_forever, kwargs={"ready_event": ready}, daemon=True)
    thread.start()
    assert ready.wait(timeout=3.0)
    return server, actuator, thread


def test_rl_protocol_action_and_observation_roundtrip() -> None:
    act_bytes = pack_action(RLAction(steering=-0.75, throttle_brake=1.5, handbrake=0.8, reset=True, jump=True))
    act = unpack_action(act_bytes)
    assert act.steering == pytest.approx(-0.75)
    assert act.throttle_brake == pytest.approx(1.0)
    assert act.handbrake == pytest.approx(0.8)
    assert act.reset is True
    assert act.release_all is False
    assert act.jump is True

    frame = np.arange(FRAME_HEIGHT * FRAME_WIDTH, dtype=np.uint8).reshape((FRAME_HEIGHT, FRAME_WIDTH))
    obs_bytes = pack_observation(frame, reward=3.25, terminated=True, truncated=False, info={"speed": 12.5})
    obs = unpack_observation(obs_bytes)
    assert obs.frame.shape == (FRAME_HEIGHT, FRAME_WIDTH)
    assert obs.frame.dtype == np.uint8
    assert np.array_equal(obs.frame, frame)
    assert obs.reward == pytest.approx(3.25)
    assert obs.terminated is True
    assert obs.truncated is False
    assert obs.info == {"speed": 12.5}


def test_remote_env_lockstep_telemetry_and_phase2_rewards() -> None:
    server, actuator, thread = _start_mock_server()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)

    def send(pkt_dict: dict) -> None:
        udp.sendto(json.dumps(pkt_dict).encode("utf-8"), addr)
        time.sleep(0.02)

    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp")
        try:
            check_env(env, skip_render_check=True)

            send({"in_vehicle": True, "speed": 10.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "is_driveable": True})
            obs, reset_info = env.reset()
            assert obs["image"].shape == (4, FRAME_HEIGHT, FRAME_WIDTH)
            assert obs["vec"].shape == (67,)
            assert reset_info["reset"] is True

            # Handbrake only in a TIGHT TURN AT SPEED (>= 40 km/h and |steer| >= 0.6): 36 km/h, a straight line or a low speed gate it off
            env.step(np.array([0.8, 0.9, 0.9], dtype=np.float32))
            assert actuator.steps[-1][2] is False  # 36 km/h is too slow
            send({"in_vehicle": True, "speed": 12.5, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "is_driveable": True})
            env.step(np.array([0.2, 0.9, 0.9], dtype=np.float32))
            assert actuator.steps[-1][2] is False  # fast but nearly straight
            env.step(np.array([0.8, 0.9, 0.9], dtype=np.float32))
            assert actuator.steps[-1][2] is True  # fast + steering hard = a tight turn
            send({"in_vehicle": True, "speed": 2.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "is_driveable": True})
            env.step(np.array([0.8, 0.9, 0.9], dtype=np.float32))
            assert actuator.steps[-1][2] is False

            # Wanted level chase vs hideout stealth reward + escape bonus
            send({"in_vehicle": True, "speed": 10.0, "on_road": True, "road_dist": 0.5, "wanted_level": 0, "engine_health": 1000.0, "is_driveable": True})
            _, r0, _, _, _ = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            send({"in_vehicle": True, "speed": 10.0, "on_road": True, "road_dist": 0.5, "wanted_level": 2, "stars_flashing": False, "engine_health": 1000.0, "is_driveable": True})
            _, r2, _, _, info2 = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert r2 > r0
            assert info2["wanted_level"] == 2

            # Escalating stall penalty when stopped
            env.reward_engine.grace_steps = 0
            server.tracker.crash_grace_until = 0.0
            send({"in_vehicle": True, "speed": 0.0, "on_road": True, "road_dist": 0.5, "wanted_level": 0, "engine_health": 1000.0, "is_driveable": True})
            _, r_s1, _, _, _ = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
            for _ in range(4):
                _, r_s5, _, _, _ = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
            assert r_s5 < r_s1

            # Police hideout mode (stars_flashing=True) -> clears stuck_steps and gives +20 on escape
            send({"in_vehicle": True, "speed": 0.0, "on_road": False, "road_dist": 8.0, "wanted_level": 2, "stars_flashing": True, "engine_health": 1000.0, "is_driveable": True})
            _, r_hide, term_hide, _, info_hide = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
            assert term_hide is False
            assert info_hide["hiding_unseen"] is True
            assert info_hide["stuck_steps"] == 0
            assert r_hide > 0.0

            send({"in_vehicle": True, "speed": 6.0, "on_road": True, "road_dist": 0.5, "wanted_level": 0, "stars_flashing": False, "engine_health": 1000.0, "is_driveable": True})
            _, r_esc, _, _, info_esc = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert info_esc["escaped_police"] is True
            assert r_esc > 15.0

            # Pulled out of vehicle mid-episode terminates immediately & keeps on-foot pos_x/pos_y
            send({"in_vehicle": False, "is_dead": False, "pos_x": 12.5, "pos_y": -34.5, "nearest_veh_dist": 4.0})
            _, r_out, term_out, _, info_out = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert term_out is True
            assert r_out <= -15.0
            assert info_out["in_vehicle"] is False
            assert info_out["pos_x"] == pytest.approx(12.5)
            assert info_out["pos_y"] == pytest.approx(-34.5)
            assert "raw" in info_out

            # Body health dropping below 300 mid-episode marks wrecked & terminates immediately
            send({"in_vehicle": True, "speed": 6.0, "on_road": True, "road_dist": 0.5, "engine_health": 800.0, "body_health": 800.0, "is_driveable": True})
            env.reset()
            env.reward_engine.grace_steps = 0
            server.tracker.crash_grace_until = 0.0
            send({"in_vehicle": True, "speed": 6.0, "on_road": True, "road_dist": 0.5, "engine_health": 800.0, "body_health": 290.0, "is_driveable": True})
            _, _, term_body, _, info_body = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert term_body is True
            assert info_body["wrecked"] is True

            # Wheelspin / micro-oscillation at same (pos_x, pos_y) gives NO speed bonus and terminates as stuck
            send({"in_vehicle": True, "speed": 3.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True, "pos_x": 100.0, "pos_y": 200.0})
            env.reset()
            env.reward_engine.grace_steps = 0
            env.reward_engine.terminate_stuck_steps = 20
            server.tracker.crash_grace_until = 0.0
            server.tracker.terminate_stuck_steps = 20
            for k in range(45):
                send({"in_vehicle": True, "speed": 3.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True, "pos_x": 100.0 + (k % 2) * 0.4, "pos_y": 200.0})
                _, r_spin, term_spin, _, info_spin = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
                if term_spin:
                    break
            assert term_spin is True
            assert info_spin["stuck"] is True
            assert r_spin < 0.0
            assert info_spin["pos_x"] is not None
            assert info_spin["pos_y"] is not None
            assert info_spin["max_disp"] < 10.0
            assert actuator.released >= 1

            # Stuck/trapped resets: budging >=2.0m keeps car; staying within <2.0m for 4 tries triggers pending_abandon
            server.auto_recover_vehicle = False
            send({"in_vehicle": True, "speed": 6.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True, "pos_x": 300.0, "pos_y": 400.0})
            env.reset()
            env.reward_engine.trapped_resets = 0
            env.reward_engine.stuck_anchor_pos = None
            server.tracker.stuck_resets_same_spot = 0
            server.tracker.stuck_anchor_pos = None
            server.tracker.crash_grace_until = 0.0
            for attempt in range(3):
                for _ in range(5):
                    env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
                send({"in_vehicle": True, "speed": 0.0, "crashed": True, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 980.0 - attempt * 10.0, "is_driveable": True, "pos_x": 300.5, "pos_y": 400.2})
                _, _, term_ci, _, info_ci = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
                assert term_ci is True
                assert info_ci["pending_abandon"] is False
                env.reset()
                send({"in_vehicle": True, "speed": 6.0, "crashed": False, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 980.0 - attempt * 10.0, "is_driveable": True, "pos_x": 300.5, "pos_y": 400.2})
            for _ in range(5):
                env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            send({"in_vehicle": True, "speed": 0.0, "crashed": True, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 940.0, "is_driveable": True, "pos_x": 300.6, "pos_y": 400.3})
            _, _, term_c4, _, info_c4 = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert term_c4 is True
            assert info_c4["pending_abandon"] is True

            # Circling in same 10m cell (>25 steps inside same cell) gets penalized
            env.reward_engine.terminate_stuck_steps = 200
            env.reward_engine.terminate_offroad_steps = 200
            server.tracker.terminate_stuck_steps = 200
            server.tracker.terminate_offroad_steps = 200
            send({"in_vehicle": True, "speed": 6.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True, "pos_x": 500.0, "pos_y": 500.0})
            env.reset()
            env.reward_engine.grace_steps = 0
            server.tracker.crash_grace_until = 0.0
            _, r_new_cell, _, _, info_new = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert info_new["zone_camp"] == 1 or info_new["new_zone"] is True
            env.reward_engine.step_dt = 0.2  # camping in one cell is measured in game seconds: 35 steps = 7 s
            for step_i in range(35):
                angle = (step_i % 4) * (3.14159 / 2.0)
                send({"in_vehicle": True, "speed": 5.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True, "pos_x": 502.0 + np.cos(angle) * 2.0, "pos_y": 502.0 + np.sin(angle) * 2.0})
                _, r_circle, _, _, info_circle = env.step(np.array([0.5, 0.8, -1.0], dtype=np.float32))
            assert info_circle["zone_camp"] >= 25
            assert r_circle < 0.0
        finally:
            env.close()
    finally:
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_damaged_vehicle_bailout_melee_and_carjack_recovery() -> None:
    server, actuator, thread = _start_mock_server()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    stop_feeder = threading.Event()

    def feeder() -> None:
        t_start = time.monotonic()
        while not stop_feeder.is_set():
            if actuator.bailed == 0:
                pkt = {"in_vehicle": True, "engine_health": 210.0, "body_health": 400.0, "is_driveable": False}
            elif len([s for s in actuator.foot_steps if s["melee"]]) == 0:
                pkt = {"in_vehicle": False, "threat_combat": True, "nearest_ped_dist": 2.0, "nearest_ped_angle": 15.0, "nearest_veh_dist": 10.0, "nearest_veh_angle": -10.0}
            elif len([s for s in actuator.foot_steps if s["tap_f"]]) == 0:
                pkt = {"in_vehicle": False, "threat_combat": False, "pos_x": 10.0, "pos_y": 10.0, "nearest_veh_dist": 8.0, "nearest_veh_angle": 5.0}
                if len([s for s in actuator.foot_steps if s["jump"]]) >= 1:
                    pkt["nearest_veh_dist"] = 2.8
            else:
                pkt = {"in_vehicle": True, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True, "speed": 0.0, "on_road": True, "road_dist": 0.0}
            udp.sendto(json.dumps(pkt).encode("utf-8"), addr)
            if (time.monotonic() - t_start) > 4.0:
                break
            time.sleep(0.04)

    feeder_thread = threading.Thread(target=feeder, daemon=True)
    feeder_thread.start()
    time.sleep(0.08)

    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp")
        try:
            _, info = env.reset()
            assert info.get("recovered") is True
            assert info.get("bailed") is True
            assert info.get("melee", 0) >= 1
            assert info.get("jumps", 0) >= 1
            assert info.get("hijacks", 0) >= 1
            assert info.get("engine_health") == pytest.approx(1000.0)
        finally:
            env.close()
    finally:
        stop_feeder.set()
        feeder_thread.join(timeout=1.0)
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_100_step_random_loop_and_sb3_training() -> None:
    server, _, thread = _start_mock_server()
    sb3_device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp")
        try:
            summary = run_random_test(env, steps=100)
            assert summary["fps"] > 30.0
            assert summary["mean_latency_ms"] < 50.0

            ppo = PPO("MultiInputPolicy", env, n_steps=16, batch_size=8, n_epochs=1, verbose=0, device=sb3_device)
            ppo.learn(total_timesteps=32)

            sac = SAC(
                "MultiInputPolicy",
                env,
                buffer_size=64,
                learning_starts=8,
                batch_size=4,
                verbose=0,
                device=sb3_device,
            )
            sac.learn(total_timesteps=16)
        finally:
            env.close()
    finally:
        server.stop()
        thread.join(timeout=2.0)


def test_resolve_training_device(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    assert resolve_training_device("cpu") == "cpu"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"(?i)cuda"):
        resolve_training_device("cuda")
    assert resolve_training_device("auto") == "cpu"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: types.SimpleNamespace(name="Mock RTX 5050", total_memory=8 * (1024**3)),
    )
    assert resolve_training_device("cuda") == "cuda"
    assert resolve_training_device("auto") == "cuda"


def test_auto_resume_and_legacy_2action_cnn_transfer(tmp_path: Path) -> None:
    server, _, thread = _start_mock_server()
    sb3_device = "cuda" if torch.cuda.is_available() else "cpu"

    class _Dummy2ActEnv(gym.Env):
        def __init__(self) -> None:
            self.observation_space = spaces.Box(0, 255, shape=(4, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros((4, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8), {}

        def step(self, action):
            return np.zeros((4, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8), 1.0, False, False, {}

    legacy_zip = tmp_path / "gtav_sac_latest.zip"
    legacy_sac = SAC(
        "CnnPolicy",
        _Dummy2ActEnv(),
        buffer_size=32,
        learning_starts=8,
        batch_size=4,
        policy_kwargs={"features_extractor_kwargs": {"features_dim": 512}, "net_arch": [512, 512]},
        device=sb3_device,
    )
    legacy_sac.save(str(legacy_zip))

    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp")
        try:
            v2_final = train_agent(
                env=env,
                algo="sac",
                total_timesteps=8,
                save_dir=tmp_path,
                batch_size=4,
                device=sb3_device,
                buffer_size=32,
                gradient_steps=1,
                learning_starts=4,
                rolling_save_steps=4,
            )
            assert find_latest_checkpoint(tmp_path, "sac") is not None
            loaded_v2 = SAC.load(str(v2_final), device="cpu", buffer_size=32)
            assert loaded_v2.action_space.shape == (6,)
            assert loaded_v2.num_timesteps >= 8
            assert len(_iter_feature_extractors(loaded_v2)) >= 1

            resumed_final = train_agent(
                env=env,
                algo="sac",
                total_timesteps=8,
                save_dir=tmp_path,
                batch_size=4,
                device=sb3_device,
                buffer_size=32,
                gradient_steps=1,
                learning_starts=4,
                rolling_save_steps=4,
            )
            loaded_resumed = SAC.load(str(resumed_final), device="cpu", buffer_size=32)
            assert loaded_resumed.num_timesteps >= 16

            import csv

            csv_path = tmp_path / "gtav_sac_metrics.csv"
            assert csv_path.exists()
            with csv_path.open("r", encoding="utf-8", newline="") as fp:
                rows = list(csv.DictReader(fp))
            assert len(rows) >= 16
            assert int(rows[-1]["step"]) >= 16
            for col in ("ep_rew_mean", "step_reward", "steer", "throttle", "speed_kmh", "objective", "kills"):
                assert col in rows[0]
        finally:
            env.close()
    finally:
        server.stop()
        thread.join(timeout=2.0)


def test_keybindings_offroad_and_jump_action(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import game_connector.rl_server as rl_srv

    events: list[tuple[str, str]] = []

    class _FakePDI:
        @staticmethod
        def keyDown(key: str) -> None:
            events.append(("down", key))

        @staticmethod
        def keyUp(key: str) -> None:
            events.append(("up", key))

    cfg_path = tmp_path / "keybindings.json"
    cfg_path.write_text(
        json.dumps(
            {
                "driving": {"accelerate": "up", "handbrake": "rctrl"},
                "on_foot": {"sprint": "lctrl", "jump": "j", "enter_exit_vehicle": "g"},
                "combat_mouse": {"camera_sensitivity": 4.0},
            }
        ),
        encoding="utf-8",
    )
    default_kb = load_keybindings()
    for platform_key in ("pc_keyboard_mouse", "pc_gamepad", "playstation", "xbox"):
        assert platform_key in default_kb
    assert default_kb["weapon_slots"]["sniper_rifle"] == "9"
    assert default_kb["pc_keyboard_mouse"]["aircraft_controls"]["toggle_landing_gear"] == "g"

    kb = load_keybindings(cfg_path)
    monkeypatch.setattr(rl_srv, "pydirectinput", _FakePDI)
    actuator = HybridDrivingActuator(backend="keyboard", keybindings=kb)
    monkeypatch.setattr(actuator, "_ensure_game_focus", lambda force=False: None)

    actuator.apply_step(0.0, 0.9, 0.01, handbrake=True)
    assert ("down", "up") in events
    assert ("down", "rctrl") in events

    events.clear()
    actuator.on_foot_step(sprint=True, jump=True, hold_sec=0.01)
    assert ("down", "w") in events
    assert ("down", "lctrl") in events
    jump_down_idx = events.index(("down", "j"))
    assert ("up", "lctrl") in events[:jump_down_idx]
    assert ("down", "lctrl") in events[jump_down_idx + 1 :]
    actuator.release_all()

    server, mock_act, thread = _start_mock_server()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    try:
        server._process_request(pack_action(RLAction(jump=True)))
        assert mock_act.jumps == 1

        env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp")
        try:
            udp.sendto(
                json.dumps(
                    {
                        "in_vehicle": True,
                        "speed": 8.0,
                        "on_road": False,
                        "road_dist": 8.0,
                        "engine_health": 950.0,
                        "body_health": 950.0,
                        "is_driveable": True,
                        "pos_x": 200.0,
                        "pos_y": 300.0,
                    }
                ).encode("utf-8"),
                addr,
            )
            time.sleep(0.02)
            env.reset()
            for idx in range(30):
                udp.sendto(
                    json.dumps(
                        {
                            "in_vehicle": True,
                            "speed": 8.0,
                            "on_road": False,
                            "road_dist": 8.0,
                            "engine_health": 950.0,
                            "body_health": 950.0,
                            "is_driveable": True,
                            "pos_x": 202.0 + idx * 2.0,
                            "pos_y": 300.0,
                        }
                    ).encode("utf-8"),
                    addr,
                )
                time.sleep(0.01)
                _, _, terminated, _, _ = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
                assert terminated is False
            assert env.reward_engine.pending_abandon is False
        finally:
            env.close()
    finally:
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_zero_damage_tap_road_sprint_and_reset_retries() -> None:
    server, mock_act, thread = _start_mock_server()
    server.recovery_timeout_sec = 0.6
    server.auto_recover_vehicle = True
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    stop_feeder = threading.Event()
    in_veh_state = {"val": True}

    def feeder() -> None:
        step = 0
        while not stop_feeder.is_set():
            step += 1
            if in_veh_state["val"]:
                pkt = {
                    "in_vehicle": True,
                    "veh_id": 42,
                    "speed": 1.2,
                    "on_road": True,
                    "road_dist": 0.5,
                    "engine_health": 1000.0,
                    "body_health": 1000.0,
                    "is_driveable": True,
                    "pos_x": 10.0,
                    "pos_y": 20.0,
                }
            else:
                # Flip back into vehicle after at least one retry on-foot recovery pass
                if len(mock_act.foot_steps) >= 3:
                    in_veh_state["val"] = True
                pkt = {
                    "in_vehicle": False,
                    "nearest_road_dist": 1.0,
                    "nearest_road_angle": 0.0,
                    "nearest_veh_dist": -1.0,
                    "pos_x": 10.0 + step * 1.0,
                    "pos_y": 20.0,
                }
            udp.sendto(json.dumps(pkt).encode("utf-8"), addr)
            time.sleep(0.03)

    feeder_thread = threading.Thread(target=feeder, daemon=True)
    feeder_thread.start()
    time.sleep(0.08)

    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp", max_recovery_retries=6)
        try:
            env.reset()
            env.reward_engine.grace_steps = 0

            # Minor 0-damage curb tap at low speed penalizes mildly without ending episode or abandoning
            udp.sendto(
                json.dumps(
                    {
                        "in_vehicle": True,
                        "veh_id": 42,
                        "speed": 1.2,
                        "crashed": True,
                        "on_road": True,
                        "road_dist": 0.5,
                        "engine_health": 1000.0,
                        "body_health": 1000.0,
                        "is_driveable": True,
                        "pos_x": 11.0,
                        "pos_y": 20.0,
                    }
                ).encode("utf-8"),
                addr,
            )
            time.sleep(0.02)
            _, r_tap, term_tap, _, info_tap = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert term_tap is False
            assert info_tap["crashed"] is False
            assert info_tap["pending_abandon"] is False
            assert r_tap < 0.5

            # On-foot state triggers reset() retry until inside vehicle & sprints straight (turn_deg=0.0)
            in_veh_state["val"] = False
            mock_act.foot_steps.clear()
            time.sleep(0.08)
            _, reset_info = env.reset()
            assert reset_info.get("recovered") is True
            assert reset_info.get("raw", {}).get("in_vehicle") is True
            assert any(fs["sprint"] is True and fs["turn_deg"] == 0.0 for fs in mock_act.foot_steps)
        finally:
            env.close()
    finally:
        stop_feeder.set()
        feeder_thread.join(timeout=1.0)
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_on_foot_wall_detour_changes_direction() -> None:
    server, mock_act, thread = _start_mock_server()
    server.recovery_timeout_sec = 0.8
    server.auto_recover_vehicle = True
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    stop_feeder = threading.Event()
    in_veh = {"val": False}

    def feeder() -> None:
        while not stop_feeder.is_set():
            if len(mock_act.foot_steps) >= 8:
                in_veh["val"] = True
            pkt = (
                {
                    "in_vehicle": True,
                    "veh_id": 77,
                    "speed": 0.0,
                    "engine_health": 1000.0,
                    "body_health": 1000.0,
                    "is_driveable": True,
                }
                if in_veh["val"]
                else {
                    "in_vehicle": False,
                    "nearest_road_dist": 1.0,
                    "nearest_road_angle": 0.0,
                    "nearest_veh_dist": 25.0,
                    "nearest_veh_angle": 0.0,
                    "pos_x": 50.0,
                    "pos_y": 60.0,
                }
            )
            udp.sendto(json.dumps(pkt).encode("utf-8"), addr)
            time.sleep(0.02)

    feeder_thread = threading.Thread(target=feeder, daemon=True)
    feeder_thread.start()
    time.sleep(0.08)

    try:
        res = server.recover_into_healthy_vehicle(force_abandon=False)
        assert res["recovered"] is True
        assert any(abs(float(fs["turn_deg"])) >= 75.0 and fs["sprint"] is True for fs in mock_act.foot_steps)
    finally:
        stop_feeder.set()
        feeder_thread.join(timeout=1.0)
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_vehicle_unstick_cycles_all_directions_and_strong_reverse(monkeypatch: pytest.MonkeyPatch) -> None:
    import game_connector.rl_server as rl_srv

    events: list[tuple[str, str]] = []

    class _FakePDI:
        @staticmethod
        def keyDown(key: str) -> None:
            events.append(("down", key))

        @staticmethod
        def keyUp(key: str) -> None:
            events.append(("up", key))

    monkeypatch.setattr(rl_srv, "pydirectinput", _FakePDI)
    act = HybridDrivingActuator(backend="keyboard")
    monkeypatch.setattr(act, "_ensure_game_focus", lambda force=False: None)

    cycle_keys: list[list[str]] = []
    for _ in range(4):
        events.clear()
        act.reset_vehicle(reverse_sec=0.015, forward_sec=0.015, turn_dir=0.0)
        cycle_keys.append([k for kind, k in events if kind == "down"])

    # Mode 0 uses brake+right, Mode 1 brake+left, Mode 2 straight brake then steer, Mode 3 wiggle left+right
    assert "d" in cycle_keys[0] and "s" in cycle_keys[0]
    assert "a" in cycle_keys[1] and "s" in cycle_keys[1]
    assert cycle_keys[2][0] == "s" and ("a" in cycle_keys[2] or "d" in cycle_keys[2])
    assert "a" in cycle_keys[3] and "d" in cycle_keys[3] and "s" in cycle_keys[3]

    server, mock_act, thread = _start_mock_server()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    try:
        udp.sendto(json.dumps({"in_vehicle": True, "on_road": True, "speed": 0.0, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True}).encode("utf-8"), addr)
        time.sleep(0.02)
        server._process_request(pack_action(RLAction(steering=0.0, throttle_brake=-0.2)))
        assert mock_act.steps[-1][1] == pytest.approx(0.0)
        server._process_request(pack_action(RLAction(steering=0.0, throttle_brake=-0.8)))
        assert mock_act.steps[-1][1] == pytest.approx(0.0)  # just stopped: driving always moves forward, reverse is not allowed yet
        server._veh_slow_since = time.monotonic() - 1.5  # nearly stopped for 1.5 s = stuck / blocked
        server._process_request(pack_action(RLAction(steering=0.0, throttle_brake=-0.8)))
        assert mock_act.steps[-1][1] == pytest.approx(-0.8)  # now the reverse manoeuvre is allowed
        server._reverse_until = 0.0
        server._veh_slow_since = time.monotonic() - 2.5  # stuck for 2.5 s and the agent only presses the gas: the server backs out by itself
        server._process_request(pack_action(RLAction(steering=0.0, throttle_brake=0.9)))
        assert mock_act.steps[-1][1] == pytest.approx(-0.8)
    finally:
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_objectives_kills_damage_switch_endurance_boat_and_water(tmp_path: Path) -> None:
    from compute_brain.reward_engine import LocalRewardEngine

    obj_file = tmp_path / "objective.json"
    obj_file.write_text(json.dumps({"objective": "rogue"}), encoding="utf-8")
    eng = LocalRewardEngine(
        objective="balanced",
        objective_file=obj_file,
        clean_milestone_sec=0.10,
        switch_unit_sec=0.02,
        grace_steps=0,
        step_dt=0.0,
    )
    eng.on_reset({"in_vehicle": True, "veh_id": 10, "engine_health": 1000.0, "body_health": 1000.0, "pos_x": 0.0, "pos_y": 0.0})

    # Rogue mode hot-loaded from objective.json: kills escalate + 5x police escape
    base_pkt = {"in_vehicle": True, "veh_id": 10, "speed": 6.0, "on_road": True, "road_dist": 0.5, "engine_health": 1000.0, "body_health": 1000.0, "peds_hit": 0, "kills": 0, "vehs_hit": 0, "pos_x": 10.0, "pos_y": 0.0}
    eng.evaluate(base_pkt)
    r_k1, _, _, info_k1 = eng.evaluate({**base_pkt, "peds_hit": 1, "kills": 1, "pos_x": 20.0})
    r_k2, _, _, _ = eng.evaluate({**base_pkt, "peds_hit": 2, "kills": 2, "pos_x": 30.0})
    assert info_k1["objective"] == "rogue"
    assert r_k2 > r_k1 > 10.0

    # 5x police escape (>= 100.0)
    eng.evaluate({**base_pkt, "wanted_level": 2, "peds_hit": 2, "kills": 2, "pos_x": 40.0})
    r_esc, _, _, info_esc = eng.evaluate({**base_pkt, "wanted_level": 0, "peds_hit": 2, "kills": 2, "pos_x": 50.0})
    assert info_esc["escaped_police"] is True
    assert r_esc >= 100.0

    # Vehicle switch: damage tiers (-150 -> 1x vs -450 -> 3x) AND frequent-switch curve (<10m=-10x..-1x, >10m=+linear)
    for step_idx in range(11):
        hp = 1000.0 - (15.0 * step_idx if step_idx > 0 else 0.0)
        eng.evaluate({**base_pkt, "veh_id": 10, "engine_health": hp, "body_health": hp, "peds_hit": 2, "kills": 2, "pos_x": 60.0 + step_idx * 5.0})
    r_sw_low, _, _, _ = eng.evaluate({**base_pkt, "veh_id": 20, "engine_health": 1000.0, "body_health": 1000.0, "peds_hit": 2, "kills": 2, "pos_x": 120.0})

    for step_idx in range(11):
        hp = 1000.0 - 45.0 * step_idx
        eng.evaluate({**base_pkt, "veh_id": 20, "engine_health": hp, "body_health": hp, "peds_hit": 2, "kills": 2, "pos_x": 130.0 + step_idx * 5.0})
    r_sw_high, _, _, info_sw = eng.evaluate({**base_pkt, "veh_id": 30, "engine_health": 1000.0, "body_health": 1000.0, "peds_hit": 2, "kills": 2, "pos_x": 200.0})
    assert info_sw["unique_vehs"] == 3
    assert r_sw_high > r_sw_low

    # Frequent switch time curve: 1m (-10x) < 3m (-8x) < 12m (> +linear)
    for step_idx in range(5):
        eng.evaluate({**base_pkt, "veh_id": 30, "peds_hit": 2, "kills": 2, "pos_x": 202.0 + step_idx})
    eng.advance_clock(0.06)  # ~3 simulated mins (3 * 0.02s) -> -8x penalty (milder than 1m=-10x)
    r_sw_3m, _, _, _ = eng.evaluate({**base_pkt, "veh_id": 31, "peds_hit": 2, "kills": 2, "pos_x": 208.0})
    assert r_sw_3m > r_sw_low
    for step_idx in range(5):
        eng.evaluate({**base_pkt, "veh_id": 31, "peds_hit": 2, "kills": 2, "pos_x": 210.0 + step_idx})
    eng.advance_clock(0.24)  # ~12 simulated mins -> linear positive bonus after 10 mins
    r_sw_12m, _, _, _ = eng.evaluate({**base_pkt, "veh_id": 32, "peds_hit": 2, "kills": 2, "pos_x": 216.0})
    assert r_sw_12m > 0.0 and r_sw_12m > r_sw_3m

    # Live switch to calm mode via objective.json: penalizes hitting peds & vehs, rewards clean road/endurance
    eng.advance_clock(0.02)
    obj_file.write_text(json.dumps({"objective": "calm"}), encoding="utf-8")
    r_calm_clean, _, _, info_calm = eng.evaluate({**base_pkt, "veh_id": 32, "peds_hit": 2, "kills": 2, "vehs_hit": 0, "pos_x": 220.0})
    assert info_calm["objective"] == "calm"
    assert r_calm_clean > 0.0
    eng.advance_clock(0.12)
    r_calm_milestone, _, _, _ = eng.evaluate({**base_pkt, "veh_id": 32, "peds_hit": 2, "kills": 2, "vehs_hit": 0, "pos_x": 230.0})
    assert r_calm_milestone > r_calm_clean + 10.0
    r_calm_hit, _, _, _ = eng.evaluate({**base_pkt, "veh_id": 32, "peds_hit": 3, "kills": 3, "vehs_hit": 1, "pos_x": 240.0})
    assert r_calm_hit < -30.0

    # Boat gives increasing reward without offroad penalty; swimming loses increasing points
    eng.evaluate({**base_pkt, "veh_id": 40, "in_boat": True, "in_water": True, "on_road": False, "road_dist": 50.0, "peds_hit": 3, "kills": 3, "vehs_hit": 1, "pos_x": 250.0})
    r_boat1, _, _, info_b = eng.evaluate({**base_pkt, "veh_id": 40, "in_boat": True, "in_water": True, "on_road": False, "road_dist": 50.0, "peds_hit": 3, "kills": 3, "vehs_hit": 1, "pos_x": 260.0})
    assert info_b["in_boat"] is True and info_b["offroad_steps"] == 0
    assert r_boat1 > 0.0

    r_swim1, term_s1, _, info_s1 = eng.evaluate({"in_vehicle": False, "is_swimming": True, "in_water": True, "pos_x": 270.0, "pos_y": 0.0})
    r_swim2, _, _, info_s2 = eng.evaluate({"in_vehicle": False, "is_swimming": True, "in_water": True, "pos_x": 271.0, "pos_y": 0.0})
    assert term_s1 is False and info_s1["is_swimming"] is True
    assert r_swim2 < r_swim1 < 0.0
    assert info_s2["swim_steps"] == 2


def test_hijack_does_not_double_tap_f_during_entry_animation() -> None:
    server, mock_act, thread = _start_mock_server()
    server.recovery_timeout_sec = 4.0
    server.auto_recover_vehicle = True
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    stop_feeder = threading.Event()
    entered_at = {"ts": 0.0}

    def feeder() -> None:
        while not stop_feeder.is_set():
            f_presses = [fs for fs in mock_act.foot_steps if fs["tap_f"]]
            if f_presses and entered_at["ts"] == 0.0:
                entered_at["ts"] = time.monotonic()
            # Simulate GTA V ~0.45s entry animation after F is pressed once
            in_car = entered_at["ts"] > 0.0 and (time.monotonic() - entered_at["ts"]) >= 0.45
            pkt = (
                {
                    "in_vehicle": True,
                    "veh_id": 88,
                    "speed": 0.0,
                    "engine_health": 1000.0,
                    "body_health": 1000.0,
                    "is_driveable": True,
                }
                if in_car
                else {
                    "in_vehicle": False,
                    "nearest_veh_id": 88,
                    "nearest_veh_dist": 2.2,
                    "nearest_veh_angle": 4.0,
                    "pos_x": 15.0,
                    "pos_y": 25.0,
                }
            )
            udp.sendto(json.dumps(pkt).encode("utf-8"), addr)
            time.sleep(0.02)

    feeder_thread = threading.Thread(target=feeder, daemon=True)
    feeder_thread.start()
    time.sleep(0.08)

    try:
        res = server.recover_into_healthy_vehicle(force_abandon=True)
        assert res["recovered"] is True
        assert res["hijacks"] == 1
        assert len([fs for fs in mock_act.foot_steps if fs["tap_f"]]) == 1
    finally:
        stop_feeder.set()
        feeder_thread.join(timeout=1.0)
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_entering_vehicle_guard_and_immediate_exit_penalty() -> None:
    from compute_brain.reward_engine import LocalRewardEngine

    eng = LocalRewardEngine(grace_steps=0)
    eng.on_reset({"in_vehicle": True, "veh_id": 55, "engine_health": 1000.0, "body_health": 1000.0, "pos_x": 0.0, "pos_y": 0.0})
    eng.evaluate({"in_vehicle": True, "veh_id": 55, "speed": 2.0, "engine_health": 1000.0, "body_health": 1000.0, "pos_x": 2.0, "pos_y": 0.0})
    r_exit, term_exit, _, _ = eng.evaluate({"in_vehicle": False, "is_dead": False, "pos_x": 2.0, "pos_y": 0.0})
    assert term_exit is True
    assert r_exit <= -35.0

    server, mock_act, thread = _start_mock_server()
    server.recovery_timeout_sec = 2.0
    server.auto_recover_vehicle = True
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    stop_feeder = threading.Event()
    started = time.monotonic()

    def feeder() -> None:
        while not stop_feeder.is_set():
            elapsed = time.monotonic() - started
            if elapsed >= 0.4:
                pkt = {"in_vehicle": True, "veh_id": 55, "engine_health": 1000.0, "body_health": 1000.0, "is_driveable": True}
            else:
                pkt = {"in_vehicle": False, "entering_vehicle": True, "nearest_veh_id": 55, "nearest_veh_dist": 1.5, "nearest_veh_angle": 0.0}
            udp.sendto(json.dumps(pkt).encode("utf-8"), addr)
            time.sleep(0.02)

    feeder_thread = threading.Thread(target=feeder, daemon=True)
    feeder_thread.start()
    time.sleep(0.08)

    try:
        res = server.recover_into_healthy_vehicle(force_abandon=False)
        assert res["recovered"] is True
        assert res["hijacks"] == 0
        assert len(mock_act.foot_steps) == 0
    finally:
        stop_feeder.set()
        feeder_thread.join(timeout=1.0)
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_unified_on_foot_and_vehicle_rl_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    import game_connector.rl_server as rl_srv
    from compute_brain.reward_engine import LocalRewardEngine

    mouse_moves: list[tuple[int, int]] = []
    key_events: list[tuple[str, str]] = []

    class _FakePDI:
        @staticmethod
        def keyDown(key: str) -> None:
            key_events.append(("down", key))

        @staticmethod
        def keyUp(key: str) -> None:
            key_events.append(("up", key))

    monkeypatch.setattr(rl_srv, "pydirectinput", _FakePDI)
    monkeypatch.setattr(rl_srv, "_send_relative_mouse", lambda dx, dy: mouse_moves.append((dx, dy)))
    foot_act = HybridDrivingActuator(backend="keyboard")
    monkeypatch.setattr(foot_act, "_ensure_game_focus", lambda force=False: None)
    foot_act.apply_on_foot_step(steering=0.6, throttle_brake=0.8, duration_sec=0.01)
    assert mouse_moves[-1][0] >= 40
    assert {k for kind, k in key_events if kind == "down"} == {"w", "shift"}
    key_events.clear()
    mouse_moves.clear()
    # Moving forward (>0.35) sprints with Shift even if action_btn=True instead of interrupting with jump
    foot_act.apply_on_foot_step(steering=0.0, throttle_brake=0.5, action_btn=True, duration_sec=0.01)
    assert foot_act._held_keys == {"w", "shift"}
    assert "space" not in [k for _, k in key_events]
    key_events.clear()
    mouse_moves.clear()
    # Normal mode uses mouse + W/Shift only (never A/D/S); A/D/S only enabled when unstick_mode=True
    foot_act.apply_on_foot_step(steering=0.85, throttle_brake=0.4, duration_sec=0.01, unstick_mode=False)
    assert mouse_moves[-1][0] >= 70
    assert foot_act._held_keys == {"w", "shift"}
    key_events.clear()
    mouse_moves.clear()
    foot_act.apply_on_foot_step(steering=-0.5, throttle_brake=-0.8, duration_sec=0.01, unstick_mode=False)
    assert mouse_moves[-1][0] <= -60
    assert foot_act._held_keys == set()
    key_events.clear()
    mouse_moves.clear()
    foot_act.apply_on_foot_step(steering=-0.5, throttle_brake=-0.8, duration_sec=0.01, unstick_mode=True)
    assert mouse_moves[-1][0] <= -60
    assert foot_act._held_keys == {"s", "a"}
    # Closed-loop camera alignment: 180 face-on view swings mouse right; -90 left view swings left; overhead -55 pitch lifts up
    mouse_moves.clear()
    foot_act.apply_on_foot_step(steering=0.0, throttle_brake=0.0, duration_sec=0.01, cam_player_angle=180.0, cam_pitch=-8.0)
    assert mouse_moves[-1][0] >= 120 and mouse_moves[-1][1] == 0
    mouse_moves.clear()
    foot_act.apply_on_foot_step(steering=0.0, throttle_brake=0.0, duration_sec=0.01, cam_player_angle=-90.0, cam_pitch=-55.0)
    assert mouse_moves[-1][0] <= -120 and mouse_moves[-1][1] <= -30
    key_events.clear()
    mouse_moves.clear()
    foot_act.reset_on_foot(turn_deg=110.0, back_sec=0.01, fwd_sec=0.01)
    down_keys = [k for kind, k in key_events if kind == "down"]
    assert "s" in down_keys and "space" in down_keys and "w" in down_keys
    assert abs(mouse_moves[-1][0]) >= 200
    foot_act.release_all()

    eng = LocalRewardEngine(objective="rogue", terminate_on_foot=False, grace_steps=0)
    eng.on_reset({"in_vehicle": False, "nearest_veh_dist": 12.0, "peds_hit": 0, "kills": 0, "pos_x": 0.0, "pos_y": 0.0})

    # Moving on foot toward a car + killing peds gives positive RL rewards without ending episode
    r_walk, term_w, _, info_w = eng.evaluate(
        {"in_vehicle": False, "nearest_veh_dist": 8.0, "peds_hit": 1, "kills": 1, "pos_x": 4.0, "pos_y": 0.0}
    )
    assert term_w is False
    assert info_w["on_foot_steps"] == 1
    assert r_walk > 10.0

    # Boarding a healthy vehicle grants +15.0 bonus
    r_board, term_b, _, _ = eng.evaluate(
        {"in_vehicle": True, "veh_id": 99, "speed": 2.0, "engine_health": 1000.0, "body_health": 1000.0, "peds_hit": 1, "kills": 1, "pos_x": 12.0, "pos_y": 0.0}
    )
    assert term_b is False
    assert r_board >= 15.0

    # Immediately jumping out of a healthy car gives heavy negative exit penalty (-25.0)
    r_early_out, _, _, _ = eng.evaluate(
        {"in_vehicle": False, "nearest_veh_dist": 2.0, "peds_hit": 1, "kills": 1, "pos_x": 12.5, "pos_y": 0.0}
    )
    assert r_early_out <= -20.0

    # Staying on foot past on_foot_grace_sec (>10m equivalent) triggers escalating penalty; boarding clears it
    eng_time = LocalRewardEngine(terminate_on_foot=False, on_foot_grace_sec=0.05, grace_steps=0, step_dt=0.0)
    eng_time.on_reset({"in_vehicle": False, "pos_x": 0.0, "pos_y": 0.0})
    r_before, _, _, _ = eng_time.evaluate({"in_vehicle": False, "pos_x": 0.0, "pos_y": 0.0})
    eng_time.advance_clock(0.12)
    r_over, _, _, info_over = eng_time.evaluate({"in_vehicle": False, "pos_x": 0.0, "pos_y": 0.0})
    assert info_over["on_foot_sec"] > 0.05
    assert r_over < r_before
    eng_time.evaluate({"in_vehicle": True, "veh_id": 7, "speed": 5.0, "pos_x": 5.0, "pos_y": 0.0})
    assert eng_time.on_foot_sec == 0.0

    # Reset on foot in unified RL mode returns immediately with zero recovery retries
    server, _, thread = _start_mock_server()
    server.auto_recover_vehicle = False
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    try:
        udp.sendto(json.dumps({"in_vehicle": False, "nearest_veh_dist": 6.0, "pos_x": 10.0, "pos_y": 20.0}).encode("utf-8"), addr)
        time.sleep(0.02)
        env = RemoteGTAVEnv(
            host="127.0.0.1",
            port=server.bound_port,
            transport="tcp",
            reward_engine=LocalRewardEngine(terminate_on_foot=False),
            max_recovery_retries=8,
        )
        try:
            _, info_r = env.reset()
            assert info_r.get("raw", {}).get("in_vehicle") is False
            _, r_step, term_step, _, _ = env.step(np.array([0.0, 0.8, -1.0], dtype=np.float32))
            assert term_step is False
            assert r_step > -5.0
        finally:
            env.close()
    finally:
        udp.close()
        server.stop()
        thread.join(timeout=2.0)


def test_continuous_forward_drive_streak_reward() -> None:
    from compute_brain.reward_engine import LocalRewardEngine

    eng = LocalRewardEngine(grace_steps=0)
    eng.on_reset({"in_vehicle": True, "veh_id": 11, "pos_x": 0.0, "pos_y": 0.0})

    # Same speed: later continuous step earns more than step 1; higher speed earns even more
    r_slow_1, _, _, info_1 = eng.evaluate(
        {"in_vehicle": True, "veh_id": 11, "speed": 8.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0, "pos_x": 8.0, "pos_y": 0.0}
    )
    for i in range(2, 25):
        r_slow_n, _, _, info_n = eng.evaluate(
            {"in_vehicle": True, "veh_id": 11, "speed": 8.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0, "pos_x": 8.0 * i, "pos_y": 0.0}
        )
    assert info_n["continuous_drive_steps"] > info_1["continuous_drive_steps"] == 1
    assert r_slow_n > r_slow_1

    r_fast, _, _, _ = eng.evaluate(
        {"in_vehicle": True, "veh_id": 11, "speed": 22.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0, "pos_x": 220.0, "pos_y": 0.0}
    )
    assert r_fast > r_slow_n

    # Stopping resets continuous_drive_steps back to 0
    _, _, _, info_stop = eng.evaluate(
        {"in_vehicle": True, "veh_id": 11, "speed": 0.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0, "pos_x": 220.0, "pos_y": 0.0}
    )
    assert info_stop["continuous_drive_steps"] == 0
