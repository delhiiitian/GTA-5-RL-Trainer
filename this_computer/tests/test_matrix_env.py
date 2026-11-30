"""The reward matrix inside the real environment: the active activity picks the column, the reward comes from the table."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "game_computer") not in sys.path:
    sys.path.append(str(ROOT / "game_computer"))

from compute_brain.remote_gtav_env import RemoteGTAVEnv  # noqa: E402
from game_connector.rl_server import RLBridgeServer, TelemetryListener  # noqa: E402


class _Grab:
    def grab_gray(self) -> np.ndarray:
        return np.full((84, 160), 100, np.uint8)

    def close(self) -> None:
        pass


class _Act:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _start():
    server = RLBridgeServer(host="127.0.0.1", port=0, transport="tcp", step_tick_sec=0.0, reset_reverse_sec=0.0, reset_forward_sec=0.0,
                            recovery_timeout_sec=5.0, grabber=_Grab(), actuator=_Act(), telemetry=TelemetryListener(host="127.0.0.1", port=0))
    ready = threading.Event()
    threading.Thread(target=server.serve_forever, kwargs={"ready_event": ready}, daemon=True).start()
    assert ready.wait(timeout=3.0)
    return server


def test_the_environment_pays_from_the_matrix_column_of_the_active_activity(tmp_path: Path) -> None:
    server = _start()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", server.telemetry.bound_port)
    car = {"in_vehicle": True, "speed": 13.9, "road_dist": 0.4, "on_road": True, "heading_diff": 0.0, "engine_health": 1000.0, "body_health": 1000.0,
           "is_driveable": True, "player_health": 200.0, "wanted_level": 0, "zone": "VINE", "pos_x": 0.0, "pos_y": 0.0}

    def feed(d: dict) -> None:
        udp.sendto(json.dumps(d).encode(), addr)
        time.sleep(0.05)

    env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp", reward_system="matrix",
                        matrix_path=str(tmp_path / "reward_matrix.csv"), activities_path=str(tmp_path / "act.json"), use_hold=False)
    try:
        assert (tmp_path / "reward_matrix.csv").exists()  # the table is written next to the checkpoints, ready to edit
        feed(car)
        env.reset()
        env._apply_activity(1)  # "drive calm"
        feed({**car, "pos_x": 14.0})
        _, r_calm, _, _, info = env.step(np.zeros(6, np.float32))
        assert info["matrix_column"] == "drive_calm" and "speed_kmh" in info["matrix_top"] and r_calm > 0.0
        env._apply_activity(2)  # "drive rogue": same driving, different column
        feed({**car, "pos_x": 28.0})
        _, r_rogue, _, _, info2 = env.step(np.zeros(6, np.float32))
        assert info2["matrix_column"] == "drive_rogue" and r_rogue != r_calm
        # running somebody over: negative in calm, positive in rogue
        env._apply_activity(1)
        feed({**car, "pos_x": 42.0, "peds_hit": 1, "kills": 1, "hit_events": 2})
        _, r_hit_calm, *_ = env.step(np.zeros(6, np.float32))
        env._apply_activity(2)
        feed({**car, "pos_x": 56.0, "peds_hit": 2, "kills": 2, "hit_events": 4})
        _, r_hit_rogue, *_ = env.step(np.zeros(6, np.float32))
        assert r_hit_calm < 0.0 < r_hit_rogue
        # a brand new activity gets its own column, copied from the profile it was created from
        reg_payload = env.registry.to_payload()
        new = env.registry.add("night racing", requires="vehicle", profile_from="drive_rogue")
        env._apply_activity(new.id)
        feed({**car, "pos_x": 70.0})
        _, _, _, _, info3 = env.step(np.zeros(6, np.float32))
        assert info3["matrix_column"] == "night_racing" and "night_racing" in env.matrix.columns
        assert env.matrix.weights_for("night_racing")["speed_kmh"] == env.matrix.weights_for("drive_rogue")["speed_kmh"]
        assert reg_payload  # (the registry payload is what the Game PC syncs)
    finally:
        env.close()
        udp.close()
