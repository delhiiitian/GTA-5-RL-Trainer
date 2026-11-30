"""Live training statistics: session counters, the UDP stream to the Game PC, the HUD text."""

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
from compute_brain.stats_broadcast import SessionStats, StatsBroadcaster  # noqa: E402
from game_connector.rl_server import RLBridgeServer, TelemetryListener  # noqa: E402
from game_connector.stats_hud import StatsListener, console_line, format_hud  # noqa: E402


def test_session_counters_deaths_dead_time_accuracy_and_reward_per_second() -> None:
    s = SessionStats()
    alive = {"in_vehicle": True, "speed": 10.0, "kills": 5, "hit_events": 20, "is_dead": False}
    s.update(alive, 0.5, 1.0, {"speed_kmh": 0.5}, {})
    s.update({**alive, "kills": 7, "hit_events": 23}, -0.25, 1.0, {"crash": -0.5, "speed_kmh": 0.25}, {"swings_on_target": 1.0, "swings_missed": 3.0})
    s.update({**alive, "kills": 7, "hit_events": 23, "is_dead": True}, -1.0, 2.0, {"dead": -1.0}, {})
    s.update({**alive, "kills": 7, "hit_events": 23, "is_dead": True}, 0.0, 3.0, {}, {})  # still dead: one death, but the dead time keeps counting
    p = s.payload()
    assert p["deaths"] == 1 and p["dead_s"] == 5 and p["crashes"] == 1
    assert p["kills"] == 2 and p["hits"] == 3  # counted from the first values seen in this session
    assert p["accuracy"] == 25  # 1 of 4 swings landed
    assert p["score"] == -0.75 and abs(p["positive"] - 0.75) < 0.06 and p["negative"] < 0
    assert abs(s.reward_per_second() - (-0.75 / 7.0)) < 1e-6
    assert p["distance_km"] > 0 and p["max_kmh"] == 36


def test_stats_travel_by_udp_and_the_hud_shows_them() -> None:
    hud = StatsListener(port=0, host="127.0.0.1")
    assert hud.ok
    tx = StatsBroadcaster(port=hud.port, interval=0.0)
    payload = {"mode": "AGENT", "activity": "drive calm", "profile": "drive_calm", "score": 1234.5, "rps": 0.42, "reward": 0.38,
               "top": [["speed_kmh", 0.17], ["camp_time", -0.04]], "positive": 1520.0, "negative": -285.5, "deaths": 3, "dead_s": 42, "crashes": 7,
               "kills": 12, "hits": 31, "accuracy": 38, "kmh": 54.0, "max_kmh": 120, "distance_km": 3.2, "stars": 0, "zone": "VINE", "hold": 1.2,
               "interrupt": "blocked", "camp_s": 75, "dry_s": 40, "steps": 25431, "updates": 22100, "episodes": 87, "actor_loss": -3.2,
               "critic_loss": 1.4, "ep_rew_mean": 4.1, "runtime_s": 5025, "decisions": 9000, "agent": "driving"}
    assert tx.maybe_send("127.0.0.1", payload)
    for _ in range(50):
        if hud.latest:
            break
        time.sleep(0.02)
    assert hud.latest["score"] == 1234.5 and hud.age() < 2.0
    lines = format_hud(hud.latest, hud.age())
    text = "\n".join(t for t, _ in lines)
    for needle in ("AI TRAINING LIVE", "drive calm", "+1,234.5", "deaths 3", "dead time 0:00:42", "accuracy 38%", "speed_kmh", "camp_time", "same area for", "no success for", "steps 25,431", "1:23:45"):
        assert needle in text, needle
    styles = {t.strip().split()[0]: st for t, st in lines if t.strip().startswith(("speed_kmh", "camp_time"))}
    assert styles["speed_kmh"] == "good" and styles["camp_time"] == "bad"  # green rewards, red penalties
    assert "[STATS]" in console_line(hud.latest) and "score +1,234.5" in console_line(hud.latest)
    assert format_hud({}, 99.0)[0][0].startswith("AI TRAINING - waiting")
    tx.close()
    hud.close()


class _Grab:
    def grab_gray(self) -> np.ndarray:
        return np.full((84, 160), 100, np.uint8)

    def close(self) -> None:
        pass


class _Act:
    def __getattr__(self, name):
        return lambda *a, **k: None


def test_the_environment_streams_its_statistics_while_it_plays(tmp_path: Path) -> None:
    hud = StatsListener(port=0, host="127.0.0.1")
    server = RLBridgeServer(host="127.0.0.1", port=0, transport="tcp", step_tick_sec=0.0, reset_reverse_sec=0.0, reset_forward_sec=0.0,
                            recovery_timeout_sec=5.0, grabber=_Grab(), actuator=_Act(), telemetry=TelemetryListener(host="127.0.0.1", port=0))
    ready = threading.Event()
    threading.Thread(target=server.serve_forever, kwargs={"ready_event": ready}, daemon=True).start()
    assert ready.wait(timeout=3.0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car = {"in_vehicle": True, "speed": 13.9, "road_dist": 0.4, "on_road": True, "heading_diff": 0.0, "engine_health": 1000.0, "body_health": 1000.0,
           "is_driveable": True, "player_health": 200.0, "wanted_level": 0, "zone": "VINE", "pos_x": 0.0, "pos_y": 0.0}
    env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp", reward_system="matrix", matrix_path=str(tmp_path / "m.csv"),
                        activities_path=str(tmp_path / "a.json"), use_hold=False, stats_port=hud.port)
    try:
        udp.sendto(json.dumps(car).encode(), ("127.0.0.1", server.telemetry.bound_port))
        time.sleep(0.05)
        env.reset()
        env._apply_activity(1)
        env.stats_extra = {"agent": "driving", "steps": 123, "updates": 99}
        for i in range(1, 4):
            udp.sendto(json.dumps({**car, "pos_x": 14.0 * i}).encode(), ("127.0.0.1", server.telemetry.bound_port))
            time.sleep(0.05)
            env.stats_tx.interval = 0.0
            env.step(np.zeros(6, np.float32))
        for _ in range(50):
            if hud.latest.get("steps") == 123 and hud.latest.get("decisions", 0) >= 3:
                break
            time.sleep(0.02)
        got = hud.latest
        assert got["activity"] == "drive calm" and got["mode"] == "AGENT" and got["steps"] == 123 and got["decisions"] >= 3
        assert got["top"] and got["score"] != 0 and got["profile"] == "drive_calm"
    finally:
        env.close()
        udp.close()
        hud.close()
