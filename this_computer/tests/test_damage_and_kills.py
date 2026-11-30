"""Damage dealt / taken, kill telemetry and the 'I am being hit' signal."""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

from compute_brain.remote_gtav_env import build_vec_obs
from compute_brain.reward_engine import LocalRewardEngine
from compute_brain.scoreboard import ScoreBoard

_GAME_DIR = Path(__file__).resolve().parents[2] / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

FOOT = {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_veh_dist": 15.0,
        "peds_hit": 0, "kills": 0, "damage_dealt": 0, "hit_events": 0}


def _eng(task: str = "free", obj: str = "balanced") -> LocalRewardEngine:
    e = LocalRewardEngine(grace_steps=0, step_dt=0.08, terminate_on_foot=False, objective=obj)
    e.set_task(task)
    e.on_reset(FOOT)
    return e


def _step(e: LocalRewardEngine, **kw):
    r, _, _, info = e.evaluate({**FOOT, "pos_x": 3.0, **kw})
    return r, info


def test_getting_hit_costs_real_points() -> None:
    r_ok, _ = _step(_eng())
    r_hit, info = _step(_eng(), player_health=178.0)  # a 22 HP hit (the biggest one in your log)
    assert info["health_lost"] == 22.0
    assert r_ok - r_hit > 3.0  # was ~0.7 before


def test_every_point_of_damage_dealt_is_rewarded_not_only_the_first_hit() -> None:
    e = _eng()
    r0, _ = _step(e)
    r1, i1 = _step(e, damage_dealt=25, hit_events=1, peds_hit=1)  # first hit on an NPC
    r2, i2 = _step(e, damage_dealt=50, hit_events=2, peds_hit=1)  # second hit on the SAME NPC
    assert i1["damage_step"] == 25 and i2["damage_step"] == 25
    assert r2 > r0 + 1.5  # the repeated hit still pays (0.08/HP), before it paid nothing


def test_damage_reward_depends_on_task_and_style() -> None:
    def gain(task: str, obj: str) -> float:
        base, _ = _step(_eng(task, obj))
        hit, _ = _step(_eng(task, obj), damage_dealt=30, hit_events=1, peds_hit=1)
        return hit - base

    assert gain("free", "rogue") > gain("free", "balanced") > 0.0
    assert gain("foot", "balanced") > 0.0
    assert gain("drive", "balanced") < 0.0  # hurting anyone is wrong while driving
    assert gain("free", "calm") < 0.0
    assert abs(gain("evade", "balanced")) < 3.0 and gain("evade", "balanced") < gain("free", "balanced")


def test_dead_seen_and_new_fields_pass_through_the_game_server_parser() -> None:
    from game_connector.rl_server import TelemetryListener

    tel = TelemetryListener(host="127.0.0.1", port=0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        udp.sendto(json.dumps({"in_vehicle": False, "kills": 2, "damage_dealt": 140, "hit_events": 7,
                               "dead_seen": 3, "cops_killed": 1}).encode(), ("127.0.0.1", tel.bound_port))
        time.sleep(0.2)
        pkt = tel.get_latest()
        assert pkt is not None
        assert (pkt.kills, pkt.damage_dealt, pkt.hit_events, pkt.dead_seen) == (2, 140.0, 7, 3)
    finally:
        udp.close()
        tel.close()


def test_recent_damage_signal_is_in_the_observation() -> None:
    assert build_vec_obs({"in_vehicle": False}, "balanced", "free", recent_damage=0.0)[23] == 0.0
    assert build_vec_obs({"in_vehicle": False}, "balanced", "free", recent_damage=0.6)[23] == 0.6
    assert build_vec_obs({"in_vehicle": False}, "balanced", "free", recent_damage=5.0)[23] == 1.0


def test_scoreboard_shows_hits_and_health_lost() -> None:
    sb = ScoreBoard(resume=False)
    sb.on_step(1.0, {"hit_events": 0, "damage_dealt": 0, "health_lost": 0.0})
    sb.on_step(1.0, {"hit_events": 2, "damage_dealt": 45, "health_lost": 10.0})
    sb.on_step(1.0, {"hit_events": 3, "damage_dealt": 70, "health_lost": 5.0})
    assert sb.hits_landed == 3 and sb.damage_dealt == 70.0 and sb.health_lost == 15.0
    assert "Hits landed 3" in sb.render_text()
