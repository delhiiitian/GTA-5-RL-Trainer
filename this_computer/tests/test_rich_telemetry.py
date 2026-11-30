"""Rich telemetry: pass-through on the game server, and the rewards / punishments built on it."""

from __future__ import annotations

import json
import re
import socket
import sys
import time
from pathlib import Path

from compute_brain.reward_engine import LocalRewardEngine

ROOT = Path(__file__).resolve().parents[2]
_GAME_DIR = ROOT / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

FOOT = {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_veh_dist": 15.0,
        "peds_hit": 0, "kills": 0}
CAR = {"in_vehicle": True, "veh_id": 1, "speed": 20.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0,
       "engine_health": 1000.0, "body_health": 1000.0, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0}


def _eng(task: str = "free", obj: str = "balanced") -> LocalRewardEngine:
    e = LocalRewardEngine(grace_steps=0, step_dt=0.08, terminate_on_foot=False, objective=obj)
    e.set_task(task)
    return e


def _foot(e: LocalRewardEngine, **kw):
    r, term, _, info = e.evaluate({**FOOT, "pos_x": 3.0, **kw})
    return r, term, info


def _car(e: LocalRewardEngine, **kw):
    r, term, _, info = e.evaluate({**CAR, "pos_x": 30.0, **kw})
    return r, term, info


def test_unknown_telemetry_fields_pass_through_the_game_server() -> None:
    from game_connector.rl_server import TelemetryListener

    tel = TelemetryListener(host="127.0.0.1", port=0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        big = {"in_vehicle": True, "speed": 5.0, "zone": "DOWNT", "traffic_ahead_dist": 12.5, "brand_new_field": 7,
               "pad": "x" * 2500}  # ~2.5 KB packet: must not be truncated
        udp.sendto(json.dumps(big).encode(), ("127.0.0.1", tel.bound_port))
        time.sleep(0.2)
        pkt = tel.get_latest()
        assert pkt is not None
        raw = pkt.to_raw()
        assert raw["zone"] == "DOWNT" and raw["traffic_ahead_dist"] == 12.5 and raw["brand_new_field"] == 7
        assert raw["speed"] == 5.0 and "extra" not in raw
    finally:
        udp.close()
        tel.close()


def test_every_field_the_engine_reads_is_sent_by_the_game_script() -> None:
    cs = (ROOT / "game_computer" / "RLTelemetry.cs").read_text(encoding="utf-8")
    engine = (ROOT / "this_computer" / "compute_brain" / "reward_engine.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'raw\.get\("([a-z_0-9]+)"', engine)) | set(re.findall(r'raw\["([a-z_0-9]+)"\]', engine))
    assert len(keys) > 40
    missing = [k for k in sorted(keys) if f'"{k}"' not in cs and f'\\"{k}\\"' not in cs]
    assert not missing, f"engine reads fields the in-game script never sends: {missing}"


def test_busted_is_punished_and_ends_the_episode() -> None:
    e = _eng()
    e.on_reset(FOOT)
    r_ok, t_ok, _ = _foot(e)
    e2 = _eng()
    e2.on_reset(FOOT)
    r_bust, t_bust, info = _foot(e2, is_busted=True)
    assert t_bust and not t_ok and info["busted"] is True and r_ok - r_bust > 24.0
    e3 = _eng()
    e3.on_reset(CAR)
    _, t_car, _ = _car(e3, is_busted=True)
    assert t_car


def test_fire_ragdoll_and_flipped_car_cost_points() -> None:
    for key, cost, kind in (("on_fire", 0.9, "foot"), ("is_ragdoll", 0.15, "foot"),
                            ("veh_upside_down", 0.9, "car"), ("veh_stuck_on_roof", 0.9, "car"), ("veh_on_fire", 0.9, "car")):
        e_base, e_bad = _eng(), _eng()
        fn = _foot if kind == "foot" else _car
        e_base.on_reset(FOOT if kind == "foot" else CAR)
        e_bad.on_reset(FOOT if kind == "foot" else CAR)
        r0, _, _ = fn(e_base)
        r1, _, _ = fn(e_bad, **{key: True})
        assert r0 - r1 >= cost, key


def test_new_city_zones_are_rewarded_once_per_session() -> None:
    e = _eng()
    e.on_reset({**FOOT, "zone": "DOWNT"})
    r0, _, i0 = _foot(e, zone="DOWNT")  # spawn district: no bonus
    r1, _, i1 = _foot(e, zone="VINE")  # new district
    r2, _, i2 = _foot(e, zone="VINE")  # same district again
    assert i1["new_zone"] == "VINE" and r1 - r2 > 2.5 and i0["new_zone"] == "" and i2["new_zone"] == ""
    assert i2["zones_visited"] == 2
    e.on_reset({**FOOT, "zone": "DOWNT"})  # a new episode keeps the session memory
    _, _, i3 = _foot(e, zone="VINE")
    assert i3["new_zone"] == "" and i3["zones_visited"] == 2


def test_headshots_pay_only_when_fighting_is_the_goal() -> None:
    def gain(task: str, obj: str) -> float:
        e0, e1 = _eng(task, obj), _eng(task, obj)
        for e in (e0, e1):
            e.on_reset({**FOOT, "headshot_kills": 0})
        r0, _, _ = _foot(e0, headshot_kills=0)
        r1, _, _ = _foot(e1, headshot_kills=1)
        return r1 - r0

    assert gain("free", "balanced") > 2.5 and gain("foot", "rogue") > 2.5
    assert gain("free", "calm") <= 0.0 and gain("evade", "balanced") <= 0.0 and gain("drive", "balanced") <= 0.0


def test_calm_driving_punishes_sliding_tailgating_and_pedestrian_near_misses() -> None:
    def cost(task: str, **tele) -> float:
        a, b = _eng(task), _eng(task)
        a.on_reset(CAR)
        b.on_reset(CAR)
        r0, _, _ = _car(a)
        r1, _, _ = _car(b, **tele)
        return r0 - r1

    assert cost("drive", veh_lat_speed=9.0) > 0.1
    assert cost("drive", traffic_ahead_dist=4.0) >= 0.15
    assert cost("drive", ped_ahead_dist=5.0) >= 0.19
    assert cost("free", traffic_ahead_dist=4.0, ped_ahead_dist=5.0, veh_lat_speed=9.0) < 0.01  # free play is not scolded


def test_fleeing_the_police_search_area_is_rewarded() -> None:
    wanted = {**FOOT, "wanted_level": 2, "wanted_center_dist": 30.0}

    def run(delta: float) -> float:
        e = _eng("evade")
        e.on_reset(wanted)
        r, _, _ = _foot(e, wanted_level=2, wanted_center_dist=30.0 + delta)
        return r

    assert run(+3.0) > run(0.0) > run(-3.0)


def test_aircraft_are_not_trained_yet_so_the_agent_bails_out() -> None:
    e = _eng()
    e.on_reset(CAR)
    term = False
    for i in range(60):
        r, term, _, info = e.evaluate({**CAR, "is_aircraft": True, "pos_x": float(i)})
        if term:
            break
    assert term and i == 39 and info["pending_abandon"] is True and r < -4.0
    assert e.consume_abandon_flag() is True


