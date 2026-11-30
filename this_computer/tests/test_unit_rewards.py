"""Unit rewards: every component is +1 / -1 (per event, or per second for rates), whatever its size in points."""

from __future__ import annotations

from compute_brain.reward_engine import LocalRewardEngine

FOOT = {"in_vehicle": False, "player_health": 200.0, "nearest_veh_dist": 40.0, "peds_hit": 0, "kills": 0, "hit_events": 0}
CAR = {"in_vehicle": True, "veh_id": 1, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0, "engine_health": 1000.0,
       "body_health": 1000.0, "player_health": 200.0, "is_driveable": True, "peds_hit": 0, "kills": 0, "hit_events": 0}


def _eng(dt: float = 0.5) -> LocalRewardEngine:
    e = LocalRewardEngine(step_dt=dt, spec_scoring=True, agent_controls_exit=True, grace_steps=0, terminate_on_foot=False)
    e.driving_quality = False  # exact spec numbers here
    e.set_task("free")
    return e


def _foot(i: int, dt: float, speed: float = 4.0, **kw):
    return {**FOOT, "ped_speed": speed, "speed": speed, "pos_x": speed * dt * i, "pos_y": 0.0, **kw}


def test_a_kill_a_hit_and_one_second_of_movement_are_worth_the_same_unit() -> None:
    dt = 0.5
    base = _eng(dt); base.on_reset(_foot(0, dt)); _, _, _, i0 = base.evaluate(_foot(1, dt))
    hit = _eng(dt); hit.on_reset(_foot(0, dt)); _, _, _, i1 = hit.evaluate(_foot(1, dt, hit_events=1, peds_hit=1))
    kill = _eng(dt); kill.on_reset(_foot(0, dt)); _, _, _, i2 = kill.evaluate(_foot(1, dt, hit_events=1, peds_hit=1, kills=1))
    assert abs((i1["unit_reward"] - i0["unit_reward"]) - 1.0) < 1e-6  # a hit adds exactly +1 (30 points before)
    assert abs((i2["unit_reward"] - i1["unit_reward"])) < 1e-6  # a kill is also +1, not +3 or +90
    assert abs(i1["unit_reward"]) <= 3.0


def test_rates_count_one_per_second_and_death_is_minus_one() -> None:
    dt = 0.5
    e = _eng(dt)
    e.on_reset(_foot(0, dt, speed=0.0))
    total = sum(e.evaluate(_foot(0, dt, speed=0.0, pos_x=0.0))[3].get("unit_reward", 0.0) for _ in range(4))  # 2 s standing on foot
    assert abs(total - (-2.0)) < 0.6
    d = _eng(dt)
    d.on_reset(_foot(0, dt))
    r, term, _, info = d.evaluate({**FOOT, "is_dead": True, "pos_x": 0.0, "pos_y": 0.0})
    assert term and r <= -500.0 and info["unit_reward"] == -1.0  # points stay for the log, the training reward is -1


def test_driving_streak_is_plus_one_per_second_after_5_seconds() -> None:
    dt = 0.5
    e = _eng(dt)
    f = lambda i: {**CAR, "speed": 16.0, "pos_x": 16.0 * dt * i, "pos_y": 0.0}
    e.on_reset(f(0))
    total = 0.0
    for i in range(1, 41):  # 20 s
        total += e.evaluate(f(i))[3]["unit_reward"]
    assert 8.0 < total < 12.0  # -5 for the first 5 s, +15 for the next 15 s
