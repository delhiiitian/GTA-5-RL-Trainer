"""ScriptHookV driving values in the reward: road position, lane, speed, off-road by playstyle."""

from __future__ import annotations

from compute_brain.reward_engine import LocalRewardEngine

CAR = {"in_vehicle": True, "veh_id": 1, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0, "engine_health": 1000.0,
       "body_health": 1000.0, "player_health": 200.0, "is_driveable": True, "peds_hit": 0, "kills": 0, "hit_events": 0}


def _q(objective: str, speed: float, **kw) -> float:
    e = LocalRewardEngine(step_dt=0.5, spec_scoring=True, agent_controls_exit=True, grace_steps=0, terminate_on_foot=False, objective=objective)
    e.set_task("free")
    e.on_reset({**CAR, "speed": speed, "pos_x": 0.0, "pos_y": 0.0, **kw})
    info = {}
    for i in range(1, 3):
        info = e.evaluate({**CAR, "speed": speed, "pos_x": speed * 0.5 * i, "pos_y": 0.0, **kw})[3]
    return info["drive_quality"]


def test_centred_fast_driving_pays_most_and_slow_or_off_road_pays_less() -> None:
    best = _q("calm", 15.0)
    assert best > 0.95  # on the road centre, aligned, at full speed: +1 per second
    assert _q("calm", 8.0) < best and _q("calm", 8.0) > 0.0  # slower pays less, still positive
    assert _q("calm", 1.0) < 0.5 * best  # crawling: the speed part is negative (and the movement rules charge idle time on top)
    assert _q("calm", 0.0) < _q("calm", 1.0)  # standing is the worst
    assert _q("calm", 15.0, road_dist=4.0) < best  # drifting from the road centre pays less ...
    assert _q("calm", 15.0, road_dist=3.0) > _q("calm", 15.0, road_dist=5.0)  # ... the further the less
    assert _q("calm", 15.0, heading_diff=90.0) < best  # driving sideways across the road pays less
    assert _q("calm", 15.0, heading_diff=180.0) > 0.95  # the other lane direction is fine


def test_off_road_costs_by_playstyle_and_rogue_may_play_off_road() -> None:
    calm = _q("calm", 15.0, on_road=False, road_dist=20.0)
    balanced = _q("balanced", 15.0, on_road=False, road_dist=20.0)
    rogue = _q("rogue", 15.0, on_road=False, road_dist=20.0)
    assert calm < balanced < rogue  # calm hates it, balanced dislikes it, rogue does not care
    assert rogue > 0.4 and calm < 0.1  # fast off road is still good in rogue, not in calm
    assert _q("rogue", 22.0, on_road=False, road_dist=20.0) > 0.95  # rogue is all about speed
    assert _q("rogue", 22.0) > _q("rogue", 10.0)


def test_red_lights_and_police_hiding_are_exempt_and_the_unit_reward_counts_seconds() -> None:
    assert _q("calm", 0.0, on_road=True, traffic_ahead_dist=4.0) == 0.0  # queued behind a car: not punished
    e = LocalRewardEngine(step_dt=0.5, spec_scoring=True, agent_controls_exit=True, grace_steps=0, terminate_on_foot=False, objective="calm")
    e.set_task("free")
    e.on_reset({**CAR, "speed": 15.0, "pos_x": 0.0, "pos_y": 0.0})
    units = [e.evaluate({**CAR, "speed": 15.0, "pos_x": 7.5 * i, "pos_y": 0.0})[3]["unit_reward"] for i in range(1, 41)]
    assert sum(units[20:]) > 9.0  # 10 s of good driving after the first seconds: about +1 (road/speed) +1 (streak) per second
    off = LocalRewardEngine(step_dt=0.5, spec_scoring=True, agent_controls_exit=True, grace_steps=0, terminate_on_foot=False, objective="calm")
    off.set_task("free")
    far = {**CAR, "on_road": False, "road_dist": 30.0, "speed": 15.0}
    off.on_reset({**far, "pos_x": 0.0, "pos_y": 0.0})
    off_units = [off.evaluate({**far, "pos_x": 7.5 * i, "pos_y": 0.0})[3]["unit_reward"] for i in range(1, 41)]
    assert sum(off_units[20:]) < sum(units[20:]) - 5.0  # driving across a field in calm mode is clearly worse
