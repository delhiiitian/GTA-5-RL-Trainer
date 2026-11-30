"""Equal pay for equal effort: driving and walking must not pull the agent towards one mode.
Leaving the car must never be an escape from a penalty, and driving on a road must never cost points."""

from __future__ import annotations

import statistics as st

from compute_brain.reward_engine import LocalRewardEngine

CAR = {"in_vehicle": True, "veh_id": 1, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0,
       "engine_health": 1000.0, "body_health": 1000.0, "player_health": 200.0, "peds_hit": 0, "kills": 0}
FOOT = {"in_vehicle": False, "player_health": 200.0, "nearest_veh_dist": 15.0, "peds_hit": 0, "kills": 0}
DT = 0.08
CAR_FULL = LocalRewardEngine.CAR_FULL_SPEED
FOOT_FULL = LocalRewardEngine.FOOT_FULL_SPEED


def _run(fn, steps: int, task: str = "free") -> list[float]:
    e = LocalRewardEngine(grace_steps=0, step_dt=DT, terminate_on_foot=False)
    e.set_task(task)
    e.on_reset(fn(0))
    out = []
    for i in range(1, steps + 1):
        r, term, _, _ = e.evaluate(fn(i))
        out.append(r)
        if term:
            break
    return out


def _drive(v: float, **kw):
    return lambda i: {**CAR, "speed": v, "pos_x": v * DT * i, "pos_y": 0.0, **kw}


def _walk(v: float, **kw):
    return lambda i: {**FOOT, "speed": v, "ped_speed": v, "pos_x": v * DT * i, "pos_y": 0.0, **kw}


def _per_second(rs: list[float]) -> float:
    return st.mean(rs) / DT


def test_same_effort_pays_the_same_on_foot_and_in_a_car() -> None:
    for pct in (25, 50, 100):
        foot = _per_second(_run(_walk(FOOT_FULL * pct / 100), 600))
        car = _per_second(_run(_drive(CAR_FULL * pct / 100), 600))
        assert foot > 0.3 and car > 0.3
        assert 0.8 < car / foot < 1.35, (pct, foot, car)  # no hidden preference for either mode


def test_more_effort_pays_more_in_both_modes_and_extra_speed_adds_nothing_big() -> None:
    foot = [_per_second(_run(_walk(v), 400)) for v in (1.5, 3.0, 6.0)]
    car = [_per_second(_run(_drive(v), 400)) for v in (3.75, 7.5, 15.0)]
    assert foot == sorted(foot) and car == sorted(car)
    # driving 25 m/s is not paid much more than a brisk 15 m/s (only the new-ground bonus keeps growing)
    assert _per_second(_run(_drive(25.0), 400)) < 1.4 * car[-1]


def test_driving_a_road_never_costs_points_in_either_lane_and_even_slowly() -> None:
    for v in (2.0, 3.0, 6.0, 10.0, 20.0):
        assert st.mean(_run(_drive(v), 300)) > 0.0, v  # was negative below ~14 km/h
    fwd = st.mean(_run(_drive(10.0), 200))
    opp = st.mean(_run(_drive(10.0, heading_diff=180.0), 200))
    assert abs(fwd - opp) < 1e-6 and opp > 0.0  # the opposite lane used to pay -3 per step


def test_reversing_is_not_paid_as_driving() -> None:
    back = _run(_drive(5.0, veh_fwd_speed=-5.0), 300)
    fwd = _run(_drive(5.0, veh_fwd_speed=5.0), 300)
    assert st.mean(back) < 0.5 * st.mean(fwd)


def test_penalties_are_the_same_scale_in_both_modes() -> None:
    stuck_car = _run(lambda i: {**CAR, "speed": 0.0, "pos_x": 0.0, "pos_y": 0.0}, 300)
    idle_foot = _run(lambda i: {**FOOT, "pos_x": 0.0, "pos_y": 0.0}, 300)
    assert st.mean(stuck_car) > -2.0  # stuck / stalled / camping penalties no longer stack
    ratio = _per_second(stuck_car) / _per_second(idle_foot)
    assert 0.5 < ratio < 2.5, ratio  # standing still costs about the same in a car and on foot: exiting is no escape


def test_red_light_queue_is_free_for_40_seconds_then_it_is_stalling() -> None:
    queue = lambda i: {**CAR, "speed": 0.0, "traffic_ahead_dist": 4.0, "pos_x": 0.0, "pos_y": 0.0}
    first_30s = _run(queue, 375)
    assert len(first_30s) == 375 and min(first_30s) > -0.01
    long_wait = _run(queue, 1200)
    assert len(long_wait) < 1200 and min(long_wait) < -1.0
    no_traffic = _run(lambda i: {**CAR, "speed": 0.0, "pos_x": 0.0, "pos_y": 0.0}, 375)
    assert len(no_traffic) < 375 and sum(no_traffic) < -20.0


def test_trainer_commanded_exit_is_not_punished_but_a_voluntary_early_exit_is() -> None:
    def exit_reward(task: str) -> float:
        e = LocalRewardEngine(grace_steps=0, step_dt=DT, terminate_on_foot=False)
        e.set_task(task)
        e.on_reset({**CAR, "speed": 5.0, "pos_x": 0.0, "pos_y": 0.0})
        e.evaluate({**CAR, "speed": 5.0, "pos_x": 1.0, "pos_y": 0.0})
        r, _, _, _ = e.evaluate({**FOOT, "pos_x": 1.5, "pos_y": 0.0})
        return r

    assert exit_reward("foot") > -2.0
    assert exit_reward("free") <= -20.0


def test_being_chased_pays_the_same_bonus_on_foot_and_in_a_car() -> None:
    def gain(fn_calm, fn_chase) -> float:
        return st.mean(_run(fn_chase, 200)) / st.mean(_run(fn_calm, 200))

    car = gain(_drive(10.0), _drive(10.0, wanted_level=2, stars_flashing=False))
    foot = gain(_walk(4.0), _walk(4.0, wanted_level=2, stars_flashing=False))
    # (the per-star wanted tax is the same in both modes and eats part of the +33%, so compare the two modes)
    assert abs(car - foot) < 0.15, (car, foot)
