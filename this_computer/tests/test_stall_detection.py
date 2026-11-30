"""No-progress (stall) detection: wiggling against a wall must not count as moving."""

from __future__ import annotations

from compute_brain.reward_engine import LocalRewardEngine

FOOT = {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_veh_dist": 15.0,
        "peds_hit": 0, "kills": 0}
CAR = {"in_vehicle": True, "veh_id": 1, "speed": 3.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0,
       "engine_health": 1000.0, "body_health": 1000.0, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0}


def _eng() -> LocalRewardEngine:
    return LocalRewardEngine(grace_steps=0, step_dt=0.08, terminate_on_foot=False)


def test_wall_wiggle_on_foot_is_penalised_then_reset() -> None:
    e = _eng()
    e.on_reset(FOOT)
    rewards = []
    term = False
    info = {}
    for i in range(400):
        # +-0.5 m wiggle: displacement over 20 steps is ~1 m, which the OLD rule treated as progress (+0.10)
        r, term, _, info = e.evaluate({**FOOT, "pos_x": 0.5 * (-1) ** i})
        rewards.append(r)
        if term:
            break
    assert term and info["stuck"] is True
    assert i < 80 + 60 + 5  # one 6.4 s window, then 60 more stalled steps
    assert rewards[100] < -0.3  # penalised well before the reset
    assert rewards[-1] < -5.0  # reset step carries the extra -8


def test_killing_npcs_in_place_counts_as_progress() -> None:
    e = _eng()
    e.on_reset(FOOT)
    for i in range(400):
        k = i // 40
        _, term, _, info = e.evaluate({**FOOT, "pos_x": 0.3 * (-1) ** i, "peds_hit": k, "kills": k})
        assert not term, f"terminated at step {i}"
    assert info["stalled"] is False


def test_hiding_from_police_may_stand_still_but_chase_may_not() -> None:
    e = _eng()
    hide = {**FOOT, "wanted_level": 2, "stars_flashing": True}
    e.on_reset(hide)
    for _ in range(300):
        _, term, _, info = e.evaluate(hide)
        assert not term and not info["stalled"]
    e2 = _eng()
    chased = {**FOOT, "wanted_level": 2, "stars_flashing": False}  # stars on but police still see you
    e2.on_reset(chased)
    term2 = False
    for _ in range(300):
        _, term2, _, _ = e2.evaluate(chased)
        if term2:
            break
    assert term2


def test_moving_player_is_never_stalled() -> None:
    e = _eng()
    e.on_reset(FOOT)
    for i in range(300):
        _, term, _, info = e.evaluate({**FOOT, "pos_x": 3.0 * (i + 1)})
        assert not term and not info["stalled"]


def test_vehicle_rocking_in_place_is_stalled_too() -> None:
    e = _eng()
    e.on_reset(CAR)
    term = False
    for i in range(400):
        _, term, _, info = e.evaluate({**CAR, "pos_x": 0.6 * (-1) ** i})
        if term:
            break
    assert term and info["stuck"] is True and i < 200
