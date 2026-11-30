"""The scoring spec, number by number (points and seconds)."""

from __future__ import annotations

from compute_brain.reward_engine import LocalRewardEngine

CAR = {"in_vehicle": True, "veh_id": 1, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0,
       "engine_health": 1000.0, "body_health": 1000.0, "player_health": 200.0, "is_driveable": True,
       "peds_hit": 0, "kills": 0, "hit_events": 0}
FOOT = {"in_vehicle": False, "player_health": 200.0, "nearest_veh_dist": 40.0,
        "peds_hit": 0, "kills": 0, "hit_events": 0}


def _eng(task: str = "free", dt: float = 0.1, **kw) -> LocalRewardEngine:
    opts = dict(spec_scoring=True, agent_controls_exit=True, grace_steps=0, terminate_on_foot=False)
    opts.update(kw)
    e = LocalRewardEngine(step_dt=dt, **opts)
    e.driving_quality = False  # these tests check the exact spec numbers; the road / speed quality term has its own tests
    e.set_task(task)
    return e


def _foot(speed: float, i: int, dt: float, **kw):
    return {**FOOT, "ped_speed": speed, "speed": speed, "pos_x": speed * dt * i, "pos_y": 0.0, **kw}


def _veh(speed: float, i: int, dt: float, **kw):
    return {**CAR, "speed": speed, "pos_x": speed * dt * i, "pos_y": 0.0, **kw}


def _total(e: LocalRewardEngine, frames) -> float:
    return sum(e.evaluate(f)[0] for f in frames)


# ------------------------------------------------------------------ movement bursts (same for walking and driving)
def _burst_total(kind: str, run_sec: float) -> float:
    """Reward of one burst of movement followed by 1.5 s standing, movement part only."""
    dt = 0.1
    e = _eng("foot" if kind == "foot" else "free", dt)  # the foot task has no time cost on foot; free has none in a car
    mk = _foot if kind == "foot" else _veh
    start = mk(0.0, 0, dt)
    e.on_reset(start)
    n_run, n_stop = int(round(run_sec / dt)), 15
    frames = [mk(4.0, i, dt) for i in range(1, n_run + 1)]
    x_end = 4.0 * dt * n_run
    frames += [mk(0.0, 0, dt, pos_x=x_end, pos_y=0.0) for _ in range(n_stop)]
    total = _total(e, frames)
    if kind == "veh":
        total += 0.0 * n_stop  # (idle -1/s while standing is part of the vehicle total, removed below)
        total += max(0.0, n_stop * dt - e.SPEC_STOP_HOLD_SEC)  # the vehicle idle cost (-1/s) begins once the burst has ended
    return total


def test_stop_start_shuffling_is_punished_the_same_when_walking_and_driving() -> None:
    for kind in ("foot", "veh"):
        assert abs(_burst_total(kind, 1.0) - (-2.0)) < 0.5, kind  # a 1 s burst: -2
        assert abs(_burst_total(kind, 3.0) - (-3.0)) < 0.5, kind  # 2..5 s: -1 per second
        assert abs(_burst_total(kind, 4.5) - (-4.5)) < 0.5, kind


def test_continuous_movement_beyond_5_seconds_pays_one_point_per_extra_second() -> None:
    for kind in ("foot", "veh"):
        t5, t10, t20 = (_burst_total(kind, s) for s in (5.0, 10.0, 20.0))
        assert abs(t5 - (-5.0)) < 0.6, (kind, t5)  # the first 5 s cost -1 each
        assert abs(t10 - 0.0) < 0.8, (kind, t10)  # +1 for each of the 5 extra seconds -> back to 0
        assert abs(t20 - 10.0) < 1.0, (kind, t20)  # 15 extra seconds -> +10
        assert t20 > t10 > t5


# ------------------------------------------------------------------ on foot
def test_on_foot_costs_one_point_per_second() -> None:
    dt = 0.1
    e = _eng("free", dt)
    e.on_reset(_foot(0.0, 0, dt))
    total = _total(e, [_foot(0.0, 0, dt) for _ in range(55)])  # 5.5 s standing still (the engine resets the episode at ~6 s)
    assert abs(total - (-5.5)) < 0.5


def test_after_5_minutes_minus_100_then_minus_100_every_minute() -> None:
    dt = 1.0
    e = _eng("free", dt)
    e.on_reset(_foot(0.0, 0, dt))
    lumps, at = [], []
    for i in range(1, 400):
        _, _, _, info = e.evaluate(_foot(4.0, i, dt))
        if info.get("foot_lump"):
            lumps.append(info["foot_lump"])
            at.append(i)
    assert lumps == [100.0, 100.0] and abs(at[0] - 300) <= 1 and abs(at[1] - 360) <= 1
    # boarding a vehicle stops it
    e.evaluate(_veh(8.0, 400, dt))
    assert e._foot_lump_next == 300.0 and e.on_foot_sec == 0.0


def test_nobody_hit_for_30_seconds_costs_30_and_hitting_resets_the_clock() -> None:
    dt = 1.0
    e = _eng("free", dt)
    e.on_reset(_foot(0.0, 0, dt))
    spikes = []
    for i in range(1, 100):
        raw = _foot(4.0, i, dt)
        if i == 20:
            raw["hit_events"] = 1  # hit somebody at t=20 s
        r, _, _, info = e.evaluate(raw)
        if info.get("no_hit_penalty"):
            spikes.append(i)
    assert spikes and abs(spikes[0] - 50) <= 1  # 30 s after the hit, not after the start
    assert len(spikes) == 2  # and again 30 s later


def test_hitting_a_person_pays_30_and_the_hit_that_kills_pays_90() -> None:
    dt = 0.1

    def gain(**tele) -> float:
        a, b = _eng("free", dt), _eng("free", dt)
        for e in (a, b):
            e.on_reset(_foot(0.0, 0, dt))
        r0 = a.evaluate(_foot(4.0, 1, dt))[0]
        r1 = b.evaluate(_foot(4.0, 1, dt, **tele))[0]
        return r1 - r0

    assert abs(gain(hit_events=1, peds_hit=1) - 30.0) < 0.5
    assert abs(gain(hit_events=3, peds_hit=1) - 90.0) < 0.5  # three hits in one step
    assert abs(gain(hit_events=1, peds_hit=1, kills=1) - 90.0) < 0.5  # the killing blow: 90, not 120
    assert abs(gain(hit_events=2, peds_hit=1, kills=1) - 120.0) < 0.5  # one plain hit + one kill
    calm = _eng("free", dt, objective="calm")
    calm.on_reset(_foot(0.0, 0, dt))
    assert calm.evaluate(_foot(4.0, 1, dt, hit_events=1))[0] < -25.0  # calm: hurting people is wrong


def test_dying_costs_500_on_foot_and_in_a_burning_vehicle() -> None:
    dt = 0.1
    e = _eng("free", dt, terminate_on_foot=True)
    e.on_reset(_foot(0.0, 0, dt))
    r, term, _, _ = e.evaluate({**FOOT, "is_dead": True, "pos_x": 0.0, "pos_y": 0.0})
    assert term and r <= -500.0
    e2 = _eng("free", dt, terminate_on_foot=True)
    e2.on_reset(_veh(8.0, 0, dt))
    r2, term2, _, _ = e2.evaluate({**CAR, "is_dead": True, "engine_health": 0.0, "pos_x": 1.0, "pos_y": 0.0})
    assert term2 and r2 <= -500.0


# ------------------------------------------------------------------ vehicles
def test_standing_still_in_a_vehicle_costs_one_point_per_second() -> None:
    dt = 0.1
    e = _eng("free", dt)
    e.on_reset(_veh(0.0, 0, dt))
    total = _total(e, [_veh(0.0, 0, dt) for _ in range(30)])  # 3 s (a longer stand ends the episode with a reset)
    assert abs(total - (-3.0)) < 0.6


def test_every_hit_on_the_vehicle_costs_10_and_it_no_longer_ends_the_episode() -> None:
    dt = 0.1
    a, b = _eng("free", dt), _eng("free", dt)
    for e in (a, b):
        e.on_reset(_veh(8.0, 0, dt))
        e.evaluate(_veh(8.0, 1, dt))
    r0, _, _, _ = a.evaluate(_veh(8.0, 2, dt))
    r1, term, _, info = b.evaluate(_veh(8.0, 2, dt, crashed=True, body_health=800.0))
    assert not term and abs((r0 - r1) - (10.0 + 0.05 * 200.0 * 0.0)) < 3.0 and info["veh_crashes"] == 1
    assert r0 - r1 >= 9.5


def test_leaving_a_vehicle_minus_200_then_minus_100_at_2_5_min_zero_at_5_then_plus_one_per_second() -> None:
    def exit_reward(seconds_in_vehicle: float) -> float:
        dt = 1.0
        e = _eng("free", dt)
        e.on_reset(_veh(8.0, 0, dt))
        for i in range(1, int(seconds_in_vehicle)):
            e.evaluate(_veh(8.0, i, dt))
        _, _, _, info = e.evaluate(_foot(0.0, 0, dt, pos_x=0.0, pos_y=0.0))
        return info["exit_reward"]

    assert exit_reward(1) <= -198.0
    assert abs(exit_reward(150) - (-100.0)) < 2.0
    assert abs(exit_reward(300) - 0.0) < 2.0
    assert 99.0 <= exit_reward(401) <= 102.0  # 100 s beyond 5 minutes: +100
    assert exit_reward(1) < exit_reward(75) < exit_reward(150) < exit_reward(225) < exit_reward(300) < exit_reward(400)


def test_leaving_a_smoking_vehicle_pays_instead_of_costing() -> None:
    dt = 1.0
    e = _eng("free", dt)
    e.on_reset(_veh(8.0, 0, dt))
    for i in range(1, 4):
        e.evaluate(_veh(8.0, i, dt, engine_health=250.0))
    _, _, _, info = e.evaluate(_foot(0.0, 0, dt, pos_x=0.0, pos_y=0.0))
    assert info["exit_reward"] >= 100.0 and info["escaped_damaged_vehicle"] is True


def test_smoke_and_fire_cost_points_every_second() -> None:
    dt = 1.0

    def cost(**tele) -> float:
        e = _eng("free", dt)
        e.on_reset(_veh(8.0, 0, dt, **tele))
        e.evaluate(_veh(8.0, 1, dt, **tele))
        return -e.evaluate(_veh(8.0, 2, dt, **tele))[0]

    healthy, smoking, burning = cost(), cost(engine_health=250.0), cost(engine_health=-10.0, veh_on_fire=True)
    assert smoking - healthy >= 2.0 and burning - smoking >= 6.0


def test_legacy_rewards_are_still_available() -> None:
    e = LocalRewardEngine(grace_steps=0, step_dt=0.1, terminate_on_foot=False)  # spec_scoring defaults to False
    e.on_reset(_foot(0.0, 0, 0.1))
    r, _, _, info = e.evaluate(_foot(0.0, 0, 0.1))
    assert "spec" not in info and abs(r) < 0.1
