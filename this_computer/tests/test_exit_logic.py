"""Foot <-> vehicle incentives: linear on-foot punishment, decaying exit penalty, escape bonus, damage and smoke."""

from __future__ import annotations

import numpy as np

from compute_brain.reward_engine import LocalRewardEngine
from compute_brain.remote_gtav_env import VEC_OBS_DIM, RemoteGTAVEnv, build_vec_obs

CAR = {"in_vehicle": True, "veh_id": 1, "speed": 8.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0,
       "engine_health": 1000.0, "body_health": 1000.0, "player_health": 200.0, "peds_hit": 0, "kills": 0}
FOOT = {"in_vehicle": False, "player_health": 200.0, "nearest_veh_dist": 40.0, "peds_hit": 0, "kills": 0}


def _eng(task: str = "free", dt: float = 0.5, **kw) -> LocalRewardEngine:
    opts = {"grace_steps": 0, "terminate_on_foot": False, **kw}
    e = LocalRewardEngine(step_dt=dt, **opts)
    e.set_task(task)
    return e


# ------------------------------------------------------------------ on foot: linear punishment after 5 minutes
def _foot_penalty_after(seconds_on_foot: float) -> float:
    """Penalty (points/step) the free task charges vs the foot task (no budget) for identical walking."""
    dt = 1.0
    a, b = _eng("free", dt), _eng("foot", dt)
    for e in (a, b):
        e.on_reset({**FOOT, "pos_x": 0.0, "pos_y": 0.0})
    ra = rb = 0.0
    for i in range(1, int(seconds_on_foot) + 1):
        ra, _, _, _ = a.evaluate({**FOOT, "pos_x": 4.0 * i, "pos_y": 0.0})
        rb, _, _, _ = b.evaluate({**FOOT, "pos_x": 4.0 * i, "pos_y": 0.0})
    return rb - ra


def test_on_foot_is_free_for_5_minutes_then_punished_linearly() -> None:
    assert _foot_penalty_after(280) < 0.05  # inside the 5 minute budget: only the tiny time cost
    p_150 = _foot_penalty_after(450)  # 150 s over
    p_300 = _foot_penalty_after(600)  # 300 s over
    p_600 = _foot_penalty_after(900)  # 600 s over
    assert 0.2 < p_150 < 0.32 and 0.45 < p_300 < 0.6  # about 0.5 per step after 5 more minutes
    assert abs((p_300 - 0.01) - 2 * (p_150 - 0.01)) < 0.03  # linear: double the time over, double the punishment
    assert abs((p_600 - 0.01) - 4 * (p_150 - 0.01)) < 0.08
    assert _foot_penalty_after(3000) <= 3.01  # capped


def test_boarding_a_vehicle_stops_the_on_foot_punishment() -> None:
    e = _eng("free", 1.0)
    e.on_reset({**FOOT, "pos_x": 0.0, "pos_y": 0.0})
    for i in range(1, 451):
        e.evaluate({**FOOT, "pos_x": 4.0 * i, "pos_y": 0.0})
    assert e.on_foot_sec > 400
    e.evaluate({**CAR, "pos_x": 2000.0, "pos_y": 0.0})
    assert e.on_foot_sec == 0.0
    assert _foot_penalty_after(100) < 0.05


# ------------------------------------------------------------------ leaving a healthy vehicle
def _exit_penalty(seconds_in_car: float, task: str = "free") -> float:
    dt = 0.5
    e, ref = _eng(task, dt), _eng("foot", dt)  # the foot task never charges an exit: it is the zero line
    for x in (e, ref):
        x.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
    n = max(1, int(seconds_in_car / dt))
    for i in range(1, n + 1):
        e.evaluate({**CAR, "pos_x": 4.0 * i, "pos_y": 0.0})
        ref.evaluate({**CAR, "pos_x": 4.0 * i, "pos_y": 0.0})
    r, _, _, info = e.evaluate({**FOOT, "pos_x": 4.0 * n, "pos_y": 0.0})
    r0, _, _, _ = ref.evaluate({**FOOT, "pos_x": 4.0 * n, "pos_y": 0.0})
    return r0 - r


def test_leaving_a_healthy_car_is_punished_less_the_longer_the_player_stayed() -> None:
    instant, mid, late, never = _exit_penalty(1), _exit_penalty(90), _exit_penalty(170), _exit_penalty(240)
    assert instant > 22.0  # heavy right after boarding
    assert 11.0 < mid < 14.0  # half way: about half
    assert late < 3.0
    assert never < 0.5
    assert instant > mid > late > never


# ------------------------------------------------------------------ leaving a smoking vehicle
def _exit_reward_from_damaged(engine_health: float, body_health: float = 1000.0) -> float:
    dt = 0.5
    e, ref = _eng("free", dt, agent_controls_exit=True), _eng("foot", dt, agent_controls_exit=True)
    for x in (e, ref):
        x.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
    for i in range(1, 6):
        d = {**CAR, "pos_x": 4.0 * i, "pos_y": 0.0, "engine_health": engine_health, "body_health": body_health}
        e.evaluate(d)
        ref.evaluate(d)
    r, _, _, info = e.evaluate({**FOOT, "pos_x": 24.0, "pos_y": 0.0})
    r0, _, _, _ = ref.evaluate({**FOOT, "pos_x": 24.0, "pos_y": 0.0})
    assert info.get("escaped_damaged_vehicle") is True
    return r - r0


def test_climbing_out_of_a_smoking_vehicle_is_rewarded_more_the_worse_it_is() -> None:
    ok, bad, awful = _exit_reward_from_damaged(380), _exit_reward_from_damaged(200), _exit_reward_from_damaged(40)
    assert 10.0 <= ok < bad < awful <= 25.0
    assert abs(_exit_reward_from_damaged(900, body_health=150.0) - _exit_reward_from_damaged(150.0)) < 1e-6  # body counts too


# ------------------------------------------------------------------ damage, smoke, fire, death
def _veh_step(e: LocalRewardEngine, i: int, **tele):
    return e.evaluate({**CAR, "pos_x": 4.0 * i, "pos_y": 0.0, **tele})


def test_hits_cost_points_in_proportion_and_do_not_end_the_episode() -> None:
    e = _eng("free", 0.5, agent_controls_exit=True, grace_steps=0)
    e.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
    base, term0, _, _ = _veh_step(e, 1)
    small, term1, _, i1 = _veh_step(e, 2, body_health=950.0, crashed=True)
    big, term2, _, i2 = _veh_step(e, 3, body_health=700.0, engine_health=800.0, crashed=True)
    assert not (term0 or term1 or term2)
    assert base - small > 3.0 and base - big > base - small + 8.0  # more damage, more punishment
    assert i2["veh_crashes"] == 2 and i2["veh_punishment"] > i1["veh_punishment"] > 0.0


def test_legacy_mode_still_ends_the_episode_on_a_crash() -> None:
    e = _eng("free", 0.5, grace_steps=0)  # agent_controls_exit defaults to False
    e.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
    _, term, _, _ = _veh_step(e, 1, body_health=700.0, crashed=True)
    assert term is True


def test_smoke_costs_every_step_more_as_the_car_gets_worse_and_fire_costs_most() -> None:
    def step_cost(**tele) -> float:
        e = _eng("free", 0.5, agent_controls_exit=True, grace_steps=0)
        e.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0, **tele})
        e.evaluate({**CAR, "pos_x": 4.0, "pos_y": 0.0, **tele})
        r, term, _, info = e.evaluate({**CAR, "pos_x": 8.0, "pos_y": 0.0, **tele})
        assert not term  # a wrecked car no longer resets the game: the agent has to climb out
        assert info["pending_abandon"] is False
        return -r

    healthy = step_cost()
    thin_smoke = step_cost(engine_health=350.0)
    heavy_smoke = step_cost(engine_health=100.0)
    burning = step_cost(engine_health=-50.0, veh_on_fire=True)
    assert thin_smoke - healthy >= 0.5 and heavy_smoke - thin_smoke >= 1.0 and burning - heavy_smoke >= 2.5


def test_death_is_punished_hard() -> None:
    e = _eng("free", 0.5, agent_controls_exit=True, terminate_on_foot=True)
    e.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
    r, term, _, _ = e.evaluate({**CAR, "pos_x": 4.0, "pos_y": 0.0, "is_dead": True, "engine_health": 0.0})
    assert term and r <= -50.0


def test_switching_away_from_a_damaged_car_is_not_frequent_switching() -> None:
    def total(damaged: bool) -> float:
        e = _eng("free", 5.0, agent_controls_exit=True, grace_steps=0)
        e.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
        for i in range(1, 8):
            hp = 1000.0 - (60.0 * i if damaged else 0.0)
            e.evaluate({**CAR, "pos_x": 4.0 * i, "pos_y": 0.0, "engine_health": hp, "body_health": hp})
        r, _, _, _ = e.evaluate({**CAR, "veh_id": 2, "pos_x": 40.0, "pos_y": 0.0})
        return r

    assert total(damaged=False) < -10.0  # swapping a healthy car after about a minute: the old frequent-switch penalty
    assert total(damaged=True) > total(damaged=False) + 10.0


# ------------------------------------------------------------------ what the agent can see
def test_observation_shows_damage_smoke_crashes_exit_cost_and_foot_time() -> None:
    e = _eng("free", 0.5, agent_controls_exit=True, grace_steps=0)
    e.on_reset({**CAR, "pos_x": 0.0, "pos_y": 0.0})
    raw = {**CAR, "pos_x": 4.0, "pos_y": 0.0}
    e.evaluate(raw)
    s0 = e.obs_signals(raw)
    assert s0["veh_damage"] == 0.0 and s0["smoke"] == 0.0 and s0["crashes"] == 0.0 and s0["exit_cost"] > 0.95
    hurt = {**CAR, "pos_x": 8.0, "pos_y": 0.0, "engine_health": 250.0, "body_health": 600.0, "crashed": True}
    e.evaluate(hurt)
    s1 = e.obs_signals(hurt)
    assert abs(s1["veh_damage"] - 0.75) < 1e-6 and 0.3 < s1["smoke"] < 0.4 and s1["crashes"] == 0.2
    assert s1["exit_cost"] < s0["exit_cost"]
    v = build_vec_obs(hurt, "balanced", "free", 0.0, s1)
    assert v.shape == (VEC_OBS_DIM,) == (67,) and v[24] == s1["veh_damage"] and v[25] == s1["smoke"]
    assert v[26] == 0.2 and v[27] == s1["exit_cost"]
    foot_raw = {**FOOT, "pos_x": 9.0, "pos_y": 0.0}
    e.evaluate(foot_raw)
    assert e.obs_signals(foot_raw)["foot_time"] >= 0.0 and e.obs_signals(foot_raw)["veh_damage"] == 0.0


# ------------------------------------------------------------------ the exit action in the environment
def _env_with(raw_state: dict, task: str = "free"):
    from compute_brain.tasks import TaskManager
    from shared.rl_protocol import RLObservation

    sent = []

    def fake_rpc(self, action, reconnect=True):
        sent.append(action)
        return RLObservation(frame=np.zeros((84, 160), np.uint8), reward=0.0, terminated=False, truncated=False,
                             info={"raw": dict(raw_state["raw"])})

    return sent, fake_rpc, TaskManager(task)


def test_exit_needs_a_few_steps_in_a_row_has_a_cooldown_and_only_works_in_a_vehicle(monkeypatch) -> None:
    state = {"raw": {**CAR, "pos_x": 0.0, "pos_y": 0.0}}
    sent, fake_rpc, tm = _env_with(state)
    monkeypatch.setattr(RemoteGTAVEnv, "_rpc", fake_rpc)
    env = RemoteGTAVEnv(task_manager=tm, reward_engine=LocalRewardEngine(step_dt=0.08, agent_controls_exit=True))
    env.reset()
    sent.clear()
    yes = np.array([0, 0.5, -1, -1, 1.0], np.float32)
    no = np.array([0, 0.5, -1, -1, -1.0], np.float32)
    for a in (yes, yes, no, yes, yes):  # a broken streak: never reaches 3 in a row
        env.step(a)
    assert not any(x.exit_vehicle for x in sent)
    sent.clear()
    env._exit_hold = 0
    for a in (yes, yes, yes, yes, yes, yes):
        env.step(a)
    assert [x.exit_vehicle for x in sent] == [False, False, True, False, False, False]  # fires once, then cools down
    state["raw"] = {**FOOT, "pos_x": 0.0, "pos_y": 0.0}  # now on foot: the output is ignored
    env._exit_cooldown = 0
    env.step(yes)
    sent.clear()
    for _ in range(5):
        env.step(yes)
    assert not any(x.exit_vehicle for x in sent)


def test_drive_task_only_lets_the_agent_out_of_a_car_that_is_in_trouble(monkeypatch) -> None:
    state = {"raw": {**CAR, "pos_x": 0.0, "pos_y": 0.0}}
    sent, fake_rpc, tm = _env_with(state, "drive")
    monkeypatch.setattr(RemoteGTAVEnv, "_rpc", fake_rpc)
    env = RemoteGTAVEnv(task_manager=tm, reward_engine=LocalRewardEngine(step_dt=0.08, agent_controls_exit=True))
    env.reset()
    yes = np.array([0, 0.5, -1, -1, 1.0], np.float32)
    sent.clear()
    for _ in range(6):
        env.step(yes)
    assert not any(x.exit_vehicle for x in sent)  # healthy car, drive task: stay in
    state["raw"] = {**CAR, "pos_x": 0.0, "pos_y": 0.0, "engine_health": 200.0}
    env.step(yes)
    sent.clear()
    for _ in range(4):
        env.step(yes)
    assert any(x.exit_vehicle for x in sent)  # smoking: the exit is allowed
