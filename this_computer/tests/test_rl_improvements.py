"""Tests for the deterministic reward clock, capped switch bonus, vector obs and DrQ extractor."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces

from compute_brain.remote_gtav_env import VEC_OBS_DIM, build_vec_obs
from compute_brain.reward_engine import LocalRewardEngine
from compute_brain.rl_features import GTAFeaturesExtractor, random_shift

_BASE = {"in_vehicle": True, "veh_id": 1, "speed": 6.0, "on_road": True, "road_dist": 0.5,
         "engine_health": 1000.0, "body_health": 1000.0, "pos_x": 0.0, "pos_y": 0.0}


def test_clock_is_step_based_not_wall_clock() -> None:
    eng = LocalRewardEngine(grace_steps=0, step_dt=0.08)
    eng.on_reset(_BASE)
    for i in range(100):
        eng.evaluate({**_BASE, "pos_x": 8.0 * (i + 1)})
    assert abs(eng._now() - 8.0) < 1e-6  # 100 steps * 0.08s, regardless of real elapsed time


def test_on_foot_time_uses_sim_clock() -> None:
    eng = LocalRewardEngine(terminate_on_foot=False, step_dt=0.5)
    eng.on_reset({"in_vehicle": False, "pos_x": 0.0, "pos_y": 0.0})
    for _ in range(10):
        _, _, _, info = eng.evaluate({"in_vehicle": False, "pos_x": 0.0, "pos_y": 0.0})
    assert abs(info["on_foot_sec"] - 5.0) < 0.2


def test_switch_bonus_is_capped() -> None:
    def switch_reward(wait_mins: float) -> float:
        eng = LocalRewardEngine(grace_steps=0, step_dt=0.0, switch_unit_sec=60.0)
        eng.on_reset(_BASE)
        for i in range(12):
            eng.evaluate({**_BASE, "pos_x": 8.0 * (i + 1)})
        eng.advance_clock(wait_mins * 60.0)
        r, _, _, _ = eng.evaluate({**_BASE, "veh_id": 2, "pos_x": 200.0})
        return r

    assert switch_reward(40.0) <= switch_reward(16.0) + 1e-6  # waiting longer pays no more


def test_vec_obs_has_objective_and_is_bounded() -> None:
    v = build_vec_obs({"speed": 50.0, "heading_diff": -90.0, "on_road": True, "wanted_level": 3}, "rogue")
    assert v.shape == (VEC_OBS_DIM,) and v.dtype == np.float32
    assert v[10] == 1.0 and v[8] == 0.0 and v[9] == 0.0
    assert -2.0 <= v.min() and v.max() <= 2.0
    assert build_vec_obs(None, "balanced")[8] == 1.0


def test_random_shift_and_extractor_modes() -> None:
    x = torch.rand(3, 4, 84, 160)
    assert random_shift(x, 4).shape == x.shape
    space = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
    })
    ext = GTAFeaturesExtractor(space, features_dim=512, vec_features_dim=64, shift_pad=4)
    obs = {"image": x, "vec": torch.zeros(3, VEC_OBS_DIM)}
    ext.train()
    assert ext(obs).shape == (3, 576)
    ext.eval()
    assert torch.allclose(ext(obs), ext(obs))  # no augmentation noise when acting


def test_on_foot_budget_is_soft_until_limit_then_escalates() -> None:
    eng = LocalRewardEngine(terminate_on_foot=False, step_dt=1.0, on_foot_grace_sec=600.0, grace_steps=0)
    foot = {"in_vehicle": False, "pos_x": 0.0, "pos_y": 0.0}
    eng.on_reset(foot)
    r_early, _, _, _ = eng.evaluate(foot)
    for _ in range(300):  # 5 min on foot: inside the budget
        r_mid, _, _, _ = eng.evaluate(foot)
    for _ in range(400):  # ~11.7 min: overdue
        r_late, _, _, _ = eng.evaluate(foot)
    assert r_early > -0.1
    assert r_late < -0.15
    r_board, _, _, _ = eng.evaluate({**_BASE, "veh_id": 9, "pos_x": 5.0})
    assert r_board >= 15.0
