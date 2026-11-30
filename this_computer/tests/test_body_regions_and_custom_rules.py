"""Different points for different body parts, and user-defined reward rules (custom_rewards.json)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from compute_brain.reward_engine import LocalRewardEngine

FOOT = {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_veh_dist": 15.0,
        "peds_hit": 0, "kills": 0, "hits_head": 0, "hits_neck": 0, "hits_torso": 0, "hits_arms": 0,
        "hits_legs": 0, "hits_other": 0}


def _eng(task: str = "free", obj: str = "balanced", **kw) -> LocalRewardEngine:
    e = LocalRewardEngine(grace_steps=0, step_dt=0.08, terminate_on_foot=False, objective=obj, **kw)
    e.set_task(task)
    e.on_reset(FOOT)
    return e


def _gain(task: str, obj: str, **hits) -> float:
    base = _eng(task, obj)
    hit = _eng(task, obj)
    r0, _, _, _ = base.evaluate({**FOOT, "pos_x": 3.0})
    r1, _, _, info = hit.evaluate({**FOOT, "pos_x": 3.0, **hits})
    return r1 - r0


def test_each_body_part_has_its_own_points() -> None:
    head = _gain("free", "balanced", hits_head=1)
    neck = _gain("free", "balanced", hits_neck=1)
    torso = _gain("free", "balanced", hits_torso=1)
    arm = _gain("free", "balanced", hits_arms=1)
    leg = _gain("free", "balanced", hits_legs=1)
    other = _gain("free", "balanced", hits_other=1)
    assert abs(head - 2.0) < 1e-6 and abs(neck - 1.5) < 1e-6 and abs(torso - 0.5) < 1e-6
    assert abs(arm - 0.3) < 1e-6 and abs(leg - 0.3) < 1e-6 and other == 0.0
    assert head > neck > torso > arm
    assert abs(_gain("free", "balanced", hits_head=3, hits_legs=2) - (3 * 2.0 + 2 * 0.3)) < 1e-6  # several at once


def test_body_part_points_only_in_fighting_modes() -> None:
    assert _gain("foot", "rogue", hits_head=1) > 1.9
    assert _gain("free", "calm", hits_head=1) == 0.0
    assert _gain("evade", "balanced", hits_head=1) == 0.0
    assert _gain("drive", "balanced", hits_head=1) == 0.0


def test_region_points_can_be_edited() -> None:
    class Gentle(LocalRewardEngine):
        HIT_REGION_POINTS = {"head": 0.0, "neck": 0.0, "torso": 5.0, "arms": 0.0, "legs": 0.0, "other": 0.0}

    e = Gentle(grace_steps=0, step_dt=0.08, terminate_on_foot=False)
    e.on_reset(FOOT)
    r0, *_ = e.evaluate({**FOOT, "pos_x": 3.0})
    e2 = Gentle(grace_steps=0, step_dt=0.08, terminate_on_foot=False)
    e2.on_reset(FOOT)
    r1, *_ = e2.evaluate({**FOOT, "pos_x": 3.0, "hits_torso": 2})
    assert abs((r1 - r0) - 10.0) < 1e-6


def test_custom_rules_delta_level_flag_filters_and_hot_reload(tmp_path: Path) -> None:
    f = tmp_path / "custom_rewards.json"
    f.write_text(json.dumps({"rules": [
        {"field": "x_money", "mode": "delta", "weight": 0.01, "max_per_step": 5},
        {"field": "x_cover", "mode": "flag", "weight": 0.2, "tasks": ["foot"]},
        {"field": "x_noise", "mode": "level", "weight": -0.5, "objectives": ["calm"]},
        {"field": "x_lives", "mode": "neg_delta", "weight": 10.0},
    ]}), encoding="utf-8")
    e = _eng("free", "balanced", custom_rules_file=f)
    base = {**FOOT, "pos_x": 3.0, "x_money": 100, "x_cover": True, "x_noise": 4.0, "x_lives": 3}
    r0, _, _, i0 = e.evaluate(base)  # first sight of a field: no delta reward
    assert i0["custom_reward"] == 0.0
    r1, _, _, i1 = e.evaluate({**base, "pos_x": 6.0, "x_money": 300, "x_lives": 2})
    # money +200 * 0.01 = 2.0 capped at 5 -> 2.0 ; lives dropped by 1 -> +10 ; cover flag only in the foot task; noise only calm
    assert abs(i1["custom_reward"] - 12.0) < 1e-6
    foot_task = _eng("foot", "balanced", custom_rules_file=f)
    foot_task.evaluate(base)
    _, _, _, i2 = foot_task.evaluate({**base, "pos_x": 6.0})
    assert abs(i2["custom_reward"] - 0.2) < 1e-6  # the cover flag now applies
    calm = _eng("free", "calm", custom_rules_file=f)
    calm.evaluate(base)
    _, _, _, i3 = calm.evaluate({**base, "pos_x": 6.0})
    assert abs(i3["custom_reward"] - (-2.0)) < 1e-6  # level rule: -0.5 * 4.0
    # hot reload: edit the file while running
    f.write_text(json.dumps({"rules": [{"field": "x_money", "mode": "delta", "weight": 1.0}]}), encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))
    e.evaluate({**base, "pos_x": 9.0, "x_money": 300})
    _, _, _, i4 = e.evaluate({**base, "pos_x": 12.0, "x_money": 310})
    assert abs(i4["custom_reward"] - 10.0) < 1e-6


def test_broken_rules_file_never_crashes_training(tmp_path: Path) -> None:
    f = tmp_path / "custom_rewards.json"
    f.write_text("{ this is not json", encoding="utf-8")
    e = _eng(custom_rules_file=f)
    r, _, _, info = e.evaluate({**FOOT, "pos_x": 3.0})
    assert info["custom_reward"] == 0.0
