"""The whole final-build pipeline on a fake game: skill agents + human demonstrations + aux head + selector + distillation + play."""

from __future__ import annotations

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from compute_brain.multi_policy import evaluate_multi, train_multi
from compute_brain.remote_gtav_env import HIST_DIM, HIST_STEPS, VEC_BASE_DIM, VEC_OBS_DIM
from shared.activities import ActivityRegistry
from shared.rl_protocol import FRAME_HEIGHT, FRAME_WIDTH
from shared.telemetry_schema import TELE_DIM


class _FullEnv(gym.Env):
    """Full observation / action layout. Activity 4 ('shoot', its own agent) and activity 1 (driving, base agent) alternate;
    every 3rd step is a human demonstration, one of them flagged invalid (e.g. a cut-scene)."""

    def __init__(self) -> None:
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (4, FRAME_HEIGHT, FRAME_WIDTH), np.uint8),
            "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
            "tele": spaces.Box(-30, 30, (TELE_DIM,), np.float32),
            "hist": spaces.Box(-5, 5, (HIST_STEPS, HIST_DIM), np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.reward_scale = 1.0
        self.registry = ActivityRegistry()
        self._activity_id = 1
        self.t = 0
        self.selector = None

    def _obs(self):
        vec = np.zeros(VEC_OBS_DIM, np.float32)
        vec[VEC_BASE_DIM + self._activity_id] = 1.0
        vec[4] = 1.0 if self._activity_id == 1 else 0.0
        img = np.full((4, FRAME_HEIGHT, FRAME_WIDTH), 40 if self._activity_id == 1 else 200, np.uint8)
        return {"image": img, "vec": vec, "tele": np.full(TELE_DIM, 0.1, np.float32), "hist": np.zeros((HIST_STEPS, HIST_DIM), np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {"raw": {"in_vehicle": self._activity_id == 1}}

    def step(self, action):
        self.t += 1
        if self.t % 12 == 0:
            self._activity_id = 4 if self._activity_id == 1 else 1
        info = {"raw": {"in_vehicle": self._activity_id == 1}, "max_disp": 3.0, "activity_name": self.registry.get(self._activity_id).name,
                "hold_sec_done": 0.5, "unit_reward": 1.0}
        if self.t % 3 == 0:
            info.update({"human": True, "executed_action": np.full(6, 0.3, np.float32), "human_valid": self.t != 15,
                         "human_reason": "cut-scene" if self.t == 15 else ""})
        return self._obs(), 1.0, self.t % 40 == 0, False, info

    def release_controls(self):
        pass


def test_whole_pipeline_trains_skills_demos_selector_distillation_and_plays(tmp_path: Path) -> None:
    kw = dict(batch_size=8, device="cpu", buffer_size=120, gradient_steps=1, train_freq=1, learning_starts=10, save_every_steps=25,
              replay_every_steps=50, bc_weight=1.0, aux_weight=0.5, skill_buffer_size=100)
    train_multi(_FullEnv(), tmp_path, total_timesteps=130, **kw)
    # base agents + the skill agent of the "shoot practice" activity, each with its own on-disk replay buffer
    for name in ("driving", "on_foot", "shoot"):
        assert (tmp_path / f"gtav_sac_{name}_latest.zip").exists() or name == "on_foot", name
    assert (tmp_path / "gtav_sac_shoot_latest.zip").exists() and (tmp_path / "replay_shoot" / "meta.json").exists()
    assert (tmp_path / "aux_shoot.pt").exists()  # the auxiliary head is persisted
    # demonstrations: stored (the invalid one was skipped), per agent
    assert (tmp_path / "demos_shoot" / "act.npy").exists() or (tmp_path / "demos_driving" / "act.npy").exists()
    with (tmp_path / "gtav_sac_split_metrics.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 130 and {"shoot", "driving"} <= {r["agent_name"] for r in rows}
    assert any(r["aux_loss"] not in ("", "nan") for r in rows) and any(r["bc_loss"] not in ("", "nan") for r in rows)

    # resume keeps the skill agent (found on disk) and continues
    train_multi(_FullEnv(), tmp_path, total_timesteps=20, **kw)
    with (tmp_path / "gtav_sac_split_metrics.csv").open(encoding="utf-8", newline="") as fp:
        assert len(list(csv.DictReader(fp))) == 150

    # selector (two labelled activities were recorded) and distillation work on what training left behind
    from compute_brain.distill import distill
    from compute_brain.selector import train_selector

    sel = train_selector(tmp_path, device="cpu", epochs=8, batch=16)
    assert sel is not None and sel.exists()
    uni = distill(tmp_path, device="cpu", epochs=1, batch=16, max_per_teacher=60)
    assert uni is not None and uni.exists()
    # playing: with the agents, and with the unified model + selector
    env = _FullEnv()
    s1 = evaluate_multi(env, tmp_path, episodes=1, device="cpu")
    assert s1["episodes"] == 1
    s2 = evaluate_multi(_FullEnv(), tmp_path, episodes=1, device="cpu", unified=True, selector_path=sel)
    assert s2["episodes"] == 1
