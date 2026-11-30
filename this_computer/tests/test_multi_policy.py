"""Split driving / on-foot specialists trained in a single session."""

from __future__ import annotations

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from compute_brain.multi_policy import MODES, evaluate_multi, route_mode, train_multi
from compute_brain.remote_gtav_env import VEC_OBS_DIM
from shared.rl_protocol import FRAME_HEIGHT, FRAME_WIDTH


class _FlipEnv(gym.Env):
    """Fake GTA: switches car<->foot every 10 steps, real episode end every 25 steps."""

    def __init__(self) -> None:
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (4, FRAME_HEIGHT, FRAME_WIDTH), np.uint8),
            "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.reward_scale = 1.0
        self.t = 0
        self.in_vehicle = True

    def _obs(self):
        return {"image": np.full((4, FRAME_HEIGHT, FRAME_WIDTH), self.t % 255, np.uint8),
                "vec": np.zeros(VEC_OBS_DIM, np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {"raw": {"in_vehicle": self.in_vehicle}}

    def step(self, action):
        self.t += 1
        if self.t % 10 == 0:
            self.in_vehicle = not self.in_vehicle
        term = self.t % 25 == 0
        return self._obs(), 1.0, term, False, {"raw": {"in_vehicle": self.in_vehicle}, "max_disp": 5.0}

    def release_controls(self):
        pass


def test_route_mode() -> None:
    assert route_mode({"in_vehicle": True}) == "driving"
    assert route_mode({"in_vehicle": False}) == "on_foot"
    assert route_mode(None, "on_foot") == "on_foot"


def test_both_specialists_train_save_resume_and_eval(tmp_path: Path) -> None:
    kw = dict(batch_size=4, device="cpu", buffer_size=64, gradient_steps=1, train_freq=1,
              learning_starts=8, save_every_steps=20, replay_every_steps=40)
    env = _FlipEnv()
    train_multi(env, tmp_path, total_timesteps=80, **kw)
    for m in MODES:
        assert (tmp_path / f"gtav_sac_{m}_latest.zip").exists()
        assert (tmp_path / f"replay_{m}" / "meta.json").exists()  # the on-disk replay buffer was flushed
    with (tmp_path / "gtav_sac_split_metrics.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 80
    assert {r["mode"] for r in rows} == {"driving", "on_foot"}
    assert any(r["mode_switched"] == "True" for r in rows)
    assert any(r["n_updates"] not in ("", "0") for r in rows)  # specialists actually trained

    train_multi(_FlipEnv(), tmp_path, total_timesteps=20, **kw)  # resume
    with (tmp_path / "gtav_sac_split_metrics.csv").open(encoding="utf-8", newline="") as fp:
        assert len(list(csv.DictReader(fp))) == 100

    summary = evaluate_multi(_FlipEnv(), tmp_path, episodes=2, device="cpu",
                             report_path=tmp_path / "rep.json")
    assert summary["episodes"] == 2 and 0.0 < summary["driving_step_share"] < 1.0
    assert (tmp_path / "rep.json").exists()


def test_resume_with_old_observation_layout_converts_instead_of_crashing(tmp_path: Path) -> None:
    from stable_baselines3 import SAC

    from compute_brain.multi_policy import _SpaceStubEnv, _new_sac

    old_obs = spaces.Dict({
        "image": spaces.Box(0, 255, (4, FRAME_HEIGHT, FRAME_WIDTH), np.uint8),
        "vec": spaces.Box(-2, 2, (12,), np.float32),
    })
    old_stub = _SpaceStubEnv(old_obs, spaces.Box(-1.0, 1.0, (3,), np.float32))
    for m in MODES:
        _new_sac(old_stub, "cpu", 64, 4, 4, 8).save(str(tmp_path / f"gtav_sac_{m}_latest.zip"))
    (tmp_path / "gtav_sac_split_metrics.csv").write_text("step,old_format\n1,2\n", encoding="utf-8")

    kw = dict(batch_size=4, device="cpu", buffer_size=64, gradient_steps=1, train_freq=1,
              learning_starts=8, save_every_steps=20, replay_every_steps=40)
    train_multi(_FlipEnv(), tmp_path, total_timesteps=40, **kw)  # used to raise "Observation spaces do not match"

    for m in MODES:
        assert list(tmp_path.glob(f"gtav_sac_{m}_latest.old_*.zip")), f"{m} old checkpoint not backed up"
        new = SAC.load(str(tmp_path / f"gtav_sac_{m}_latest.zip"), device="cpu")
        assert new.observation_space["vec"].shape == (VEC_OBS_DIM,)
    assert list(tmp_path.glob("gtav_sac_split_metrics.old_*.csv"))
