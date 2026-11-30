"""Scoreboard (visible points) and the real-time (adaptive) game clock."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from compute_brain import reward_engine as re_mod
from compute_brain.reward_engine import LocalRewardEngine
from compute_brain.scoreboard import ScoreBoard

FOOT = {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_veh_dist": 15.0,
        "peds_hit": 0, "kills": 0}


def test_scoreboard_totals_best_task_split_and_persistence(tmp_path: Path) -> None:
    sb = ScoreBoard(tmp_path / "s.json", tmp_path / "s.txt", write_every_sec=0.1)
    for i in range(10):
        sb.on_step(2.0, {"task": "drive", "in_vehicle": True, "kills": 0}, dt=0.5)
    sb.end_episode()
    for i in range(5):
        sb.on_step(-1.0, {"task": "foot", "in_vehicle": False, "kills": i // 2, "cops_killed": i // 4}, dt=0.5)
    sb.on_step(0.0, {"task": "foot", "in_vehicle": False, "escaped_police": True, "kills": 2, "cops_killed": 1}, 0.5)
    sb.end_episode()
    snap = sb.snapshot()
    assert snap["total_points"] == 15.0 and snap["episodes"] == 2 and snap["steps"] == 16
    assert snap["best_episode_points"] == 20.0 and snap["best_episode_task"] == "drive"
    assert snap["last_episode_points"] == -5.0
    assert snap["points_by_task"] == {"drive": 20.0, "foot": -5.0}
    assert snap["points_by_mode"]["on_foot"] == -5.0
    assert snap["escapes"] == 1 and snap["kills"] == 2 and snap["cops_killed"] == 1
    assert abs(snap["play_sec"] - 8.0) < 1e-6
    text = (tmp_path / "s.txt").read_text(encoding="utf-8")
    assert "Total points" in text and "+15.0" in text and "Best episode" in text
    # totals survive a restart
    again = ScoreBoard(tmp_path / "s.json", tmp_path / "s.txt")
    assert again.total_points == 15.0 and again.episodes == 2
    assert json.loads((tmp_path / "s.json").read_text())["total_points"] == 15.0
    assert ScoreBoard(tmp_path / "s.json", resume=False).total_points == 0.0


def test_env_reports_unscaled_points(monkeypatch) -> None:
    from compute_brain.remote_gtav_env import RemoteGTAVEnv
    from shared.rl_protocol import RLObservation

    def fake_rpc(self, action):
        return RLObservation(frame=np.zeros((84, 160), np.uint8), reward=0.0, terminated=False, truncated=False,
                             info={"raw": {"in_vehicle": True, "speed": 10.0, "on_road": True, "road_dist": 0.5,
                                           "engine_health": 1000.0, "body_health": 1000.0,
                                           "pos_x": 0.0, "pos_y": 0.0}})

    monkeypatch.setattr(RemoteGTAVEnv, "_rpc", fake_rpc)
    env = RemoteGTAVEnv(reward_scale=0.1, reward_engine=LocalRewardEngine(step_dt=0.08))
    env.reset()
    total = 0.0
    for i in range(5):
        _, r_scaled, *_, info = env.step(np.zeros(4, np.float32))
        total += info["reward_raw"]
        assert abs(r_scaled - info["reward_raw"] * 0.1) < 1e-6  # learner sees x0.1, the scoreboard raw points
    assert abs(info["points_total"] - round(total, 1)) < 0.11
    assert env.scoreboard.steps == 5
    env.reset()
    assert env.scoreboard.episodes == 1 and env.scoreboard.episode_points == 0.0


class _FakeTime:
    def __init__(self, step: float) -> None:
        self.t = 1000.0
        self.step = step

    def monotonic(self) -> float:
        self.t += self.step
        return self.t


def test_adaptive_clock_follows_real_step_rate(monkeypatch) -> None:
    fake = _FakeTime(0.2)  # a slow 5 steps/s run: a fixed 0.08 s/step clock would be 2.5x too short
    monkeypatch.setattr(re_mod, "time", fake)
    e = LocalRewardEngine(grace_steps=0)
    e.on_reset(FOOT)
    for i in range(150):
        e.evaluate({**FOOT, "pos_x": 3.0 * (i + 1)})
    real_seconds = 150 * 0.2
    assert 0.8 * real_seconds < e._now() < 1.05 * real_seconds


def test_lag_spike_or_save_pause_counts_at_most_one_second(monkeypatch) -> None:
    fake = _FakeTime(0.1)
    monkeypatch.setattr(re_mod, "time", fake)
    e = LocalRewardEngine(grace_steps=0)
    e.on_reset(FOOT)
    for i in range(20):
        e.evaluate({**FOOT, "pos_x": 3.0 * (i + 1)})
    before = e._now()
    fake.t += 120.0  # two-minute checkpoint save / network stall
    e.evaluate({**FOOT, "pos_x": 100.0})
    assert e._now() - before < 1.0


def test_stall_window_is_five_real_seconds_even_at_slow_fps(monkeypatch) -> None:
    fake = _FakeTime(0.17)  # about 6 steps/s
    monkeypatch.setattr(re_mod, "time", fake)
    e = LocalRewardEngine(grace_steps=0, terminate_on_foot=False)
    e.on_reset(FOOT)
    first_stall_t = None
    term_t = None
    t0 = fake.t
    for i in range(400):
        # tiny steps back and forth against a wall (+-0.4 m)
        r, term, _, info = e.evaluate({**FOOT, "pos_x": 0.4 * (-1) ** i})
        if info["stalled"] and first_stall_t is None:
            first_stall_t = fake.t - t0
            assert r < -0.9  # heavy from the first stalled step
        if term:
            term_t = fake.t - t0
            break
    assert first_stall_t is not None and 4.0 <= first_stall_t <= 8.0
    assert term_t is not None and term_t <= 20.0
