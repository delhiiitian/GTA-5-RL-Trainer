"""Stale model files are deleted automatically; current ones never are."""

from __future__ import annotations

import os
import time
from pathlib import Path

from compute_brain.cleanup import cleanup_checkpoints


def _make(d: Path, name: str, size: int = 1000, age_sec: float = 3600.0 * 5) -> Path:
    p = d / name
    p.write_bytes(b"x" * size)
    t = time.time() - age_sec
    os.utime(p, (t, t))
    return p


def _populate(d: Path) -> None:
    # periodic checkpoints, oldest first
    for i, steps in enumerate((2507, 5051, 7637, 11497, 13997)):
        _make(d, f"gtav_sac_v2_{steps}_steps.zip", age_sec=50000 - i * 1000)
    # converted-agent backups: 4 for driving, 2 for on_foot
    for i, stamp in enumerate(("20261127_010101", "20261127_020202", "20261127_030303", "20261127_040404")):
        _make(d, f"gtav_sac_driving_latest.old_{stamp}.zip", age_sec=40000 - i * 1000)
        _make(d, f"gtav_sac_driving_replay.old_{stamp}.pkl", size=5000, age_sec=40000 - i * 1000)
    for i, stamp in enumerate(("20261127_010101", "20261127_030303")):
        _make(d, f"gtav_sac_on_foot_latest.old_{stamp}.zip", age_sec=39000 - i * 1000)
    for i, stamp in enumerate(("20261127_010101", "20261127_020202", "20261127_030303", "20261127_040404", "20261127_050505")):
        _make(d, f"gtav_sac_split_metrics.old_{stamp}.csv", age_sec=30000 - i * 1000)
    # the legacy single-policy replay buffer is older than the split agents
    _make(d, "gtav_sac_v2_replay.pkl", size=9000, age_sec=60000)
    # CURRENT files: must never be touched
    for name in ("gtav_sac_driving_latest.zip", "gtav_sac_on_foot_latest.zip", "gtav_sac_driving_replay.pkl",
                 "gtav_sac_on_foot_replay.pkl", "gtav_sac_v2_latest.zip", "gtav_sac_split_metrics.csv",
                 "scoreboard.json", "scoreboard.txt", "objective.json", "task.json", "custom_rewards.json", "last_raw.json"):
        _make(d, name, age_sec=3600.0)


def test_keeps_the_newest_few_deletes_the_rest_and_never_touches_current_files(tmp_path: Path) -> None:
    _populate(tmp_path)
    res = cleanup_checkpoints(tmp_path, keep=3, verbose=False)
    left = {p.name for p in tmp_path.iterdir()}
    # periodic checkpoints: newest 3 of 5
    assert {n for n in left if n.endswith("_steps.zip")} == {
        "gtav_sac_v2_7637_steps.zip", "gtav_sac_v2_11497_steps.zip", "gtav_sac_v2_13997_steps.zip"}
    # converted-agent saves: newest 3 per agent (driving had 4, on_foot had 2)
    assert len([n for n in left if n.startswith("gtav_sac_driving_latest.old_")]) == 3
    assert "gtav_sac_driving_latest.old_20261127_010101.zip" not in left
    assert len([n for n in left if n.startswith("gtav_sac_on_foot_latest.old_")]) == 2
    # unusable old replay buffers: all gone
    assert not [n for n in left if ".old_" in n and n.endswith(".pkl")]
    # old metrics logs: newest 3 of 5
    assert len([n for n in left if "metrics.old_" in n]) == 3
    # unused single-policy replay buffer is gone because newer split agents exist
    assert "gtav_sac_v2_replay.pkl" not in left
    # nothing current was deleted
    for name in ("gtav_sac_driving_latest.zip", "gtav_sac_on_foot_latest.zip", "gtav_sac_driving_replay.pkl",
                 "gtav_sac_on_foot_replay.pkl", "gtav_sac_v2_latest.zip", "gtav_sac_split_metrics.csv",
                 "scoreboard.json", "objective.json", "task.json", "custom_rewards.json", "last_raw.json"):
        assert name in left, name
    assert res["freed_bytes"] > 0 and res["errors"] == []


def test_dry_run_deletes_nothing(tmp_path: Path) -> None:
    _populate(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    res = cleanup_checkpoints(tmp_path, keep=2, dry_run=True, verbose=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == before and res["deleted"]


def test_protected_files_and_files_being_written_are_left_alone(tmp_path: Path) -> None:
    _populate(tmp_path)
    keep_me = tmp_path / "gtav_sac_v2_2507_steps.zip"  # oldest checkpoint, but it is the user's transfer source
    fresh = _make(tmp_path, "gtav_sac_v2_99999_steps.zip", age_sec=1.0)  # just written
    cleanup_checkpoints(tmp_path, keep=1, protect=[keep_me], verbose=False)
    assert keep_me.exists() and fresh.exists()


def test_legacy_replay_is_kept_while_no_split_agent_is_newer_and_can_be_disabled(tmp_path: Path) -> None:
    _make(tmp_path, "gtav_sac_v2_replay.pkl", size=9000, age_sec=1000.0)  # newer than any split agent (none exist)
    cleanup_checkpoints(tmp_path, verbose=False)
    assert (tmp_path / "gtav_sac_v2_replay.pkl").exists()
    _make(tmp_path, "gtav_sac_driving_latest.zip", age_sec=200.0)  # a split agent newer than the legacy buffer
    cleanup_checkpoints(tmp_path, remove_unused_legacy_replay=False, verbose=False)
    assert (tmp_path / "gtav_sac_v2_replay.pkl").exists()
    cleanup_checkpoints(tmp_path, verbose=False)
    assert not (tmp_path / "gtav_sac_v2_replay.pkl").exists()


def test_missing_folder_and_leftover_temp_files(tmp_path: Path) -> None:
    assert cleanup_checkpoints(tmp_path / "nope", verbose=False)["deleted"] == []
    old_tmp = _make(tmp_path, "scoreboard.json.tmp", age_sec=7200.0)
    new_tmp = _make(tmp_path, "other.tmp", age_sec=10.0)
    cleanup_checkpoints(tmp_path, verbose=False)
    assert not old_tmp.exists() and new_tmp.exists()
