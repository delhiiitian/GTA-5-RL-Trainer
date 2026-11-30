"""reward-per-hour report: hourly rows, human play kept apart, trend verdict."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

from compute_brain.progress_report import build, write_reports


def _log(path: Path, hours: int, slope: float) -> None:
    off = int(datetime.now().astimezone().utcoffset().total_seconds())  # local clock (can be +5:30)
    t0 = ((int(time.time()) + off) // 3600) * 3600 - off - hours * 3600  # aligned to a LOCAL clock hour: one block of rows = one report hour
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "dt", "activity", "human", "valid", "reward", "is_dead", "kills", "hit_events", "veh_hit_events", "shots_fired", "peds_hit"])
        for h in range(hours):
            for i in range(200):
                w.writerow([t0 + h * 3600 + i * 10, 0.5, "drive calm", 0, 1, -0.3 + slope * h + (0.01 if i % 2 else -0.01), 0, 0, i, 0, i, 0])
            for i in range(20):  # your own play in the same hour is not the agent's
                w.writerow([t0 + h * 3600 + 3000 + i, 0.5, "drive calm", 1, 1, 5.0, 0, 0, 0, 0, 0, 0])


def test_hourly_rows_keep_human_play_apart_and_a_rising_curve_is_learning(tmp_path: Path) -> None:
    log = tmp_path / "telemetry_log.csv"
    _log(log, 6, 0.05)
    hourly, trend = build(log, since=0.0)
    assert (hourly["agent_decisions"] == 200).all() and (hourly["human_decisions"] == 20).all()
    assert hourly["reward_per_sec"].astype(float).iloc[-1] > hourly["reward_per_sec"].astype(float).iloc[0]  # human +5.0 rewards did not leak in
    assert trend.iloc[0]["verdict"].startswith("LEARNING")
    flat = tmp_path / "flat" / "telemetry_log.csv"
    flat.parent.mkdir()
    _log(flat, 6, 0.0)
    assert build(flat, since=0.0)[1].iloc[0]["verdict"].startswith("FLAT")
    short = tmp_path / "s" / "telemetry_log.csv"
    short.parent.mkdir()
    _log(short, 2, 0.1)
    assert build(short, since=0.0)[1].iloc[0]["verdict"].startswith("NOT ENOUGH")


def test_reports_are_written_next_to_each_other(tmp_path: Path) -> None:
    log = tmp_path / "telemetry_log.csv"
    _log(log, 4, 0.02)
    out = write_reports(log, tmp_path / "hourly_progress.csv")
    assert out is not None and out.exists() and (tmp_path / "hourly_progress_trend.csv").exists()
