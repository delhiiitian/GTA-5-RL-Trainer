"""Telemetry log + calibration report of the reward matrix."""

from __future__ import annotations

from pathlib import Path

from compute_brain.matrix_report import analyse, format_report
from compute_brain.reward_matrix import RewardMatrix
from compute_brain.telemetry_log import COLUMNS, TelemetryLog
from shared.telemetry_schema import FIELDS

CAR = {"in_vehicle": True, "road_dist": 0.5, "on_road": True, "heading_diff": 0.0, "body_health": 1000.0, "engine_health": 1000.0,
       "is_driveable": True, "player_health": 200.0, "wanted_level": 0, "zone": "A"}


def _fill(log: TelemetryLog, who: str, speed: float, road_dist: float, n: int = 200, stride: float = 1.0) -> None:
    for i in range(n):
        raw = {**CAR, "speed": speed, "road_dist": road_dist, "on_road": road_dist < 5, "pos_x": float(i) * stride}
        log.write(raw, t=1000.0 + i * 0.5, dt=0.5, activity="mix", column="mix", agent=who, human=int(who == "human"), valid=1, reward=0.0, top="", zone="A")


def test_log_has_every_telemetry_value_and_the_report_prefers_the_human(tmp_path: Path) -> None:
    path = tmp_path / "telemetry_log.csv"
    log = TelemetryLog(path)
    _fill(log, "human", speed=15.0, road_dist=0.5)  # drives well: fast, centred
    _fill(log, "agent", speed=1.0, road_dist=20.0)  # crawls off the road
    log.close()
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == list(COLUMNS) and all(f in header for f in FIELDS)  # all 104 telemetry values are in the log
    res = analyse(path, None)
    assert res["enough"]
    h, a = res["groups"][("human", "vehicle")], res["groups"][("agent", "vehicle")]
    assert h["per_second"] > a["per_second"]  # the matrix pays the human more than the agent
    assert res["stats"]["human driving km/h (median, p80)"][0] == 54.0
    assert "police stars" in res["absent"] and "swimming / water" in res["absent"]  # situations that never happened are reported
    text = format_report(res)
    assert "human > agent" in text and "NOT in the data" in text


def test_a_dominating_row_and_too_little_data_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "telemetry_log.csv"
    log = TelemetryLog(path)
    _fill(log, "human", speed=25.0, road_dist=30.0, n=400, stride=40.0)  # nothing but speed pays here (and it keeps moving on, so no camping)
    log.close()
    m = tmp_path / "reward_matrix.csv"
    RewardMatrix(m)
    res = analyse(path, m, column="drive_rogue")
    assert any(row == "speed_kmh" for _, row, _ in res["dominant"])
    short = tmp_path / "short.csv"
    lg = TelemetryLog(short)
    _fill(lg, "human", 10.0, 1.0, n=5)
    lg.close()
    assert "play and train a few minutes" in format_report(analyse(short, None))
