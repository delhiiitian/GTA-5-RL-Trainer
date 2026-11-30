"""Is the agent really learning? A reward-per-hour table, from telemetry_log.csv (written while training).

    python -m compute_brain.progress_report [--log models/rl_checkpoints/telemetry_log.csv] [--out models/rl_checkpoints/hourly_progress.csv]

Writes
  * hourly_progress.csv  - one row per (clock hour, activity): AGENT decisions / seconds, reward per second, positives, negatives, deaths, kills,
    hits, vehicle hits, shots and shot accuracy. Your own (human) play is counted separately and never mixed into the agent's numbers.
  * hourly_progress_trend.csv - per activity: first third vs last third of the agent's play, the slope per hour, how big the noise is, and a verdict
    (LEARNING / FLAT / GETTING WORSE / NOT ENOUGH DATA).
The trainer also refreshes both files by itself every few minutes.

How to read it: a learning agent shows a reward per second that rises from hour to hour in the SAME activity, and fewer deaths / more hits per hour.
A random one wanders around the same number. Caveat: when you change reward weights, the numbers before and after the change are not comparable
(the table is printed with the time of the last change of reward_matrix.csv).
"""

from __future__ import annotations

import argparse
import datetime as dt_mod
import math
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

COUNTERS = ("kills", "hit_events", "veh_hit_events", "shots_fired", "peds_hit")
MIN_DECISIONS_PER_HOUR = 60  # fewer agent decisions than this in an hour: the number is noise
_lock = threading.Lock()


def _delta(series) -> float:
    """Growth of a cumulative game counter inside a bucket; a drop (game restarted) is not counted."""
    import pandas as pd

    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2:
        return 0.0
    return float(s.diff().clip(lower=0).fillna(0.0).sum())


def build(log_path: Path, since: Optional[float] = None) -> tuple[Optional[Any], Optional[Any]]:
    """`since`: only the full hours after this time (epoch seconds, default: the last change of reward_matrix.csv) enter the TREND."""
    import pandas as pd

    cols = ["t", "dt", "activity", "human", "valid", "reward", "is_dead", *COUNTERS]
    header = pd.read_csv(log_path, nrows=0).columns
    df = pd.read_csv(log_path, usecols=[c for c in cols if c in header], low_memory=False)
    if len(df) < 20:
        return None, None
    for c in df.columns:
        if c != "activity":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["dt"] = df["dt"].fillna(0.3).clip(0.02, 30.0)
    df["reward"] = df["reward"].fillna(0.0)
    df["human"] = df.get("human", 0).fillna(0).astype(int)
    df["hour"] = pd.to_datetime(df["t"], unit="s", utc=True, errors="coerce").dt.tz_convert(dt_mod.datetime.now().astimezone().tzinfo).dt.floor("h").dt.tz_localize(None)
    df = df.dropna(subset=["hour"])
    out: list[dict[str, Any]] = []
    for (hour, act), g in df.groupby(["hour", "activity"], sort=True):
        a = g[g["human"] == 0]
        h = g[g["human"] == 1]
        secs = float(a["dt"].sum())
        rew = float(a["reward"].sum())
        shots = _delta(a.get("shots_fired", a["reward"] * 0))
        hits = _delta(a.get("hit_events", a["reward"] * 0)) + _delta(a.get("veh_hit_events", a["reward"] * 0))
        dead = a.get("is_dead")
        dd = dead.fillna(0).astype(float) if dead is not None else None
        deaths = float(((dd > 0.5) & (dd.shift(1).fillna(0.0) <= 0.5)).sum()) if dd is not None else 0.0
        out.append({
            "hour": hour.strftime("%Y-%m-%d %H:00"), "activity": act, "agent_decisions": int(len(a)), "human_decisions": int(len(h)),
            "agent_minutes": round(secs / 60.0, 1), "reward_sum": round(rew, 2),
            "reward_per_sec": round(rew / secs, 4) if secs > 0 else "", "reward_per_decision": round(rew / len(a), 4) if len(a) else "",
            "positive_per_sec": round(float(a.loc[a["reward"] > 0, "reward"].sum()) / secs, 4) if secs > 0 else "",
            "negative_per_sec": round(float(a.loc[a["reward"] < 0, "reward"].sum()) / secs, 4) if secs > 0 else "",
            "deaths": int(deaths), "kills": round(_delta(a.get("kills", a["reward"] * 0)), 0), "hits": round(hits, 0),
            "shots": round(shots, 0), "shot_accuracy_pct": round(100.0 * min(1.0, hits / shots), 1) if shots >= 5 else "",
            "enough_data": len(a) >= MIN_DECISIONS_PER_HOUR,
        })
    hourly = pd.DataFrame(out)
    trend = []
    if since is None:
        mp = log_path.parent / "reward_matrix.csv"
        since = mp.stat().st_mtime if mp.exists() else 0.0
    cut = dt_mod.datetime.fromtimestamp(since).replace(minute=0, second=0, microsecond=0) + dt_mod.timedelta(hours=1)
    hourly["after_last_reward_change"] = pd.to_datetime(hourly["hour"]) >= cut
    for act, g in hourly.groupby("activity"):
        g = g[(g["enough_data"]) & (g["reward_per_sec"] != "") & (g["after_last_reward_change"])].copy()
        n = len(g)
        row: dict[str, Any] = {"activity": act, "hours_with_data": n, "agent_decisions": int(g["agent_decisions"].sum()) if n else 0}
        if n < 3:
            row.update(verdict="NOT ENOUGH DATA (needs 3 full hours with 60+ agent decisions each AFTER the last change of reward_matrix.csv)")
            trend.append(row)
            continue
        y = g["reward_per_sec"].astype(float).to_numpy()
        x = np.arange(n, dtype=float)
        k = max(1, n // 3)
        xm, ym = float(x.mean()), float(y.mean())
        slope = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())  # plain least squares (no LAPACK: it aborts next to torch on this machine)
        icpt = ym - slope * xm
        resid = y - (slope * x + icpt)
        se = float(np.std(resid, ddof=2) / math.sqrt(max(1e-9, ((x - x.mean()) ** 2).sum()))) if n > 2 else float("inf")
        first, last = float(np.mean(y[:k])), float(np.mean(y[-k:]))
        if slope > 2 * se and last > first:
            verdict = "LEARNING (reward per second rises clearly more than the hour-to-hour noise)"
        elif slope < -2 * se and last < first:
            verdict = "GETTING WORSE (check reward changes / exploration)"
        else:
            verdict = "FLAT (inside the noise: not distinguishable from random yet)"
        row.update(first_third_reward_per_sec=round(first, 4), last_third_reward_per_sec=round(last, 4), slope_per_hour=round(float(slope), 4),
                   noise_se=round(se, 4), deaths_first_third=int(g["deaths"].iloc[:k].sum()), deaths_last_third=int(g["deaths"].iloc[-k:].sum()),
                   verdict=verdict)
        trend.append(row)
    return hourly, pd.DataFrame(trend)


def write_reports(log_path: Path, out_path: Path) -> Optional[Path]:
    """Writes hourly_progress.csv and hourly_progress_trend.csv next to `out_path`. Safe to call from a thread."""
    with _lock:
        hourly, trend = build(log_path)
        if hourly is None:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        hourly.to_csv(tmp, index=False)
        tmp.replace(out_path)
        t_path = out_path.with_name(out_path.stem + "_trend.csv")
        tmp2 = t_path.with_suffix(".tmp")
        trend.to_csv(tmp2, index=False)
        tmp2.replace(t_path)
        return out_path


class PeriodicProgress:
    """Refreshes the report in the background every `every_sec` (called from the environment each decision; costs nothing in between)."""

    def __init__(self, log_path: str, out_path: str, every_sec: float = 600.0) -> None:
        self.log_path, self.out_path, self.every = Path(log_path), Path(out_path), float(every_sec)
        self._last = time.monotonic()
        self._busy = False

    def tick(self) -> None:
        if self._busy or time.monotonic() - self._last < self.every:
            return
        self._last = time.monotonic()
        self._busy = True

        def run() -> None:
            try:
                write_reports(self.log_path, self.out_path)
            except Exception:
                pass  # a report must never disturb the training
            finally:
                self._busy = False

        threading.Thread(target=run, daemon=True, name="progress-report").start()

    def finish(self) -> None:
        try:
            write_reports(self.log_path, self.out_path)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="models/rl_checkpoints/telemetry_log.csv")
    ap.add_argument("--out", default="models/rl_checkpoints/hourly_progress.csv")
    args = ap.parse_args()
    log = Path(args.log)
    if not log.exists():
        raise SystemExit(f"no log at {log}: train first (the trainer writes telemetry_log.csv)")
    hourly, trend = build(log)
    if hourly is None:
        raise SystemExit("not enough rows in the log yet")
    out = Path(args.out)
    write_reports(log, out)
    import pandas as pd

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = hourly[["hour", "activity", "agent_decisions", "human_decisions", "reward_per_sec", "positive_per_sec", "negative_per_sec", "deaths", "hits", "shot_accuracy_pct"]]
    print(show.to_string(index=False))
    print()
    for _, r in trend.iterrows():
        print(f"{r['activity']:<22s} {r['verdict']}" + (f"   first {r['first_third_reward_per_sec']} -> last {r['last_third_reward_per_sec']} /s, slope {r['slope_per_hour']}/h, noise {r['noise_se']}" if "slope_per_hour" in r and r["slope_per_hour"] == r["slope_per_hour"] else ""))
    mp = Path("models/rl_checkpoints/reward_matrix.csv")
    if mp.exists():
        print(f"\nreward_matrix.csv last changed {dt_mod.datetime.fromtimestamp(mp.stat().st_mtime):%Y-%m-%d %H:%M} - hours before that are not comparable with later ones")
    print(f"\nwritten: {out}  and  {out.with_name(out.stem + '_trend.csv')}")


if __name__ == "__main__":
    main()
