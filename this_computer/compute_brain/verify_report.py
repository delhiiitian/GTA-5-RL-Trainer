"""Is the agent learning? Line graphs of the things that must change when it learns, made from telemetry_log.csv.

    python -m compute_brain.verify_report [--run models/v2] [--out verification] [--bucket-min 0]

For every run folder it writes  <out>/<run name>/*.png  +  summary.csv + index.html  (open index.html).
Only the AGENT's own decisions count (your play with F11 is left out).

Each graph = one number per time bucket (a straight line fitted through it). A learning agent shows
  higher: shot accuracy, kills, distance driven fast, escapes from the police, reward per second
  lower : crashes per driving hour, deaths per hour, off-road share, standing-still share, missed shots
The summary says IMPROVING / WORSENING / FLAT for each; FLAT means "inside the noise: same as random so far".
"""

from __future__ import annotations

import argparse
import datetime as dt_mod
import html
import math
from pathlib import Path
from typing import Optional

import numpy as np

# name, title, unit, better ("up" / "down"), what it is
METRICS = (
    ("shot_accuracy", "Shot accuracy (hits / shots fired)", "%", "up"),
    ("shots_per_min", "Shots fired per minute", "shots/min", "info"),
    ("kills_per_hour", "Kills per hour", "kills/h", "up"),
    ("crashes_per_drive_hour", "Vehicle crashes per hour of driving", "crashes/h", "down"),
    ("deaths_per_hour", "Deaths per hour", "deaths/h", "down"),
    ("avg_speed_kmh", "Average driving speed", "km/h", "up"),
    ("offroad_share", "Time off the road while driving", "%", "down"),
    ("still_share", "Time standing still in a vehicle (stuck / idle)", "%", "down"),
    ("escapes_per_hour", "Police escapes per hour", "escapes/h", "up"),
    ("reward_per_sec", "Reward per second", "reward/s", "up"),
)
MIN_ROWS_PER_BUCKET = 30


def _slope(y: np.ndarray) -> tuple[float, float]:
    """(slope per bucket, standard error of the slope). Plain least squares: no LAPACK (it aborts next to torch on this machine)."""
    n = len(y)
    x = np.arange(n, dtype=float)
    xm, ym = x.mean(), float(np.mean(y))
    sxx = float(((x - xm) ** 2).sum())
    slope = float(((x - xm) * (y - ym)).sum() / sxx)
    resid = y - (slope * x + (ym - slope * xm))
    se = float(np.std(resid, ddof=2) / math.sqrt(sxx)) if n > 2 else float("inf")
    return slope, se


def _edges(s) -> int:
    import pandas as pd

    v = pd.to_numeric(s, errors="coerce").fillna(0.0) > 0.5
    return int((v & ~v.shift(1, fill_value=False)).sum())


def _delta(s) -> float:
    import pandas as pd

    v = pd.to_numeric(s, errors="coerce").dropna()
    return float(v.diff().clip(lower=0).fillna(0.0).sum()) if len(v) > 1 else 0.0


def load(log: Path):
    import pandas as pd

    cols = ["t", "dt", "human", "reward", "in_vehicle", "speed", "on_road", "crashed", "is_dead", "wanted_level", "kills",
            "shots_fired", "hit_events", "veh_hit_events"]
    header = pd.read_csv(log, nrows=0).columns
    df = pd.read_csv(log, usecols=[c for c in cols if c in header], low_memory=False)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c not in ("in_vehicle", "on_road", "crashed", "is_dead") else df[c]
    for c in ("in_vehicle", "on_road", "crashed", "is_dead"):
        if c in df:
            df[c] = df[c].astype(str).str.lower().isin(("true", "1", "1.0"))
    df["dt"] = df["dt"].fillna(0.3).clip(0.02, 30.0)
    df = df[(df["human"].fillna(0) == 0)].dropna(subset=["t"]).sort_values("t")
    return df


def bucketed(df, bucket_min: float = 0.0):
    """One row of numbers per time bucket. The bucket length is chosen so there are about 8-24 buckets."""
    import pandas as pd

    span_min = (df["t"].max() - df["t"].min()) / 60.0
    if bucket_min <= 0:
        bucket_min = next((b for b in (2, 5, 10, 15, 30, 60, 120) if span_min / b <= 24), 240)
    df = df.copy()
    df["b"] = ((df["t"] - df["t"].min()) // (bucket_min * 60.0)).astype(int)
    rows = []
    for b, g in df.groupby("b"):
        if len(g) < MIN_ROWS_PER_BUCKET:
            continue
        secs = float(g["dt"].sum())
        veh = g[g["in_vehicle"]]
        vsecs = float(veh["dt"].sum())
        shots = _delta(g.get("shots_fired"))
        hits = _delta(g.get("hit_events")) + _delta(g.get("veh_hit_events"))
        wl = g["wanted_level"].fillna(0)
        rows.append({
            "bucket_start": dt_mod.datetime.fromtimestamp(float(g["t"].min())),
            "decisions": len(g), "minutes": secs / 60.0, "drive_minutes": vsecs / 60.0, "shots": shots,
            "shot_accuracy": (100.0 * min(1.0, hits / shots)) if shots >= 8 else np.nan,
            "shots_per_min": shots / (secs / 60.0) if secs > 0 else np.nan,
            "kills_per_hour": _delta(g.get("kills")) / (secs / 3600.0) if secs > 0 else np.nan,
            "crashes_per_drive_hour": _edges(veh["crashed"]) / (vsecs / 3600.0) if vsecs >= 120 else np.nan,
            "deaths_per_hour": _edges(g["is_dead"]) / (secs / 3600.0) if secs > 0 else np.nan,
            "avg_speed_kmh": float((veh["speed"].fillna(0) * 3.6 * veh["dt"]).sum() / vsecs) if vsecs >= 120 else np.nan,
            "offroad_share": 100.0 * float(veh.loc[~veh["on_road"], "dt"].sum() / vsecs) if vsecs >= 120 else np.nan,
            "still_share": 100.0 * float(veh.loc[veh["speed"].fillna(0) < 0.8, "dt"].sum() / vsecs) if vsecs >= 120 else np.nan,
            "escapes_per_hour": float(((wl.shift(1, fill_value=0) > 0) & (wl == 0)).sum()) / (secs / 3600.0) if secs > 0 else np.nan,
            "reward_per_sec": float(g["reward"].fillna(0).sum()) / secs if secs > 0 else np.nan,
        })
    return pd.DataFrame(rows), bucket_min


def verdict(y: np.ndarray, better: str) -> tuple[str, float, float]:
    y = y[~np.isnan(y)]
    if len(y) < 4:
        return "NOT ENOUGH DATA", float("nan"), float("nan")
    slope, se = _slope(y)
    if better == "info" or abs(slope) <= 2 * se:
        return ("FLAT (same as random so far)" if better != "info" else "info"), slope, se
    good = (slope > 0) == (better == "up")
    return ("IMPROVING" if good else "WORSENING"), slope, se


def plots(b, out_dir: Path, run: str, bucket_min: float) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for key, title, unit, better in METRICS:
        y = b[key].to_numpy(dtype=float)
        ok = ~np.isnan(y)
        fig, ax = plt.subplots(figsize=(8, 3.6), dpi=110)
        x = np.arange(len(y))
        ax.plot(x[ok], y[ok], marker="o", ms=4, lw=1.4, color="#2b6cb0")
        v, slope, se = verdict(y, better)
        if ok.sum() >= 3:
            sl, _ = _slope(y[ok])
            xs = x[ok]
            ax.plot(xs, np.mean(y[ok]) + sl * (xs - xs.mean()), ls="--", lw=1.6, color={"IMPROVING": "#2f855a", "WORSENING": "#c53030"}.get(v, "#718096"))
        labels = [t.strftime("%d %H:%M") for t in b["bucket_start"]]
        step = max(1, len(labels) // 8)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(labels[::step], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(unit)
        ax.set_title(f"{title}  -  {v}" + ("  (higher is better)" if better == "up" else "  (lower is better)" if better == "down" else ""), fontsize=10)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{key}.png")
        plt.close(fig)
        k = max(1, ok.sum() // 3)
        yy = y[ok]
        summary.append({"metric": key, "title": title, "unit": unit, "better": better, "buckets": int(ok.sum()), "bucket_minutes": bucket_min,
                        "first_third": round(float(np.mean(yy[:k])), 3) if len(yy) else "", "last_third": round(float(np.mean(yy[-k:])), 3) if len(yy) else "",
                        "slope_per_bucket": round(slope, 4) if slope == slope else "", "noise_se": round(se, 4) if se == se else "", "verdict": v})
    return summary


def write_index(out_dir: Path, run: str, summary: list[dict], b, span_h: float) -> None:
    color = {"IMPROVING": "#2f855a", "WORSENING": "#c53030"}
    rows = "".join(
        f"<tr><td>{html.escape(s['title'])}</td><td>{s['first_third']}</td><td>{s['last_third']}</td><td>{html.escape(s['unit'])}</td>"
        f"<td style='color:{color.get(str(s['verdict']).split(' ')[0], '#444')};font-weight:600'>{html.escape(str(s['verdict']))}</td></tr>" for s in summary)
    imgs = "".join(f"<img src='{s['metric']}.png' style='width:48%;min-width:420px'>" for s in summary)
    doc = (f"<!doctype html><meta charset='utf-8'><title>{html.escape(run)} - learning report</title>"
           "<body style='font-family:Segoe UI,Arial,sans-serif;margin:24px;max-width:1200px'>"
           f"<h2>{html.escape(run)}: is the agent learning?</h2><p>{len(b)} time buckets, {span_h:.1f} h of agent play. Made {dt_mod.datetime.now():%Y-%m-%d %H:%M}. "
           "Dashed line = trend. <b>FLAT</b> = inside the noise (not distinguishable from random yet).</p>"
           "<table cellpadding=6 style='border-collapse:collapse'><tr style='text-align:left'><th>Measure</th><th>first third</th><th>last third</th><th>unit</th><th>verdict</th></tr>"
           f"{rows}</table><br>{imgs}</body>")
    (out_dir / "index.html").write_text(doc, encoding="utf-8")


def run_one(run_dir: Path, out_root: Path, bucket_min: float = 0.0) -> Optional[Path]:
    log = run_dir / "telemetry_log.csv"
    if not log.exists():
        print(f"[skip] {run_dir}: no telemetry_log.csv")
        return None
    df = load(log)
    if len(df) < 2 * MIN_ROWS_PER_BUCKET:
        print(f"[skip] {run_dir}: only {len(df)} agent decisions so far")
        return None
    b, bm = bucketed(df, bucket_min)
    if len(b) < 3:
        print(f"[skip] {run_dir}: fewer than 3 time buckets with enough decisions yet")
        return None
    out = out_root / run_dir.name
    summary = plots(b, out, run_dir.name, bm)
    import pandas as pd

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    b.to_csv(out / "buckets.csv", index=False)
    write_index(out, run_dir.name, summary, b, float(df["dt"].sum()) / 3600.0)
    print(f"\n=== {run_dir.name}: {len(df)} agent decisions, {float(df['dt'].sum()) / 3600.0:.1f} h, bucket {bm:g} min ===")
    for s in summary:
        print(f"  {s['title'][:52]:<52s} {str(s['first_third']):>9} -> {str(s['last_third']):>9} {s['unit']:<10s} {s['verdict']}")
    print(f"  saved: {out}")
    return out / "index.html"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", help="run folder (default: every folder with a telemetry_log.csv: models/rl_checkpoints, models/v2 and models/fp = the first-person run)")
    ap.add_argument("--out", default="verification")
    ap.add_argument("--bucket-min", type=float, default=0.0, help="minutes per point (0 = automatic)")
    ap.add_argument("--open", action="store_true", help="open the report in the browser")
    a = ap.parse_args()
    runs = [Path(r) for r in a.run] if a.run else [p for p in (Path("models/rl_checkpoints"), Path("models/v2"), Path("models/fp")) if (p / "telemetry_log.csv").exists()]
    made = [h for h in (run_one(r, Path(a.out), a.bucket_min) for r in runs) if h]
    if not made:
        raise SystemExit("nothing to report yet: train a while first (the trainer writes telemetry_log.csv)")
    if a.open:
        import webbrowser

        for h in made:
            webbrowser.open(h.resolve().as_uri())


if __name__ == "__main__":
    main()
