"""Live training vitals & dynamic multi-ring spider chart across ALL agents (driving, on_foot, shoot, fight, rogue).

Reads `<run_dir>/gtav_sac_split_metrics.csv`, `last_raw.json`, and `scoreboard.json` safely while training runs,
prints a full breakdown for every agent + automated diagnostics, and draws a dynamic faded spider chart
(default 0,15,30 min -> opacities 100%, 60%, 30%; pass `--slices 0,30,60` for 30-min intervals, etc.).

    python -m compute_brain.live_vitals --run models/v2
    python -m compute_brain.live_vitals --run models/v2 --slices 0,30,60
    python -m compute_brain.live_vitals --run models/v2 --mode driving --slices 0,30,60
    python -m compute_brain.live_vitals --run models/v2 --once --save models/v2/vitals_spider.png
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Each axis tuple: (attr_name, label)
ALL_AXES: tuple[tuple[str, str], ...] = (
    ("reward_score", "Reward / step"),
    ("drive_speed_score", "Drive Speed"),
    ("on_road_score", "On-Road %"),
    ("lane_align_score", "Lane Align"),
    ("crash_free_score", "Crash-Free %"),
    ("fwd_throttle_score", "Fwd Throttle %"),
    ("survival_score", "Survival %"),
    ("foot_speed_score", "Foot Speed"),
    ("zones_score", "Zones / 10m"),
    ("accuracy_score", "Hit Accuracy %"),
    ("kills_score", "Kills / min"),
    ("discipline_score", "Shot Discipline"),
)

DRIVING_AXES: tuple[tuple[str, str], ...] = (
    ("reward_score", "Reward / step"),
    ("drive_speed_score", "Drive Speed"),
    ("fwd_throttle_score", "Fwd Throttle %"),
    ("on_road_score", "On-Road %"),
    ("lane_align_score", "Lane Align"),
    ("road_centre_score", "Road Centre"),
    ("crash_free_score", "Crash-Free %"),
    ("unstuck_score", "Unstuck %"),
    ("survival_score", "Survival %"),
    ("confidence_score", "Confidence"),
)

COMBAT_AXES: tuple[tuple[str, str], ...] = (
    ("reward_score", "Reward / step"),
    ("accuracy_score", "Hit Accuracy %"),
    ("kills_score", "Kills / min"),
    ("cop_kills_score", "Cop Kills / min"),
    ("headshot_score", "Headshot %"),
    ("fire_score", "Fire Trigger %"),
    ("discipline_score", "Shot Discipline"),
    ("foot_speed_score", "Foot Speed"),
    ("survival_score", "Survival %"),
    ("confidence_score", "Confidence"),
)

RING_COLORS: tuple[str, ...] = ("#00E5FF", "#4DD0E1", "#90CAF9", "#81C784", "#B39DDB")
CORE_MODES: tuple[str, ...] = ("driving", "on_foot", "shoot", "fight", "rogue")


def axes_for_mode(mode: str) -> tuple[tuple[str, str], ...]:
    m = (mode or "all").strip().lower()
    if m == "driving":
        return DRIVING_AXES
    if m in ("shoot", "fight", "on_foot", "rogue"):
        return COMBAT_AXES
    return ALL_AXES


def parse_slices(spec: str) -> list[tuple[float, float, str, float, str, float, float]]:
    """Parse `--slices 0,30,60` -> [(start_min_ago, end_min_ago, label, alpha, color, lw, fill_alpha), ...].

    Examples:
        '0,15,30' -> 0-15m (100%), 15-30m (60%), 30-45m (30%)
        '0,30,60' -> 0-30m (100%), 30-60m (60%), 60-90m (30%)
        '0,10,20,30' -> 4 rings fading 100% -> 30%
    """
    pts: list[float] = []
    for tok in (spec or "0,15,30").split(","):
        tok = tok.strip()
        if tok:
            pts.append(max(0.0, float(tok)))
    if not pts:
        pts = [0.0, 15.0, 30.0]
    pts = sorted(set(pts))
    n = len(pts)
    if n == 1:
        spans = [(pts[0], pts[0] + 15.0)]
    else:
        spans = []
        for i in range(n - 1):
            spans.append((pts[i], pts[i + 1]))
        last_gap = max(1.0, pts[-1] - pts[-2])
        spans.append((pts[-1], pts[-1] + last_gap))

    alphas = [1.0, 0.60, 0.30] if len(spans) == 3 else (
        [1.0] if len(spans) == 1 else [round(1.0 - 0.70 * i / (len(spans) - 1), 2) for i in range(len(spans))]
    )
    out = []
    for i, ((lo, hi), alpha) in enumerate(zip(spans, alphas)):
        lo_s, hi_s = f"{lo:g}", f"{hi:g}"
        lbl = f"Now ({lo_s}-{hi_s}m)" if lo == 0 else f"{lo_s}m ago ({lo_s}-{hi_s}m)"
        color = RING_COLORS[min(i, len(RING_COLORS) - 1)]
        lw = max(1.4, 2.8 - 0.55 * i)
        fa = 0.20 if i == 0 else (0.09 if i == 1 else 0.04)
        out.append((lo, hi, lbl, alpha, color, lw, fa))
    return out


@dataclass
class WindowStats:
    label: str
    alpha: float
    color: str
    linewidth: float
    fill_alpha: float
    steps: int
    drive_steps: int
    foot_steps: int
    start_ts: str
    end_ts: str
    duration_min: float
    reward_mean: float
    # Driving metrics
    drive_speed_kmh: float
    on_road_pct: float
    lane_align_pct: float
    road_centre_val: float
    crash_free_pct: float
    crashes: int
    fwd_throttle_pct: float
    unstuck_pct: float
    # Foot & explore metrics
    foot_speed: float
    zones_gained: int
    zones_per_10m: float
    # Combat & police metrics
    shots: int
    hits: int
    accuracy_pct: float
    kills: int
    kills_per_min: float
    cop_kills: int
    cop_kills_per_min: float
    headshots: int
    headshot_pct: float
    fire_rate_pct: float
    miss_step_pct: float
    # Survival & learner
    deaths: int
    survival_pct: float
    ent_coef: float
    actor_loss: float
    critic_loss: float
    bc_loss: float
    aux_loss: float
    n_updates: int
    # Normalized 0..1 scores
    reward_score: float
    drive_speed_score: float
    on_road_score: float
    lane_align_score: float
    road_centre_score: float
    crash_free_score: float
    fwd_throttle_score: float
    unstuck_score: float
    survival_score: float
    foot_speed_score: float
    zones_score: float
    accuracy_score: float
    kills_score: float
    cop_kills_score: float
    headshot_score: float
    fire_score: float
    discipline_score: float
    confidence_score: float

    def axis_values(self, axes: tuple[tuple[str, str], ...]) -> list[float]:
        return [float(getattr(self, key)) for key, _ in axes]


@dataclass
class AgentComparison:
    mode: str
    total_steps: int
    last_ts: str
    n_updates: int
    ent_coef: float
    bc_loss: float
    aux_loss: float
    ep_rew_mean: Optional[float]
    earlier: Optional[WindowStats]
    recent: WindowStats
    status: str
    status_color: str
    summary_line: str


def _f(row: dict[str, Any], key: str, default: Optional[float] = None) -> Optional[float]:
    val = row.get(key)
    if val in (None, ""):
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _b(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key) or "").strip().lower() in ("true", "1", "yes")


def _inc_sum(rows: list[dict[str, Any]], key: str) -> int:
    tot = 0
    prev: Optional[int] = None
    for r in rows:
        x = _f(r, key)
        if x is None:
            continue
        xi = int(round(x))
        if prev is not None and xi >= prev:
            tot += xi - prev
        prev = xi
    return tot


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _parse_ts(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def load_agent_rows(
    csv_path: Path,
    max_age_min: Optional[float] = None,
    mode: str = "all",
    activity: str = "",
) -> tuple[list[dict[str, Any]], Optional[datetime]]:
    """Load pure-agent rows (`human != True`), optionally limited to `max_age_min` before latest timestamp."""
    if not csv_path.exists():
        return [], None
    parsed: list[tuple[datetime, dict[str, str]]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            t = _parse_ts(row.get("timestamp"))
            if t is not None:
                parsed.append((t, row))
    if not parsed:
        return [], None
    latest = parsed[-1][0]
    cutoff = latest - timedelta(minutes=float(max_age_min) + 2.0) if max_age_min is not None else datetime.min
    mode_l = (mode or "all").strip().lower()
    act_l = (activity or "").strip().lower()
    out: list[dict[str, Any]] = []
    for t, row in parsed:
        if t < cutoff or _b(row, "human"):
            continue
        if mode_l != "all" and (row.get("mode") or "").strip().lower() != mode_l:
            continue
        if act_l and act_l not in (row.get("activity_name") or "").strip().lower():
            continue
        out.append({"_dt": t, **row})
    return out, latest


def compute_window_stats(
    rows: list[dict[str, Any]],
    label: str,
    alpha: float = 1.0,
    color: str = "#00E5FF",
    linewidth: float = 2.5,
    fill_alpha: float = 0.18,
) -> Optional[WindowStats]:
    if not rows:
        return None

    rews = [x for r in rows if (x := _f(r, "reward_raw")) is not None]
    fires = [x for r in rows if (x := _f(r, "fire")) is not None]
    ents = [x for r in rows if (x := _f(r, "ent_coef")) is not None]
    als = [x for r in rows if (x := _f(r, "actor_loss")) is not None]
    cls = [x for r in rows if (x := _f(r, "critic_loss")) is not None]
    bcs = [x for r in rows if (x := _f(r, "bc_loss")) is not None]
    auxs = [x for r in rows if (x := _f(r, "aux_loss")) is not None]
    upds = [int(round(x)) for r in rows if (x := _f(r, "n_updates")) is not None]

    # Separate driving vs on-foot rows accurately
    drv_rows = [r for r in rows if _f(r, "speed_kmh") is not None or (r.get("mode") or "").strip().lower() == "driving"]
    foot_rows = [r for r in rows if r not in drv_rows]

    drv_spds = [x for r in drv_rows if (x := _f(r, "speed_kmh")) is not None]
    drv_thrs = [x for r in drv_rows if (x := _f(r, "throttle")) is not None]
    drv_onroad = [1.0 if _b(r, "on_road") else 0.0 for r in drv_rows if r.get("on_road") not in (None, "")]
    drv_align = [abs(math.cos(math.radians(x))) for r in drv_rows if (x := _f(r, "heading_diff")) is not None]
    drv_rdist = [max(0.0, 1.0 - x / 6.0) for r in drv_rows if (x := _f(r, "road_dist")) is not None and x >= 0.0]
    crashes = sum(1 for r in drv_rows if _b(r, "crashed"))
    unstuck_n = sum(1 for r in drv_rows if (_f(r, "stuck_steps", 0.0) or 0.0) <= 2.0)

    foot_spds = [x for r in foot_rows if (x := _f(r, "ped_speed")) is not None]

    shots = _inc_sum(rows, "shots_fired")
    hits = _inc_sum(rows, "hit_events") + _inc_sum(rows, "veh_hit_events")
    kills = _inc_sum(rows, "kills")
    cop_kills = _inc_sum(rows, "cops_killed")
    headshots = _inc_sum(rows, "headshot_kills")
    zones_gained = _inc_sum(rows, "zones_visited")
    deaths = sum(1 for r in rows if _b(r, "terminated"))
    misses = sum(
        1 for r in rows
        if "shots_missed" in (r.get("matrix_top") or "") or "swings_missed" in (r.get("matrix_top") or "")
    )

    dt0: datetime = rows[0]["_dt"]
    dt1: datetime = rows[-1]["_dt"]
    wall_span = max(0.0, (dt1 - dt0).total_seconds())
    active_sec = sum(max(0.1, min(5.0, _f(r, "hold_sec_done", 0.4) or 0.4)) for r in rows)
    dur_min = max(0.1, min(wall_span, active_sec) / 60.0 if wall_span > 1.0 else active_sec / 60.0)

    rew_mean = statistics.mean(rews) if rews else 0.0
    drv_spd = statistics.mean(drv_spds) if drv_spds else 0.0
    on_road_pct = 100.0 * statistics.mean(drv_onroad) if drv_onroad else 0.0
    lane_align_pct = 100.0 * statistics.mean(drv_align) if drv_align else 0.0
    road_centre_val = statistics.mean(drv_rdist) if drv_rdist else 0.0
    crash_free_pct = 100.0 * (1.0 - crashes / len(drv_rows)) if drv_rows else 0.0
    fwd_thr_pct = (100.0 * sum(1 for x in drv_thrs if x > 0.1) / len(drv_thrs)) if drv_thrs else 0.0
    unstuck_pct = (100.0 * unstuck_n / len(drv_rows)) if drv_rows else 0.0

    foot_spd = statistics.mean(foot_spds) if foot_spds else 0.0
    zones_per_10m = zones_gained / max(0.1, dur_min / 10.0)

    acc_pct = min(100.0, 100.0 * hits / shots) if shots > 0 else 0.0
    kills_pm = kills / dur_min
    cop_kills_pm = cop_kills / dur_min
    hs_pct = (100.0 * headshots / max(1, kills)) if kills > 0 else 0.0
    fire_pct = (100.0 * sum(1 for x in fires if x > 0.5) / len(fires)) if fires else 0.0
    miss_pct = 100.0 * misses / len(rows)
    deaths_pm = deaths / dur_min
    survival_score = _clamp01(1.0 - deaths_pm / 3.0)

    ent_mean = statistics.mean(ents) if ents else 0.2
    al_mean = statistics.mean(als) if als else 0.0
    cl_mean = statistics.mean(cls) if cls else 0.0
    bc_mean = statistics.mean(bcs) if bcs else 0.0
    aux_mean = statistics.mean(auxs) if auxs else 0.0
    n_upd = upds[-1] if upds else 0

    return WindowStats(
        label=label, alpha=alpha, color=color, linewidth=linewidth, fill_alpha=fill_alpha,
        steps=len(rows), drive_steps=len(drv_rows), foot_steps=len(foot_rows),
        start_ts=dt0.strftime("%H:%M"), end_ts=dt1.strftime("%H:%M"), duration_min=dur_min,
        reward_mean=rew_mean,
        drive_speed_kmh=drv_spd, on_road_pct=on_road_pct, lane_align_pct=lane_align_pct,
        road_centre_val=road_centre_val, crash_free_pct=crash_free_pct, crashes=crashes,
        fwd_throttle_pct=fwd_thr_pct, unstuck_pct=unstuck_pct,
        foot_speed=foot_spd, zones_gained=zones_gained, zones_per_10m=zones_per_10m,
        shots=shots, hits=hits, accuracy_pct=acc_pct,
        kills=kills, kills_per_min=kills_pm, cop_kills=cop_kills, cop_kills_per_min=cop_kills_pm,
        headshots=headshots, headshot_pct=hs_pct, fire_rate_pct=fire_pct, miss_step_pct=miss_pct,
        deaths=deaths, survival_pct=survival_score * 100.0,
        ent_coef=ent_mean, actor_loss=al_mean, critic_loss=cl_mean,
        bc_loss=bc_mean, aux_loss=aux_mean, n_updates=n_upd,
        # Normalize each vitals axis onto [0..1] (0 = poor/idle, 1 = strong)
        reward_score=_clamp01((rew_mean + 1.0) / 1.5),
        drive_speed_score=_clamp01(drv_spd / 55.0),
        on_road_score=_clamp01(on_road_pct / 100.0),
        lane_align_score=_clamp01(lane_align_pct / 100.0),
        road_centre_score=_clamp01(road_centre_val),
        crash_free_score=_clamp01(crash_free_pct / 100.0),
        fwd_throttle_score=_clamp01(fwd_thr_pct / 100.0),
        unstuck_score=_clamp01(unstuck_pct / 100.0),
        survival_score=survival_score,
        foot_speed_score=_clamp01(foot_spd / 3.5),
        zones_score=_clamp01(zones_per_10m / 4.0),
        accuracy_score=_clamp01(acc_pct / 40.0),
        kills_score=_clamp01(kills_pm / 4.0),
        cop_kills_score=_clamp01(cop_kills_pm / 4.0),
        headshot_score=_clamp01(hs_pct / 40.0),
        fire_score=_clamp01(fire_pct / 60.0),
        discipline_score=_clamp01(1.0 - miss_pct / 80.0),
        confidence_score=_clamp01(1.0 - ent_mean / 0.25),
    )


def build_slices(
    run_dir: Path,
    slices_spec: str = "0,15,30",
    mode: str = "all",
    activity: str = "",
) -> tuple[list[WindowStats], dict[str, Any]]:
    """Slice pure-agent metrics dynamically according to `slices_spec` (e.g. '0,30,60')."""
    ring_defs = parse_slices(slices_spec)
    max_ago = max(r[1] for r in ring_defs)
    rows, latest = load_agent_rows(run_dir / "gtav_sac_split_metrics.csv", max_age_min=max_ago, mode=mode, activity=activity)
    slices: list[WindowStats] = []
    if rows and latest is not None:
        for lo_m, hi_m, lbl, alpha, color, lw, fa in ring_defs:
            t_hi = latest - timedelta(minutes=lo_m)
            t_lo = latest - timedelta(minutes=hi_m)
            bucket = [r for r in rows if (t_lo <= r["_dt"] <= t_hi if lo_m == 0 else t_lo <= r["_dt"] < t_hi)]
            st = compute_window_stats(bucket, lbl, alpha, color, lw, fa)
            if st is not None:
                slices.append(st)

    meta: dict[str, Any] = {"latest_ts": latest.strftime("%H:%M:%S") if latest else "-", "raw": {}, "score": {}}
    for key, fname in (("raw", "last_raw.json"), ("score", "scoreboard.json")):
        p = run_dir / fname
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                meta[key] = data.get("raw", data) if key == "raw" else data
            except (OSError, ValueError):
                pass
    return slices, meta


def compute_all_agents_health(run_dir: Path, max_chunk: int = 500) -> list[AgentComparison]:
    """Summarize recent vs earlier performance for EVERY agent recorded in gtav_sac_split_metrics.csv."""
    rows, _ = load_agent_rows(run_dir / "gtav_sac_split_metrics.csv", max_age_min=None, mode="all")
    if not rows:
        return []
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        m = (r.get("mode") or "unknown").strip().lower()
        by_mode.setdefault(m, []).append(r)

    ordered = [m for m in CORE_MODES if m in by_mode] + sorted(set(by_mode) - set(CORE_MODES))
    out: list[AgentComparison] = []
    for m in ordered:
        mrows = by_mode[m]
        n = len(mrows)
        if n < 10:
            continue
        half = min(max_chunk, max(5, n // 2))
        rec_rows = mrows[-half:]
        ear_rows = mrows[-2 * half:-half] if n >= 2 * half else (mrows[:n - half] if n - half >= 10 else [])
        rec = compute_window_stats(rec_rows, f"{m}_recent")
        ear = compute_window_stats(ear_rows, f"{m}_earlier") if ear_rows else None
        if rec is None:
            continue

        # Verdict per agent
        if ear is None:
            status, scol = "NEW / EARLY", "#FFB300"
        else:
            ax = axes_for_mode(m)
            delta = statistics.mean(rec.axis_values(ax)) - statistics.mean(ear.axis_values(ax))
            rew_d = rec.reward_mean - ear.reward_mean
            if delta >= 0.03 or (rew_d >= 0.05 and delta >= -0.01):
                status, scol = "IMPROVING", "#00E676"
            elif delta <= -0.03:
                status, scol = "SLIPPING", "#FF5252"
            else:
                status, scol = "FLAT", "#FFD740"

        ep_rew = _f(mrows[-1], "agent_ep_rew_mean")
        if m == "driving":
            kpi = (
                f"spd {rec.drive_speed_kmh:4.1f}km/h | road {rec.on_road_pct:3.0f}% | "
                f"fwd {rec.fwd_throttle_pct:3.0f}% | crash {rec.crashes}"
            )
        elif m in ("shoot", "fight", "rogue"):
            kpi = (
                f"hit {rec.accuracy_pct:4.1f}% | kills {rec.kills_per_min:4.2f}/m | "
                f"miss {rec.miss_step_pct:3.0f}% | spd {rec.foot_speed:4.2f}m/s"
            )
        else:
            kpi = f"spd {rec.foot_speed:4.2f}m/s | zones +{rec.zones_gained} | resets {rec.deaths}"

        ear_rew_txt = f"{ear.reward_mean:+.3f}->" if ear else ""
        summary_line = (
            f"{m:<8} [{status:<9}] n={n:<5} upd={rec.n_updates:<5} "
            f"rew={ear_rew_txt}{rec.reward_mean:+.3f} | {kpi}"
        )
        out.append(
            AgentComparison(
                mode=m, total_steps=n, last_ts=rec.end_ts, n_updates=rec.n_updates,
                ent_coef=rec.ent_coef, bc_loss=rec.bc_loss, aux_loss=rec.aux_loss, ep_rew_mean=ep_rew,
                earlier=ear, recent=rec, status=status, status_color=scol, summary_line=summary_line,
            )
        )
    return out


def diagnose_bottlenecks(agents: list[AgentComparison]) -> tuple[list[str], list[str]]:
    """Return concrete (improving_notes, needs_work_notes) across all agents."""
    good: list[str] = []
    bad: list[str] = []
    for ag in agents:
        r, e = ag.recent, ag.earlier
        if ag.mode == "driving":
            if r.drive_speed_kmh < 12.0 or r.fwd_throttle_pct < 55.0:
                bad.append(f"driving: slow/reversing ({r.drive_speed_kmh:.1f} km/h, fwd {r.fwd_throttle_pct:.0f}%)")
            elif e and r.drive_speed_kmh > e.drive_speed_kmh + 3.0:
                good.append(f"driving: faster ({e.drive_speed_kmh:.1f} -> {r.drive_speed_kmh:.1f} km/h)")
            if r.on_road_pct < 45.0:
                bad.append(f"driving: low on-road ({r.on_road_pct:.0f}%)")
            elif e and r.on_road_pct > e.on_road_pct + 5.0:
                good.append(f"driving: better road keeping ({e.on_road_pct:.0f}%)")
            if r.unstuck_pct < 75.0:
                bad.append(f"driving: stuck often (unstuck {r.unstuck_pct:.0f}%)")
            if r.crashes > max(3, int(r.steps * 0.08)):
                bad.append(f"driving: high crashes ({r.crashes} in {r.steps} steps)")
        elif ag.mode == "shoot":
            if r.miss_step_pct > 45.0:
                bad.append(f"shoot: missed-shot penalty on {r.miss_step_pct:.0f}% of steps")
            if r.accuracy_pct < 12.0:
                bad.append(f"shoot: low aim accuracy ({r.accuracy_pct:.1f}%)")
            if e and r.accuracy_pct > e.accuracy_pct + 1.5:
                good.append(f"shoot: hit% {e.accuracy_pct:.1f}% -> {r.accuracy_pct:.1f}%")
            if e and r.kills_per_min > e.kills_per_min + 0.5:
                good.append(f"shoot: kills/min {e.kills_per_min:.2f} -> {r.kills_per_min:.2f}")
        elif ag.mode == "on_foot":
            if r.foot_speed < 1.2:
                bad.append(f"on_foot: moving slowly ({r.foot_speed:.2f} m/s)")
            elif e and r.foot_speed > e.foot_speed + 0.25:
                good.append(f"on_foot: faster ({e.foot_speed:.2f} -> {r.foot_speed:.2f} m/s)")
        if e and r.reward_mean > e.reward_mean + 0.05:
            good.append(f"{ag.mode}: reward {e.reward_mean:+.3f} -> {r.reward_mean:+.3f}")
    return good[:5], bad[:5]


def trend_verdict(slices: list[WindowStats], mode: str = "all") -> tuple[str, str]:
    if len(slices) < 2:
        return "COLLECTING DATA", "#FFB300"
    ax = axes_for_mode(mode)
    diff = statistics.mean(slices[0].axis_values(ax)) - statistics.mean(slices[1].axis_values(ax))
    if diff >= 0.03:
        return f"IMPROVING (+{diff:.2f} radar avg)", "#00E676"
    if diff <= -0.03:
        return f"SLIPPING ({diff:+.2f} radar avg)", "#FF5252"
    return f"STEADY ({diff:+.2f} radar avg)", "#FFD740"


def format_console_report(
    slices: list[WindowStats],
    meta: dict[str, Any],
    mode: str,
    agents: Optional[list[AgentComparison]] = None,
) -> str:
    verdict, _ = trend_verdict(slices, mode=mode)
    lines = [
        f"=== LIVE VITALS ({mode}) | latest={meta.get('latest_ts', '-')} | verdict={verdict} ===",
        f"{'Slice':<18} {'Steps':>5} {'Rew/st':>7} {'DrvKmh':>6} {'Road%':>5} {'Hit%':>6} {'Kill/m':>6} {'Miss%':>6} {'FtSpd':>5} {'Ent':>6}",
    ]
    for s in slices:
        lines.append(
            f"{s.label:<18} {s.steps:5d} {s.reward_mean:+7.3f} {s.drive_speed_kmh:6.1f} {s.on_road_pct:4.0f}% "
            f"{s.accuracy_pct:5.1f}% {s.kills_per_min:6.2f} {s.miss_step_pct:5.1f}% {s.foot_speed:5.2f} {s.ent_coef:6.3f}"
        )
    if agents:
        lines.append("--- All Agents (Recent vs Earlier) ---")
        lines.extend(ag.summary_line for ag in agents)
        good, bad = diagnose_bottlenecks(agents)
        if good:
            lines.append("Improving : " + " | ".join(good))
        if bad:
            lines.append("Needs work: " + " | ".join(bad))
    raw = meta.get("raw") or {}
    sc = meta.get("score") or {}
    if raw or sc:
        lines.append(
            f"Live: stars={raw.get('wanted_level', '-')} cops_near={raw.get('cops_nearby', '-')} "
            f"score_cops={sc.get('cops_killed', '-')} pts={sc.get('total_points', '-')} hits={sc.get('hits_landed', '-')}"
        )
    return "\n".join(lines)


def _axis_caption(st: Optional[WindowStats], key: str, title: str) -> str:
    if st is None:
        return title
    if key == "reward_score":
        return f"{title}\n({st.reward_mean:+.3f})"
    if key == "drive_speed_score":
        return f"{title}\n({st.drive_speed_kmh:.1f} km/h)" if st.drive_steps else f"{title}\n(no car)"
    if key == "on_road_score":
        return f"{title}\n({st.on_road_pct:.0f}%)" if st.drive_steps else f"{title}\n(no car)"
    if key == "lane_align_score":
        return f"{title}\n({st.lane_align_pct:.0f}%)" if st.drive_steps else f"{title}\n(no car)"
    if key == "road_centre_score":
        return f"{title}\n({st.road_centre_val:.2f})" if st.drive_steps else f"{title}\n(no car)"
    if key == "crash_free_score":
        return f"{title}\n({st.crashes} crashes)" if st.drive_steps else f"{title}\n(no car)"
    if key == "fwd_throttle_score":
        return f"{title}\n({st.fwd_throttle_pct:.0f}%)" if st.drive_steps else f"{title}\n(no car)"
    if key == "unstuck_score":
        return f"{title}\n({st.unstuck_pct:.0f}%)" if st.drive_steps else f"{title}\n(no car)"
    if key == "survival_score":
        return f"{title}\n({st.deaths} resets)"
    if key == "foot_speed_score":
        return f"{title}\n({st.foot_speed:.2f} m/s)"
    if key == "zones_score":
        return f"{title}\n(+{st.zones_gained})"
    if key == "accuracy_score":
        return f"{title}\n({st.accuracy_pct:.1f}%)"
    if key == "kills_score":
        return f"{title}\n({st.kills_per_min:.2f}/m)"
    if key == "cop_kills_score":
        return f"{title}\n({st.cop_kills_per_min:.2f}/m)"
    if key == "headshot_score":
        return f"{title}\n({st.headshot_pct:.0f}%)"
    if key == "fire_score":
        return f"{title}\n({st.fire_rate_pct:.0f}%)"
    if key == "discipline_score":
        return f"{title}\n({100 - st.miss_step_pct:.0f}% clean)"
    return f"{title}\n(ent {st.ent_coef:.3f})"


def draw_radar(
    fig: Any,
    slices: list[WindowStats],
    meta: dict[str, Any],
    mode: str,
    slices_spec: str,
    agents: Optional[list[AgentComparison]] = None,
) -> None:
    """Render the comprehensive spider chart + all-agent health & bottleneck diagnostics onto `fig`."""
    fig.clear()
    fig.patch.set_facecolor("#0E1117")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.05], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0], polar=True)
    panel = fig.add_subplot(gs[0, 1])

    ax.set_facecolor("#151B23")
    axes = axes_for_mode(mode)
    n = len(axes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], color="#7D8590", fontsize=8)
    ax.yaxis.grid(True, color="#2D333B", linestyle="--", linewidth=0.8)
    ax.xaxis.grid(True, color="#2D333B", linewidth=0.8)
    ax.spines["polar"].set_color("#3D444D")

    latest_slice = slices[0] if slices else None
    ax.tick_params(axis="x", pad=12)
    ax.set_xticks(angles)
    ax.set_xticklabels([_axis_caption(latest_slice, k, t) for k, t in axes], color="#E6EDF3", fontsize=8.8, fontweight="bold")

    for st in reversed(slices):
        vals = st.axis_values(axes)
        vals_closed = vals + [vals[0]]
        lbl = f"{st.label} [{st.start_ts}-{st.end_ts}, n={st.steps}]"
        ax.plot(angles_closed, vals_closed, color=st.color, alpha=st.alpha, linewidth=st.linewidth, label=lbl)
        ax.fill(angles_closed, vals_closed, color=st.color, alpha=st.fill_alpha)
        ax.scatter(angles, vals, color=st.color, alpha=st.alpha, s=22, zorder=5)

    verdict, v_color = trend_verdict(slices, mode=mode)
    ax.set_title(
        f"Agent Vitals Spider ({mode}, slices={slices_spec})\n"
        f"Center = 0 | Outer = Improved | Fades: 100% -> 60% -> 30%",
        color="#F0F6FC", fontsize=11, fontweight="bold", pad=18,
    )
    if slices:
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=1,
            frameon=True, facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3", fontsize=8.2,
        )

    panel.set_facecolor("#0E1117")
    panel.axis("off")
    y = 0.98
    panel.text(0.01, y, f"OVERALL ({mode}): {verdict}", color=v_color, fontsize=11.5, fontweight="bold", va="top")
    y -= 0.05
    raw = meta.get("raw") or {}
    sc = meta.get("score") or {}
    panel.text(
        0.01, y,
        f"Latest: {meta.get('latest_ts', '-')} | Stars: {raw.get('wanted_level', '-')}* | "
        f"Scoreboard: {sc.get('total_points', '-')} pts | Cops: {sc.get('cops_killed', '-')} | Hits: {sc.get('hits_landed', '-')}",
        color="#8B949E", fontsize=8.5, va="top", family="monospace",
    )
    y -= 0.06

    # All Agents Table (always visible regardless of current focus)
    if agents:
        panel.text(0.01, y, "ALL AGENTS HEALTH (Recent vs Earlier):", color="#F0F6FC", fontsize=9.5, fontweight="bold", va="top")
        y -= 0.04
        for ag in agents:
            r = ag.recent
            panel.text(0.01, y, ag.summary_line, color=ag.status_color, fontsize=8.0, va="top", family="monospace")
            y -= 0.036
            panel.text(
                0.03, y,
                f"loss AL/CL={r.actor_loss:+.2f}/{r.critic_loss:.2f} | ent={r.ent_coef:.3f} | bc={r.bc_loss:.3f} | aux={r.aux_loss:.3f} | ep_rew={ag.ep_rew_mean if ag.ep_rew_mean is not None else '-'}",
                color="#8B949E", fontsize=7.6, va="top", family="monospace",
            )
            y -= 0.042

        good, bad = diagnose_bottlenecks(agents)
        y -= 0.015
        if good:
            panel.text(0.01, y, "WHAT IS IMPROVING:", color="#00E676", fontsize=9.0, fontweight="bold", va="top")
            y -= 0.035
            for g in good:
                panel.text(0.03, y, f"+ {g}", color="#A5D6A7", fontsize=8.0, va="top", family="monospace")
                y -= 0.032
        if bad:
            y -= 0.01
            panel.text(0.01, y, "NOT IMPROVING / NEEDS WORK:", color="#FF5252", fontsize=9.0, fontweight="bold", va="top")
            y -= 0.035
            for b in bad:
                panel.text(0.03, y, f"! {b}", color="#EF9A9A", fontsize=8.0, va="top", family="monospace")
                y -= 0.032


def run(args: argparse.Namespace) -> None:
    import matplotlib

    if args.once or args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(__file__).resolve().parent.parent
    run_dir = Path(args.run) if Path(args.run).is_absolute() else root / args.run
    slices_spec = args.slices or f"0,{args.window},{2 * args.window}"

    if args.once:
        slices, meta = build_slices(run_dir, slices_spec=slices_spec, mode=args.mode, activity=args.activity)
        agents = compute_all_agents_health(run_dir)
        print(format_console_report(slices, meta, args.mode, agents=agents), flush=True)
        fig = plt.figure(figsize=(15.0, 8.2), dpi=120)
        draw_radar(fig, slices, meta, args.mode, slices_spec, agents=agents)
        out = Path(args.save) if args.save else (run_dir / "vitals_spider.png")
        fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[VITALS] saved snapshot chart to {out}", flush=True)
        return

    plt.ion()
    fig = plt.figure(figsize=(15.0, 8.2), dpi=110)
    try:
        fig.canvas.manager.set_window_title(f"GTA AI Live Vitals - {args.mode} ({slices_spec}m)")
    except Exception:
        pass
    last_refresh = 0.0
    while plt.fignum_exists(fig.number):
        now = time.monotonic()
        if now - last_refresh >= args.refresh:
            last_refresh = now
            try:
                slices, meta = build_slices(run_dir, slices_spec=slices_spec, mode=args.mode, activity=args.activity)
                agents = compute_all_agents_health(run_dir)
                print("\n" + format_console_report(slices, meta, args.mode, agents=agents), flush=True)
                draw_radar(fig, slices, meta, args.mode, slices_spec, agents=agents)
                fig.canvas.draw_idle()
            except OSError as exc:
                print(f"[VITALS] waiting for metrics file ({exc})", flush=True)
        plt.pause(0.25)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live dynamic spider chart & all-agent vitals monitor")
    ap.add_argument("--run", default="models/v2", help="Run folder containing gtav_sac_split_metrics.csv")
    ap.add_argument("--mode", default="all", help="Filter spider chart: all | driving | on_foot | shoot | fight | rogue")
    ap.add_argument("--activity", default="", help="Optional substring filter for activity_name, e.g. 'drive calm'")
    ap.add_argument("--slices", default="", help="Comma-separated minutes ago, e.g. '0,15,30' or '0,30,60' or '0,60,120'")
    ap.add_argument("--window", type=int, default=15, help="Shorthand slice width in minutes if --slices is omitted (default 15 -> 0,15,30)")
    ap.add_argument("--refresh", type=float, default=60.0, help="Refresh interval in seconds (default 60 = 1 minute)")
    ap.add_argument("--once", action="store_true", help="Print report + save one PNG and exit (no interactive window)")
    ap.add_argument("--save", default="", help="Output PNG path when using --once")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
