"""Calibration report for the reward matrix, from what was really played (telemetry_log.csv, written while training).

    python -m compute_brain.matrix_report [--log models/rl_checkpoints/telemetry_log.csv] [--column mix]

It replays every recorded decision through the matrix and prints
  * the reward per second of YOUR play versus the AGENT's play, in a vehicle and on foot (a good matrix pays what you do more than what the agent does)
  * which rows carry the reward (a row above 40 % of everything dominates the agent's behaviour) and which switched-on rows never fired (dead weights)
  * how you actually played (speed, road distance, running speed ...), so the full-speed / distance numbers of the rows can be set from real behaviour
  * what is missing: situations that never occurred in the data (no police, no water, no head shots ...), so those rows cannot be judged yet
Nothing is changed automatically: the report ends with concrete suggestions you apply in reward_matrix.csv.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from compute_brain.reward_matrix import ROW_BY_KEY, RewardMatrix
from shared.telemetry_schema import FIELDS

DOMINANT = 0.40


def analyse(log_path: Path, matrix_path: Optional[Path] = None, column: Optional[str] = None, min_rows: int = 30) -> dict[str, Any]:
    import pandas as pd

    df = pd.read_csv(log_path, low_memory=False)
    if len(df) < min_rows:
        return {"rows": len(df), "enough": False}
    m = RewardMatrix(matrix_path if matrix_path and Path(matrix_path).exists() else None)
    m.path = None  # never write while analysing
    df["dt"] = pd.to_numeric(df["dt"], errors="coerce").fillna(0.3).clip(0.02, 30)
    secs: dict[tuple[str, str], float] = defaultdict(float)
    total: dict[tuple[str, str], float] = defaultdict(float)
    contrib: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    fired: dict[str, int] = defaultdict(int)
    prev_veh: Optional[bool] = None
    prev_t = None
    for rec in df.to_dict("records"):
        raw = {k: rec[k] for k in FIELDS if k in rec and rec[k] == rec[k]}
        raw["zone"] = rec.get("zone") if rec.get("zone") == rec.get("zone") else None
        veh = bool(raw.get("in_vehicle", 1))
        t = rec.get("t")
        if prev_t is not None and t == t and prev_t == prev_t and (float(t) - float(prev_t)) > 20.0:
            m.reset()  # a pause in the recording (restart, reset): start the episode state over
        prev_t = t
        col = column or (rec.get("column") if isinstance(rec.get("column"), str) and rec.get("column") else "mix")
        r, parts = m.evaluate(raw, col, float(rec["dt"]))
        who = "human" if int(rec.get("human") or 0) else "agent"
        key = (who, "vehicle" if veh else "foot")
        secs[key] += float(rec["dt"])
        total[key] += r
        for k, v in parts.items():
            contrib[key][k] += v
            fired[k] += 1
        prev_veh = veh
    out: dict[str, Any] = {"rows": len(df), "enough": True, "groups": {}, "dominant": [], "dead_rows": [], "column": column or "(each row's own)"}
    for key in secs:
        mins = secs[key] / 60.0
        out["groups"][key] = {"minutes": mins, "per_second": total[key] / max(secs[key], 1e-6), "top": sorted(contrib[key].items(), key=lambda kv: -abs(kv[1]))[:8]}
        mag = sum(abs(v) for v in contrib[key].values()) or 1.0
        for k, v in contrib[key].items():
            if abs(v) / mag > DOMINANT and secs[key] > 120:
                out["dominant"].append((key, k, abs(v) / mag))
    cols_used = set(df["column"].dropna().astype(str)) if "column" in df else set()
    on_rows: set[str] = set()
    for c in (cols_used or {column or "mix"}):
        on_rows |= {k for k, w in m.weights_for(c).items() if w}
    out["dead_rows"] = sorted(k for k in on_rows if k in ROW_BY_KEY and ROW_BY_KEY[k].kind != "info" and fired.get(k, 0) == 0)
    # how the human really played
    stats: dict[str, Any] = {}
    hv = df[(df.get("human", 0) == 1) & (df.get("in_vehicle", 1) == 1)] if "human" in df else df.iloc[0:0]
    hf = df[(df.get("human", 0) == 1) & (df.get("in_vehicle", 1) == 0)] if "human" in df else df.iloc[0:0]
    if len(hv):
        stats["human driving km/h (median, p80)"] = tuple(np.round(np.nanpercentile(hv["speed"].astype(float) * 3.6, [50, 80]), 1))
        stats["human road_dist m (median, p80)"] = tuple(np.round(np.nanpercentile(hv["road_dist"].astype(float), [50, 80]), 1))
        stats["human on the road (share)"] = round(float((hv["on_road"].astype(float) > 0.5).mean()), 2)
    if len(hf):
        stats["human running m/s (median, p80)"] = tuple(np.round(np.nanpercentile(hf["ped_speed"].astype(float), [50, 80]), 1))
    out["stats"] = stats
    # situations that never happened: those rows cannot be judged from this data
    def seen(col: str, pred) -> bool:
        return col in df and bool(pred(pd.to_numeric(df[col], errors="coerce").fillna(0)).any())

    absent = []
    for label, col, pred in (("police stars", "wanted_level", lambda s: s > 0), ("swimming / water", "in_water", lambda s: s > 0),
                             ("head shots", "headshot_hits", lambda s: s.diff().fillna(0) > 0), ("crashes", "crashed", lambda s: s > 0),
                             ("being hurt", "player_health", lambda s: s.diff().fillna(0) < 0), ("deaths", "is_dead", lambda s: s > 0),
                             ("fire", "on_fire", lambda s: s > 0), ("arrests", "is_busted", lambda s: s > 0)):
        if not seen(col, pred):
            absent.append(label)
    out["absent"] = absent
    return out


def format_report(res: dict[str, Any]) -> str:
    if not res.get("enough"):
        return f"[REPORT] only {res.get('rows', 0)} recorded decisions - play and train a few minutes first (telemetry_log.csv)."
    L = [f"=== reward matrix report ({res['rows']} decisions, matrix column: {res['column']}) ===", ""]
    L.append("Reward per second of play (a good matrix pays YOUR play more than the agent's):")
    for (who, where), g in sorted(res["groups"].items()):
        L.append(f"  {who:5s} {where:8s} {g['minutes']:6.1f} min   {g['per_second']:+.3f} / s")
    for where in ("vehicle", "foot"):
        h, a = res["groups"].get(("human", where)), res["groups"].get(("agent", where))
        if h and a and h["minutes"] > 1 and a["minutes"] > 1:
            ok = h["per_second"] > a["per_second"]
            L.append(f"  -> {where}: human {'>' if ok else '<='} agent  {'OK' if ok else 'WARN: the matrix does not prefer what you do - check the rows below'}")
    L.append("")
    for key, g in sorted(res["groups"].items()):
        if g["minutes"] < 1:
            continue
        L.append(f"Largest contributions, {key[0]} {key[1]}:")
        for k, v in g["top"][:6]:
            L.append(f"    {k:22s} {v:+9.1f}")
    if res["dominant"]:
        L += ["", "DOMINANT rows (more than 40 % of all reward of a group: the agent will chase only this):"]
        L += [f"    {k[0]} {k[1]}: {row} = {share:.0%}  -> lower its weight or raise the others" for k, row, share in res["dominant"]]
    if res["dead_rows"]:
        L += ["", "Rows switched ON in the profiles in use that NEVER fired in this data (they do nothing yet): " + ", ".join(res["dead_rows"][:25])]
    if res["stats"]:
        L += ["", "How you played (use these to set the norms of the rows):"]
        L += [f"    {k}: {v}" for k, v in res["stats"].items()]
    if res["absent"]:
        L += ["", "NOT in the data, so these rows cannot be judged yet: " + ", ".join(res["absent"]) + ". Play those situations (or let the agent meet them) and run this report again."]
    sug = []
    st = res["stats"]
    if "human driving km/h (median, p80)" in st:
        sug.append(f"speed_kmh: you drive about {st['human driving km/h (median, p80)'][1]:.0f} km/h at p80; weight x norm 100 gives that speed a reward of about "
                   f"{st['human driving km/h (median, p80)'][1] / 100:.2f} x weight per second.")
    if res["dominant"]:
        sug.append("lower the weight of the dominant rows above (for example by a third) in reward_matrix.csv.")
    if res["dead_rows"]:
        sug.append("check the dead rows: either the situation never happened, or the field is not sent by the Game PC script (see the doctor).")
    if sug:
        L += ["", "Suggestions:"] + [f"    - {s}" for s in sug]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Reward matrix calibration report")
    ap.add_argument("--log", default="models/rl_checkpoints/telemetry_log.csv")
    ap.add_argument("--matrix", default="models/rl_checkpoints/reward_matrix.csv")
    ap.add_argument("--column", default=None, help="replay everything with this profile (default: each row's own)")
    a = ap.parse_args()
    if not Path(a.log).exists():
        print(f"[REPORT] {a.log} not found. It is written while training runs (restart training with the current version, play, then run this).")
        return 1
    print(format_report(analyse(Path(a.log), Path(a.matrix), a.column)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
