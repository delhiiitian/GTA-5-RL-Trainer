"""Tests for live_vitals dynamic --slices spider chart, all-agent health, and bottleneck diagnostics."""

from __future__ import annotations

import csv
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path

from compute_brain.live_vitals import (
    ALL_AXES,
    axes_for_mode,
    build_slices,
    compute_all_agents_health,
    diagnose_bottlenecks,
    format_console_report,
    parse_slices,
    run,
    trend_verdict,
)


def _write_metrics(csv_path: Path, rows: list[dict[str, object]]) -> None:
    cols = [
        "timestamp", "mode", "activity_name", "human", "reward_raw", "steer", "throttle", "fire",
        "ped_speed", "speed_kmh", "on_road", "heading_diff", "road_dist", "crashed", "stuck_steps",
        "zones_visited", "shots_fired", "hit_events", "veh_hit_events", "kills", "cops_killed",
        "headshot_kills", "terminated", "matrix_top", "ent_coef", "actor_loss", "critic_loss",
        "bc_loss", "aux_loss", "n_updates", "agent_ep_rew_mean", "hold_sec_done",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_parse_slices_dynamic_intervals_and_fades() -> None:
    s30 = parse_slices("0,30,60")
    assert [(lo, hi) for lo, hi, *_ in s30] == [(0.0, 30.0), (30.0, 60.0), (60.0, 90.0)]
    assert [r[3] for r in s30] == [1.0, 0.6, 0.3]

    s4 = parse_slices("0,10,20,30")
    assert len(s4) == 4 and s4[0][3] == 1.0 and s4[-1][3] == 0.3


def test_all_modes_slices_exclude_human_detect_driving_and_combat_progress(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 1, 30, 0)
    rows: list[dict[str, object]] = []
    shots = hits = kills = c_kills = zones = 0

    def add_drv(offset_min: float, count: int, *, rew: float, spd: float, thr: float, on_road: str, hdg: float, crash: bool, stuck: int) -> None:
        for i in range(count):
            t = t0 + timedelta(minutes=offset_min, seconds=i * 15)
            rows.append({
                "timestamp": t.isoformat(timespec="seconds"), "mode": "driving", "activity_name": "drive calm",
                "human": "", "reward_raw": rew, "steer": 0.0, "throttle": thr, "fire": -1.0,
                "ped_speed": 0.0, "speed_kmh": spd, "on_road": on_road, "heading_diff": hdg, "road_dist": 1.0 if on_road == "True" else 15.0,
                "crashed": str(crash and i % 3 == 0), "stuck_steps": stuck, "zones_visited": zones,
                "shots_fired": shots, "hit_events": hits, "veh_hit_events": 0, "kills": kills, "cops_killed": c_kills,
                "headshot_kills": 0, "terminated": "False", "matrix_top": "speed_kmh:+0.2", "ent_coef": 0.1,
                "actor_loss": -1.0, "critic_loss": 0.2, "bc_loss": 0.05, "aux_loss": 0.08, "n_updates": 200 + len(rows),
                "agent_ep_rew_mean": 5.0, "hold_sec_done": 1.0,
            })

    def add_shoot(offset_min: float, count: int, *, rew: float, hit_every: int, kill_every: int, ped_spd: float, ent: float, missed: bool, human: str = "") -> None:
        nonlocal shots, hits, kills, c_kills, zones
        for i in range(count):
            t = t0 + timedelta(minutes=offset_min, seconds=i * 15 + 5)
            shots += 2
            if hit_every > 0 and i % hit_every == 0:
                hits += 1
            if kill_every > 0 and i % kill_every == 0:
                kills += 1
                c_kills += 1
            if i == count - 1 and not human:
                zones += 1
            rows.append({
                "timestamp": t.isoformat(timespec="seconds"), "mode": "shoot", "activity_name": "rogue agent",
                "human": human, "reward_raw": rew, "steer": 0.0, "throttle": 0.5, "fire": 0.8,
                "ped_speed": ped_spd, "speed_kmh": "", "on_road": "False", "heading_diff": 0.0, "road_dist": 0.0,
                "crashed": "False", "stuck_steps": 0, "zones_visited": zones,
                "shots_fired": shots, "hit_events": hits, "veh_hit_events": 0, "kills": kills, "cops_killed": c_kills,
                "headshot_kills": 0, "terminated": "False",
                "matrix_top": "shots_missed:-0.5" if missed else "cops_killed:+3.0",
                "ent_coef": ent, "actor_loss": -2.0, "critic_loss": 0.3, "bc_loss": 0.04, "aux_loss": 0.07,
                "n_updates": 300 + len(rows), "agent_ep_rew_mean": 1.0, "hold_sec_done": 1.0,
            })

    # 60-90m ago (slice 60m): slow off-road reversing + weak shooting
    add_drv(2.0, 20, rew=-0.4, spd=4.0, thr=-0.3, on_road="False", hdg=75.0, crash=True, stuck=10)
    add_shoot(4.0, 20, rew=-0.5, hit_every=10, kill_every=0, ped_spd=0.6, ent=0.22, missed=True)
    # 30-60m ago (slice 30m): moderate progress
    add_drv(32.0, 20, rew=0.0, spd=22.0, thr=0.5, on_road="True", hdg=25.0, crash=False, stuck=0)
    add_shoot(34.0, 20, rew=-0.1, hit_every=4, kill_every=4, ped_spd=1.6, ent=0.14, missed=True)
    # 0-30m ago (Now): faster clean on-road driving + better shooting + fake bad human steps (excluded)
    add_drv(62.0, 20, rew=+0.3, spd=45.0, thr=0.8, on_road="True", hdg=5.0, crash=False, stuck=0)
    add_shoot(64.0, 20, rew=+0.25, hit_every=2, kill_every=2, ped_spd=2.8, ent=0.06, missed=False)
    add_shoot(68.0, 10, rew=-4.0, hit_every=0, kill_every=0, ped_spd=0.0, ent=0.25, missed=True, human="True")

    _write_metrics(tmp_path / "gtav_sac_split_metrics.csv", rows)

    slices, meta = build_slices(tmp_path, slices_spec="0,30,60", mode="all")
    assert len(slices) == 3
    assert [s.alpha for s in slices] == [1.0, 0.6, 0.3]
    ax = axes_for_mode("all")
    assert ax == ALL_AXES
    assert sum(slices[0].axis_values(ax)) > sum(slices[1].axis_values(ax)) > sum(slices[2].axis_values(ax))
    assert slices[0].drive_speed_kmh > slices[1].drive_speed_kmh > slices[2].drive_speed_kmh
    assert slices[0].on_road_pct == 100.0 and slices[2].on_road_pct == 0.0

    verdict, _ = trend_verdict(slices, mode="all")
    assert verdict.startswith("IMPROVING")

    agents = compute_all_agents_health(tmp_path)
    modes = {a.mode: a for a in agents}
    assert set(modes) == {"driving", "shoot"}
    assert modes["driving"].status == "IMPROVING"
    assert modes["shoot"].status == "IMPROVING"
    good, bad = diagnose_bottlenecks(agents)
    assert good and isinstance(bad, list)

    txt = format_console_report(slices, meta, "all", agents=agents)
    assert "All Agents (Recent vs Earlier)" in txt and "driving" in txt and "shoot" in txt

    out_png = tmp_path / "all_0_30_60.png"
    run(Namespace(run=str(tmp_path), mode="all", activity="", slices="0,30,60", window=15, refresh=60.0, once=True, save=str(out_png)))
    assert out_png.exists() and out_png.stat().st_size > 10_000
