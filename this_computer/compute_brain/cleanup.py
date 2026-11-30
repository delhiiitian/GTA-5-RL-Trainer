"""Automatic clean-up of stale model files so the disk does not fill up.

Runs when training starts, after every conversion / replay save, and when training ends.
Only files that match the patterns below are ever touched; the CURRENT checkpoints, replay buffers, logs and
json settings are never deleted.

    periodic checkpoints   gtav_<algo>_v2_<steps>_steps.zip            keep the newest N   (default 3)
    converted-agent saves  gtav_sac_<agent>_latest.old_<stamp>.zip      keep the newest N per agent
    old replay buffers     gtav_sac_<agent>_replay.old_<stamp>.pkl      keep 0 (their format is gone: unusable)
    old metric logs        gtav_*metrics.old_<stamp>.csv               keep the newest N
    legacy single replay   gtav_sac_v2_replay.pkl                       removed once split agents exist (unused)
    leftovers              *.tmp older than an hour

Standalone:  python -m compute_brain.cleanup --dir models/rl_checkpoints [--keep 3] [--dry-run]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Any, Iterable, Optional

_BUSY_SEC = 60.0  # a file modified this recently is probably being written: never touch it


def _mb(n: int) -> str:
    return f"{n / 1048576:.0f} MB"


def _newest_first(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def cleanup_checkpoints(
    save_dir: Path | str,
    keep: int = 3,
    keep_replay_backups: int = 0,
    remove_unused_legacy_replay: bool = True,
    protect: Iterable[Path | str] = (),
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Delete stale files in `save_dir`, keeping the newest `keep` of each family. Returns what was removed."""
    d = Path(save_dir)
    result: dict[str, Any] = {"deleted": [], "freed_bytes": 0, "kept": [], "errors": []}
    if not d.is_dir():
        return result
    keep = max(1, int(keep))
    keep_replay_backups = max(0, int(keep_replay_backups))
    protected = {Path(p).resolve() for p in protect if p}
    now = time.time()

    def is_protected(p: Path) -> bool:
        return p.resolve() in protected or (now - p.stat().st_mtime) < _BUSY_SEC

    to_delete: list[tuple[Path, str]] = []

    def family(pattern: str, keep_n: int, label: str, group_by: Optional[int] = None) -> None:
        rx = re.compile(pattern)
        groups: dict[str, list[Path]] = {}
        for p in d.iterdir():
            m = rx.match(p.name)
            if m and p.is_file():
                groups.setdefault(m.group(group_by) if group_by else "", []).append(p)
        for files in groups.values():
            ordered = _newest_first(files)
            for p in ordered[:keep_n]:
                result["kept"].append(p.name)
            for p in ordered[keep_n:]:
                if not is_protected(p):
                    to_delete.append((p, label))

    family(r"^gtav_(?:sac|ppo)_v2_\d+_steps\.zip$", keep, "old periodic checkpoint")
    family(r"^gtav_sac_(\w+?)_latest\.old_\d{8}_\d{6}\.zip$", keep, "old converted-agent save", group_by=1)
    family(r"^gtav_sac_(\w+?)_replay\.old_\d{8}_\d{6}\.pkl$", keep_replay_backups, "unusable old replay buffer", group_by=1)
    family(r"^gtav_\w*metrics\.old_\d{8}_\d{6}\.csv$", keep, "old metrics log")

    for p in [*d.glob("*.tmp"), *d.glob("*.saving.zip"), *d.glob("*.tmp.npz")]:
        if p.is_file() and (now - p.stat().st_mtime) > 3600.0 and not is_protected(p):
            to_delete.append((p, "leftover temp file"))

    # The legacy single-policy replay buffer is dead weight once the split agents exist and are newer than it.
    legacy = d / "gtav_sac_v2_replay.pkl"
    split_models = [d / "gtav_sac_driving_latest.zip", d / "gtav_sac_on_foot_latest.zip"]
    if (
        remove_unused_legacy_replay
        and legacy.exists()
        and any(m.exists() and m.stat().st_mtime > legacy.stat().st_mtime for m in split_models)
        and not is_protected(legacy)
    ):
        to_delete.append((legacy, "unused single-policy replay buffer"))

    # Once an agent's replay buffer lives on disk (replay_<agent>/ folder), its old RAM-format pickle is never read again.
    for agent in ("driving", "on_foot"):
        pkl = d / f"gtav_sac_{agent}_replay.pkl"
        meta = d / f"replay_{agent}" / "meta.json"
        if pkl.exists() and meta.exists() and not is_protected(pkl):
            to_delete.append((pkl, "old in-RAM replay buffer (replaced by the on-disk one)"))

    for p, label in to_delete:
        try:
            size = p.stat().st_size
            if not dry_run:
                p.unlink()
            result["deleted"].append((p.name, size, label))
            result["freed_bytes"] += size
        except OSError as exc:  # locked by another process (antivirus, a still-running trainer): try next time
            result["errors"].append((p.name, str(exc)))
    if verbose and (result["deleted"] or result["errors"]):
        verb = "Would delete" if dry_run else "Deleted"
        print(f"[CLEANUP] {verb} {len(result['deleted'])} stale file(s), freed {_mb(result['freed_bytes'])}:", flush=True)
        for name, size, label in result["deleted"]:
            print(f"          - {name} ({_mb(size)}, {label})", flush=True)
        for name, err in result["errors"]:
            print(f"          ! could not delete {name}: {err}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Delete stale model checkpoints / replay buffers")
    ap.add_argument("--dir", default="models/rl_checkpoints")
    ap.add_argument("--keep", type=int, default=3, help="newest files to keep per family")
    ap.add_argument("--keep-replay-backups", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    r = cleanup_checkpoints(a.dir, keep=a.keep, keep_replay_backups=a.keep_replay_backups, dry_run=a.dry_run)
    if not r["deleted"]:
        print("[CLEANUP] nothing to delete")


if __name__ == "__main__":
    main()
