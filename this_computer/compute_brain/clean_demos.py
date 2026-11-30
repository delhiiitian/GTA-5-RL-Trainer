"""Remove demonstration steps that do not belong to a skill, from the saved demonstrations of one agent.

The shoot agent got driving steps (in a vehicle) in its demonstrations, because the shoot activity used to route everything to the shoot agent
(fixed now). Those steps teach 'drive at 60 km/h' (and no shooting) to the shooter. This drops every step recorded while in a vehicle.

    python -m compute_brain.clean_demos --run models/v2 --mode shoot --drop-vehicle        (stop the trainer first)

A copy of the old folder is kept as demos_<mode>.before_clean. Needs free disk space about twice the size of the folder (it checks).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

KEYS = ("img", "vec", "nimg", "nvec", "act", "rew", "done", "hist", "nhist")
VEC_IN_VEHICLE = 4  # slot 4 of the vector observation


def clean(run: Path, mode: str) -> None:
    d = run / f"demos_{mode}"
    if not d.exists():
        raise SystemExit(f"{d} does not exist")
    size = sum(f.stat().st_size for f in d.glob("*.npy"))
    free = shutil.disk_usage(run).free
    if free < 2.2 * size:
        raise SystemExit(f"NOT ENOUGH DISK SPACE: {free / 1e9:.2f} GB free, {2.2 * size / 1e9:.2f} GB needed")
    vec = np.load(d / "vec.npy", mmap_mode="r")
    keep = np.asarray(vec[:, VEC_IN_VEHICLE]) < 0.5
    n, k = len(keep), int(keep.sum())
    print(f"[CLEAN] demos_{mode}: {n} steps, {n - k} were recorded in a vehicle -> keeping {k}")
    del vec
    if k == n:
        print("[CLEAN] nothing to remove")
        return
    if k == 0:
        raise SystemExit("every step was recorded in a vehicle: refusing to delete them all (move them by hand if you really want that)")
    old = run / f"demos_{mode}.before_clean"
    if old.exists():
        shutil.rmtree(old)
    shutil.copytree(d, old)
    for key in KEYS:
        f = d / f"{key}.npy"
        if not f.exists():
            continue
        arr = np.load(f)
        if len(arr) != n:
            continue
        tmp = d / f"{key}.tmp.npy"
        np.save(tmp, arr[keep])
        del arr
        tmp.replace(f)
    print(f"[CLEAN] done: {k} steps left. The old folder is kept as {old.name}.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Drop demonstration steps recorded in a vehicle (for a foot skill)")
    ap.add_argument("--run", default="models/v2")
    ap.add_argument("--mode", default="shoot")
    ap.add_argument("--drop-vehicle", action="store_true", required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    clean(Path(args.run) if Path(args.run).is_absolute() else root / args.run, args.mode)


if __name__ == "__main__":
    main()
