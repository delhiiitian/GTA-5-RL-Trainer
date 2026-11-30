"""Remove the DUPLICATED demonstration copies from a saved replay buffer.

Older versions copied every recorded demonstration into the replay buffer again at each trainer start, with empty critic data (tele = 0, rwd = 0).
After a few restarts most of the buffer was such copies (70 % in models/v2/replay_driving). The trainer no longer does that; this tool cleans
buffers that were already filled that way. Real steps (real tele) are kept in their original order.

    python -m compute_brain.clean_replay --run models/v2 --mode driving        (stop the trainer first)

It writes the cleaned buffer to a NEW folder, checks it, and only then swaps the folders; the old one stays as replay_<mode>.before_clean
(delete it yourself when you are happy). It needs free disk space of about the size of the buffer (it refuses to start without).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK = 512


def folder_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.glob("*") if f.is_file())


def clean(run: Path, mode: str) -> None:
    src = run / f"replay_{mode}"
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    size, n_envs = int(meta["buffer_size"]), int(meta["n_envs"])
    shapes, dtypes = meta["shapes"], meta["dtypes"]
    filled = size if meta.get("full") else int(meta.get("pos", 0))
    if filled == 0:
        print("[CLEAN] the buffer is empty: nothing to do")
        return
    free, need = shutil.disk_usage(run).free, folder_size(src) + 300_000_000
    if free < need:
        raise SystemExit(f"NOT ENOUGH DISK SPACE: {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed for the cleaned copy. Free some space first.")

    def mm(folder: Path, prefix: str, k: str, mode_: str, rows: int):
        return np.memmap(folder / f"{prefix}_{k}.dat", dtype=dtypes[k], mode=mode_, shape=(rows, n_envs, *shapes[k]))

    tele = mm(src, "obs", "tele", "r", size)[:filled, 0]
    rwd = mm(src, "obs", "rwd", "r", size)[:filled, 0] if "rwd" in shapes else None
    real = np.abs(np.asarray(tele)).sum(axis=1) > 0
    if rwd is not None:
        real |= np.abs(np.asarray(rwd)).sum(axis=1) > 0
    keep = np.nonzero(real)[0]
    del tele, rwd  # release the mappings (Windows cannot rename a folder whose files are mapped)
    gc.collect()
    print(f"[CLEAN] {mode}: {filled} steps, {filled - len(keep)} are copies without critic data -> keeping {len(keep)}")
    if len(keep) == filled:
        print("[CLEAN] nothing to remove")
        return

    dst = run / f"replay_{mode}.cleaning"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    small = np.load(src / "small.npz")
    for k in shapes:
        for prefix in ("obs", "next"):
            a = mm(src, prefix, k, "r", size)
            b = mm(dst, prefix, k, "w+", size)
            for i in range(0, len(keep), CHUNK):
                idx = keep[i:i + CHUNK]
                b[i:i + len(idx)] = a[idx]
            b.flush()
            del a, b
    new_small = {}
    for name in ("actions", "rewards", "dones", "timeouts"):
        full = np.zeros_like(small[name])
        full[:len(keep)] = small[name][keep]
        new_small[name] = full
    small.close()
    np.savez(dst / "small.npz", **new_small)
    new_meta = dict(meta, pos=int(len(keep)) % size, full=bool(len(keep) >= size))
    (dst / "meta.json").write_text(json.dumps(new_meta), encoding="utf-8")

    # verify the copy before swapping: row 0 and the last kept row must equal the source rows
    a, b = mm(src, "obs", "vec", "r", size), mm(dst, "obs", "vec", "r", size)
    assert np.array_equal(a[keep[0]], b[0]) and np.array_equal(a[keep[-1]], b[len(keep) - 1]), "verification failed: the old buffer is untouched"
    del a, b
    gc.collect()
    old = run / f"replay_{mode}.before_clean"
    if old.exists():
        shutil.rmtree(old)
    src.rename(old)
    dst.rename(src)
    print(f"[CLEAN] done. New buffer: {len(keep)} steps. The old one is kept as {old.name} (delete it to free {folder_size(old) / 1e9:.1f} GB).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Remove duplicated demonstration copies from a replay buffer")
    ap.add_argument("--run", default="models/v2")
    ap.add_argument("--mode", default="driving", help="driving | on_foot | fight | shoot")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    run = Path(args.run) if Path(args.run).is_absolute() else root / args.run
    clean(run, args.mode)


if __name__ == "__main__":
    main()
