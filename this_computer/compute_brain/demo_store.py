"""Human demonstration steps, kept on disk and read in small pieces.

Layout: <dir>/{img,vec,nimg,nvec,act,rew,done,hist,nhist}.npy (plain .npy, opened with mmap_mode='r'), so a few thousand
demo steps cost almost no RAM: reading a batch touches only those rows, and the operating system drops them again.
New steps from the current session wait in a short in-memory list and are merged into the files on save().
`hist` / `nhist` are the memory input (the last decisions) the actor reads; demonstrations recorded before it existed are
read back with a zero memory.
"""

from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

KEYS = ("img", "vec", "nimg", "nvec", "act", "rew", "done", "hist", "nhist")
REQUIRED = KEYS[:7]


class DemoStore:
    # defaults used to fill the new action outputs when an older demonstration has fewer (the hold output ~ 0.5 s)
    ACTION_PAD = (-1.0, -1.0, -1.0, -1.0, -1.0, -0.13)

    def __init__(self, directory: Path, cap: int = 5000, vec_dim: Optional[int] = None, act_dim: Optional[int] = None,
                 activity0_index: Optional[int] = None, hist_shape: Optional[tuple] = None) -> None:
        self.dir = Path(directory)
        self.cap = int(cap)
        self.vec_dim = vec_dim
        self.act_dim = act_dim
        self.activity0_index = activity0_index  # old demos belong to the "mix" activity (slot 0)
        self.hist_shape = tuple(hist_shape) if hist_shape else (1, 1)  # (1, 1) = no memory input in this model
        self._disk: Optional[dict[str, np.ndarray]] = None
        self._disk_n = 0
        self._new: list[tuple[Any, ...]] = []
        self._open()

    # ------------------------------------------------------------------ reading
    def _open(self) -> None:
        self._disk, self._disk_n = None, 0
        if all((self.dir / f"{k}.npy").exists() for k in REQUIRED):
            try:
                disk = {k: np.load(self.dir / f"{k}.npy", mmap_mode="r") for k in REQUIRED}
                n = len(disk["act"])
                if all(len(disk[k]) == n for k in REQUIRED):
                    for k in ("hist", "nhist"):
                        f = self.dir / f"{k}.npy"
                        if f.exists():
                            arr = np.load(f, mmap_mode="r")
                            if len(arr) == n:
                                disk[k] = arr
                    self._disk, self._disk_n = disk, n
            except Exception:
                self._disk, self._disk_n = None, 0

    @property
    def count(self) -> int:
        return self._disk_n + len(self._new)

    @property
    def unsaved(self) -> int:
        return len(self._new)

    def _hist_of(self, obs: dict) -> np.ndarray:
        h = obs.get("hist")
        if h is None:
            return np.zeros(self.hist_shape, np.float32)
        return np.array(h, dtype=np.float32)

    def add(self, obs: dict, next_obs: dict, action: np.ndarray, reward: float, done: bool) -> None:
        self._new.append((
            np.array(obs["image"]), np.array(obs["vec"]), np.array(next_obs["image"]), np.array(next_obs["vec"]),
            np.asarray(action, dtype=np.float32).reshape(-1).copy(), np.float32(reward), bool(done),
            self._hist_of(obs), self._hist_of(next_obs),
        ))

    def _pad(self, row: tuple[Any, ...]) -> tuple[Any, ...]:
        """Demonstrations recorded with an older (smaller) observation / action layout still work: pad them."""
        img, vec, nimg, nvec, act, rew, done, hist, nhist = row
        if self.vec_dim is not None and len(vec) < self.vec_dim:
            def grow(v: np.ndarray) -> np.ndarray:
                out = np.zeros(self.vec_dim, dtype=np.float32)
                out[: len(v)] = v
                if self.activity0_index is not None and self.activity0_index >= len(v):
                    out[self.activity0_index] = 1.0
                return out

            vec, nvec = grow(vec), grow(nvec)
        if self.act_dim is not None and len(act) < self.act_dim:
            pad = [self.ACTION_PAD[i] if i < len(self.ACTION_PAD) else -1.0 for i in range(len(act), self.act_dim)]
            act = np.concatenate([np.asarray(act, np.float32), np.asarray(pad, np.float32)])
        return img, vec, nimg, nvec, act, rew, done, hist, nhist

    def _row(self, i: int) -> tuple[Any, ...]:
        if i < self._disk_n:
            d = self._disk
            vals = []
            for k in KEYS:
                if k in d:  # type: ignore[operator]
                    vals.append(np.array(d[k][i]))  # type: ignore[index]
                else:
                    vals.append(np.zeros(self.hist_shape, np.float32))  # recorded before the memory input existed
            return self._pad(tuple(vals))
        return self._pad(self._new[i - self._disk_n])

    def sample(self, n: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """A random batch: ({'image','vec'[,'hist']} stacked observations, actions)."""
        total = self.count
        idx = np.random.choice(total, size=min(n, total), replace=total < n)
        rows = [self._row(int(i)) for i in idx]
        obs = {"image": np.stack([r[0] for r in rows]), "vec": np.stack([r[1] for r in rows])}
        if self.hist_shape != (1, 1):
            obs["hist"] = np.stack([np.asarray(r[7], np.float32).reshape(self.hist_shape) for r in rows])
        return obs, np.stack([np.asarray(r[4], np.float32) for r in rows])

    def chunks(self, size: int = 128) -> Iterator[list[tuple[Any, ...]]]:
        """Every stored step, a small chunk at a time (each chunk is dropped by the caller before the next)."""
        for start in range(0, self.count, size):
            yield [self._row(i) for i in range(start, min(start + size, self.count))]

    # ------------------------------------------------------------------ writing
    def save(self) -> None:
        if not self._new:
            return
        total = self.count
        start = max(0, total - self.cap)
        keep = total - start
        tmp = self.dir.with_name(self.dir.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        first = self._row(start)
        shapes = {k: np.asarray(first[j]).shape for j, k in enumerate(KEYS)}
        dtypes = {k: np.asarray(first[j]).dtype for j, k in enumerate(KEYS)}
        out = {k: np.lib.format.open_memmap(tmp / f"{k}.npy", mode="w+", dtype=dtypes[k], shape=(keep, *shapes[k])) for k in KEYS}
        pos = 0
        for lo in range(start, total, 256):
            for i in range(lo, min(lo + 256, total)):
                row = self._row(i)
                for j, k in enumerate(KEYS):
                    out[k][pos] = row[j]
                pos += 1
        for arr in out.values():
            arr.flush()
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()  # Windows cannot rename a folder whose files are still mapped
        del out, arr, mm, row
        for old in (self._disk or {}).values():
            mm = getattr(old, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._disk = None  # release the old files so they can be replaced on Windows
        gc.collect()
        shutil.rmtree(self.dir, ignore_errors=True)
        os.replace(tmp, self.dir)
        self._new.clear()
        self._open()

    @staticmethod
    def import_npz(npz_path: Path, directory: Path) -> int:
        """Convert the older single-file format (gtav_demos_<mode>.npz) into the on-disk layout, one array at a time."""
        z = np.load(npz_path)
        directory.mkdir(parents=True, exist_ok=True)
        n = 0
        for k in REQUIRED:
            arr = z[k]
            n = len(arr)
            np.save(directory / f"{k}.npy", arr)
            del arr
        return n
