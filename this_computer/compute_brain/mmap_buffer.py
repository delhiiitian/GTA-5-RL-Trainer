"""Replay buffer that lives in files on disk instead of RAM.

The normal SB3 buffer reserves its full size (about 2 GB for 20 000 stacked frames, obs + next obs) the moment it is
created, and Windows counts that against the memory limit even while it is empty: two trainers, or a trainer plus a
game, then fail with 'MemoryError: Unable to allocate 1.00 GiB'. Here the big image arrays are memory-mapped files:
the operating system keeps the recently used parts in RAM (as reclaimable file cache) and the rest stays on disk, so
the process needs almost no committed memory. The files are also the saved buffer: closing and reopening the trainer
continues where it stopped, with no 2 GB pickle to write or read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from stable_baselines3.common.buffers import DictReplayBuffer


class MmapDictReplayBuffer(DictReplayBuffer):
    def __init__(
        self,
        buffer_size: int,
        observation_space: Any,
        action_space: Any,
        device: Any = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        mmap_dir: Optional[str] = None,
    ) -> None:
        # Build the (tiny) base object first; the real arrays are created below as files.
        super().__init__(
            1, observation_space, action_space, device=device, n_envs=n_envs,
            optimize_memory_usage=False, handle_timeout_termination=handle_timeout_termination,
        )
        if mmap_dir is None:
            raise ValueError("MmapDictReplayBuffer needs mmap_dir")
        self.dir = Path(mmap_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buffer_size = int(buffer_size)
        self.n_envs = n_envs
        shapes = {k: tuple(int(x) for x in self.obs_shape[k]) for k in self.obs_shape}
        dtypes = {k: np.dtype(observation_space[k].dtype).str for k in shapes}
        meta_path = self.dir / "meta.json"
        resume = False
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                resume = (
                    meta.get("buffer_size") == self.buffer_size and meta.get("shapes") == {k: list(v) for k, v in shapes.items()}
                    and meta.get("n_envs") == n_envs and meta.get("dtypes") == dtypes
                    and (self.dir / "small.npz").exists()
                    and all((self.dir / f"{p}_{k}.dat").exists() for k in shapes for p in ("obs", "next"))
                )
            except (OSError, ValueError):
                resume = False
        mode = "r+" if resume else "w+"
        self.observations = {}
        self.next_observations = {}
        for k, shp in shapes.items():
            full_shape = (self.buffer_size, n_envs, *shp)
            self.observations[k] = np.memmap(self.dir / f"obs_{k}.dat", dtype=dtypes[k], mode=mode, shape=full_shape)
            self.next_observations[k] = np.memmap(self.dir / f"next_{k}.dat", dtype=dtypes[k], mode=mode, shape=full_shape)
        act_dim = self.action_dim
        self.actions = np.zeros((self.buffer_size, n_envs, act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size, n_envs), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, n_envs), dtype=np.float32)
        self.timeouts = np.zeros((self.buffer_size, n_envs), dtype=np.float32)
        self.pos = 0
        self.full = False
        self._meta = {"buffer_size": self.buffer_size, "shapes": {k: list(v) for k, v in shapes.items()},
                      "n_envs": n_envs, "dtypes": dtypes}
        if resume:
            try:
                small = np.load(self.dir / "small.npz")
                self.actions[...] = small["actions"]
                self.rewards[...] = small["rewards"]
                self.dones[...] = small["dones"]
                self.timeouts[...] = small["timeouts"]
                self.pos = int(meta["pos"])
                self.full = bool(meta["full"])
            except Exception:
                self.pos, self.full = 0, False
        self.resumed = bool(resume and (self.pos > 0 or self.full))

    def flush(self) -> None:
        """Write everything needed to continue later (the image files are already on disk)."""
        for d in (self.observations, self.next_observations):
            for arr in d.values():
                arr.flush()
        tmp = self.dir / "small.tmp.npz"
        np.savez(tmp, actions=self.actions, rewards=self.rewards, dones=self.dones, timeouts=self.timeouts)
        tmp.replace(self.dir / "small.npz")
        meta = dict(self._meta, pos=int(self.pos), full=bool(self.full))
        (self.dir / "meta.json.tmp").write_text(json.dumps(meta), encoding="utf-8")
        (self.dir / "meta.json.tmp").replace(self.dir / "meta.json")


def read_replay_arrays(directory: Path | str) -> Optional[dict[str, Any]]:
    """Open a saved on-disk replay buffer READ-ONLY (never creates or truncates anything).

    Returns {"obs": {key: memmap}, "n": number of stored steps} or None. Used by the distillation and selector tools."""
    d = Path(directory)
    meta_path = d / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        size, n_envs = int(meta["buffer_size"]), int(meta["n_envs"])
        n = size if meta.get("full") else int(meta.get("pos", 0))
        obs = {}
        for k, shp in meta["shapes"].items():
            f = d / f"obs_{k}.dat"
            if not f.exists():
                return None
            obs[k] = np.memmap(f, dtype=meta["dtypes"][k], mode="r", shape=(size, n_envs, *shp))
        return {"obs": obs, "n": n, "size": size}
    except Exception:
        return None
