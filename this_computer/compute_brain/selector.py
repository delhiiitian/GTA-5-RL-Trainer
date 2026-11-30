"""Learned activity selector: looks at the screen + the game numbers and decides WHICH activity fits the situation.

Training data = everything that was ever recorded with an activity chosen on the Game PC (replay buffers of every agent and
the demonstration stores): the observation carries the chosen activity as a one-hot, which is the label. The activity inputs
are hidden from the selector, so it has to recognise the situation itself. At play time (`--auto-activity`) it proposes an
activity only when it is confident for several decisions in a row, and only while the Game PC says "mix" (a human choice wins).

    python -m compute_brain.train_rl --mode selector            # train it from the recorded data
    python -m compute_brain.train_rl --mode play --auto-activity
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from compute_brain.mmap_buffer import read_replay_arrays
from shared.activities import ACTIVITY_SLOTS

VEC_BASE_DIM = 29  # indices 29 .. 29 + ACTIVITY_SLOTS hold the activity one-hot (see remote_gtav_env.build_vec_obs)
SELECTOR_FILE = "selector.pt"


def _build_net(vec_dim: int, in_channels: int = 4, height: int = 84, width: int = 160):
    import torch as th
    from torch import nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(), nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten(),
            )
            with th.no_grad():
                n = self.cnn(th.zeros(1, in_channels, height, width)).shape[1]
            self.img = nn.Sequential(nn.Linear(n, 256), nn.ReLU())
            self.vec = nn.Sequential(nn.Linear(vec_dim, 64), nn.ReLU())
            self.out = nn.Sequential(nn.Linear(320, 128), nn.ReLU(), nn.Linear(128, ACTIVITY_SLOTS))

        def forward(self, image, vec):  # image uint8 (N,4,84,160), vec (N, vec_dim)
            x = self.img(self.cnn(image.float() / 255.0))
            return self.out(th.cat([x, self.vec(vec)], dim=1))

    return Net()


def _hide_activity(vec: np.ndarray) -> np.ndarray:
    v = np.array(vec, dtype=np.float32, copy=True)
    v[..., VEC_BASE_DIM:VEC_BASE_DIM + ACTIVITY_SLOTS] = 0.0
    return v


def collect_samples(save_dir: Path, max_per_class: int = 4000) -> tuple[list[tuple[Any, int]], dict[int, int]]:
    """References (array, row) -> label for every recorded step that has a real activity (slot > 0)."""
    refs: list[tuple[Any, int, int]] = []
    counts: dict[int, int] = {}
    sources: list[tuple[Any, np.ndarray]] = []
    for d in sorted(save_dir.glob("replay_*")):
        rep = read_replay_arrays(d)
        if rep is None or rep["n"] == 0:
            continue
        sources.append((rep["obs"], np.arange(rep["n"])))
    out: list[tuple[Any, int, int]] = []
    for obs, rows in sources:
        vec = np.asarray(obs["vec"][rows, 0, :])
        act = vec[:, VEC_BASE_DIM:VEC_BASE_DIM + ACTIVITY_SLOTS]
        label = act.argmax(axis=1)
        has = act.max(axis=1) > 0.5
        for r, lab, ok in zip(rows, label, has):
            if ok and lab > 0 and counts.get(int(lab), 0) < max_per_class:
                counts[int(lab)] = counts.get(int(lab), 0) + 1
                out.append((obs, int(r), int(lab)))
    return out, counts  # type: ignore[return-value]


def train_selector(save_dir: Path, device: str = "cuda", epochs: int = 6, batch: int = 128, lr: float = 3e-4) -> Optional[Path]:
    import torch as th

    refs, counts = collect_samples(save_dir)
    if len({c for c in counts}) < 2:
        print(f"[SELECTOR] needs recordings of at least 2 different activities (found: {counts or 'none'}). "
              f"Teach them with F11 first.", flush=True)
        return None
    dev = th.device(device if (device != "cuda" or th.cuda.is_available()) else "cpu")
    vec_dim = int(refs[0][0]["vec"].shape[2])
    ch, hh, ww = (int(x) for x in refs[0][0]["image"].shape[2:])
    net = _build_net(vec_dim, ch, hh, ww).to(dev)
    opt = th.optim.Adam(net.parameters(), lr=lr)
    weights = th.zeros(ACTIVITY_SLOTS, device=dev)
    total = float(sum(counts.values()))
    for k, c in counts.items():
        weights[k] = total / (len(counts) * c)  # balanced classes: a rare activity counts as much as a common one
    n = len(refs)
    print(f"[SELECTOR] training on {n} recorded steps of {len(counts)} activities {counts}", flush=True)
    for ep in range(epochs):
        order = np.random.permutation(n)
        loss_sum, correct = 0.0, 0
        for b in range(0, n - batch + 1, batch):
            items = [refs[int(i)] for i in order[b:b + batch]]
            img = th.as_tensor(np.stack([o["image"][r, 0] for o, r, _ in items]), device=dev)
            vec = th.as_tensor(_hide_activity(np.stack([o["vec"][r, 0] for o, r, _ in items])), device=dev)
            y = th.as_tensor([lab for _, _, lab in items], device=dev)
            logits = net(img, vec)
            loss = th.nn.functional.cross_entropy(logits, y, weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach().cpu()) * len(items)
            correct += int((logits.argmax(1) == y).sum().detach().cpu())
        seen = max(1, (n // batch) * batch)
        print(f"[SELECTOR] epoch {ep + 1}/{epochs}  loss={loss_sum / seen:.3f}  accuracy={correct / seen:.1%}", flush=True)
    path = save_dir / SELECTOR_FILE
    tmp = path.with_name(path.name + ".tmp")
    th.save({"state": net.state_dict(), "vec_dim": vec_dim, "image_shape": (ch, hh, ww), "classes": sorted(counts), "time": time.time()}, tmp)
    tmp.replace(path)
    print(f"[SELECTOR] saved {path}", flush=True)
    return path


class SelectorRunner:
    """Play-time use: propose an activity when confident for `patience` decisions in a row (hysteresis against flicker)."""

    def __init__(self, path: Path, device: str = "cpu", min_conf: float = 0.7, patience: int = 3) -> None:
        import torch as th

        self.th = th
        blob = th.load(path, map_location="cpu", weights_only=False)
        shape = tuple(blob.get("image_shape", (4, 84, 160)))
        self.net = _build_net(int(blob["vec_dim"]), int(shape[0]), int(shape[1]), int(shape[2]))
        self.net.load_state_dict(blob["state"])
        self.dev = th.device(device if (device != "cuda" or th.cuda.is_available()) else "cpu")
        self.net.to(self.dev).eval()
        self.classes = set(int(c) for c in blob.get("classes", []))
        self.min_conf = float(min_conf)
        self.patience = int(patience)
        self._cand = -1
        self._streak = 0

    def propose(self, obs: dict[str, np.ndarray]) -> Optional[int]:
        th = self.th
        with th.no_grad():
            img = th.as_tensor(obs["image"][None], device=self.dev)
            vec = th.as_tensor(_hide_activity(obs["vec"])[None], device=self.dev)
            prob = th.softmax(self.net(img, vec), dim=1)[0]
        conf, idx = float(prob.max()), int(prob.argmax())
        if conf < self.min_conf or idx not in self.classes:
            self._cand, self._streak = -1, 0
            return None
        if idx == self._cand:
            self._streak += 1
        else:
            self._cand, self._streak = idx, 1
        return idx if self._streak >= self.patience else None
