"""Distillation: merge all specialists (driving, on-foot, every skill agent) into ONE unified model.

The teachers are the saved agents. The data are the situations they already lived through (their on-disk replay buffers, which
include your demonstrations). For each situation the teacher's deterministic action is the label; the student is trained with
supervised learning to give the same action. The activity is part of the observation, so one network can do all of them.
Optionally follow with a short RL fine-tune. No game is needed to distil.

    python -m compute_brain.train_rl --mode distill          # writes gtav_sac_unified_latest.zip
    python -m compute_brain.train_rl --mode play --unified   # play with the unified model for every situation
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import SAC

from compute_brain.mmap_buffer import read_replay_arrays

UNIFIED_FILE = "gtav_sac_unified_latest.zip"


def _teacher_names(save_dir: Path) -> list[str]:
    names = []
    for p in sorted(save_dir.glob("gtav_sac_*_latest.zip")):
        n = p.name[len("gtav_sac_"):-len("_latest.zip")]
        if n and ".old_" not in n and n not in ("unified", "v2"):
            names.append(n)
    return names


def distill(save_dir: Path, device: str = "cuda", epochs: int = 4, batch: int = 128, max_per_teacher: int = 12000,
            lr: float = 3e-4) -> Optional[Path]:
    import torch as th

    from compute_brain.multi_policy import _new_sac, _SpaceStubEnv
    from compute_brain.train_rl import resolve_training_device, transfer_cnn_weights

    dev = resolve_training_device(device)
    names = _teacher_names(save_dir)
    if not names:
        print("[DISTILL] no trained agents found: train first.", flush=True)
        return None
    teachers: dict[str, SAC] = {n: SAC.load(str(save_dir / f"gtav_sac_{n}_latest.zip"), device=dev) for n in names}
    first = teachers[names[0]]
    stub = _SpaceStubEnv(first.observation_space, first.action_space)

    # ---- label the teachers' own situations with the teachers' own actions
    samples: list[tuple[str, int]] = []
    labels: list[np.ndarray] = []
    sources: dict[str, dict] = {}
    for n in names:
        rep = read_replay_arrays(save_dir / f"replay_{n}")
        if rep is None or rep["n"] < 32:
            print(f"[DISTILL] '{n}' has no recorded situations yet - skipped", flush=True)
            continue
        sources[n] = rep
        take = np.random.permutation(rep["n"])[:max_per_teacher]
        actor = teachers[n].actor
        actor.set_training_mode(False)
        for b in range(0, len(take), 256):
            rows = np.sort(take[b:b + 256])
            obs = {k: np.asarray(v[rows, 0]) for k, v in rep["obs"].items()}
            obs_t, _ = teachers[n].policy.obs_to_tensor(obs)
            with th.no_grad():
                act = actor(obs_t, deterministic=True).cpu().numpy()
            labels.append(act)
            samples.extend((n, int(r)) for r in rows)
        print(f"[DISTILL] teacher '{n}': {len(take)} situations labelled", flush=True)
    if not samples:
        print("[DISTILL] nothing to distil from (no replay data).", flush=True)
        return None
    y_all = np.concatenate(labels, axis=0).astype(np.float32)

    # ---- the student: same layout, starts from a teacher's vision weights
    fe_kw = getattr(first.policy, "features_extractor_kwargs", {})
    student = _new_sac(stub, dev, 100, batch, 4, 10, None, fe_kw.get("vision", "cnn"), int(fe_kw.get("frame_channels", 1)))
    src = save_dir / f"gtav_sac_{names[0]}_latest.zip"
    try:
        transfer_cnn_weights(src, student, freeze_cnn=False)
    except Exception:
        pass
    actor = student.actor
    opt = th.optim.Adam(actor.parameters(), lr=lr)
    actor.set_training_mode(True)
    n = len(samples)
    for ep in range(epochs):
        order = np.random.permutation(n)
        total, steps = 0.0, 0
        for b in range(0, n - batch + 1, batch):
            idx = order[b:b + batch]
            by_t: dict[str, list[int]] = {}
            for j in idx:
                by_t.setdefault(samples[j][0], []).append(int(j))
            obs_parts: dict[str, list[np.ndarray]] = {}
            ys: list[np.ndarray] = []
            for t, js in by_t.items():
                rows = [samples[j][1] for j in js]
                for k, v in sources[t]["obs"].items():
                    obs_parts.setdefault(k, []).append(np.asarray(v[rows, 0]))
                ys.append(y_all[js])
            obs = {k: np.concatenate(v, axis=0) for k, v in obs_parts.items()}
            obs_t, _ = student.policy.obs_to_tensor(obs)
            target = th.as_tensor(np.concatenate(ys, axis=0), device=student.device)
            loss = th.nn.functional.mse_loss(actor(obs_t, deterministic=True), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu())
            steps += 1
        print(f"[DISTILL] epoch {ep + 1}/{epochs}  mean squared action error = {total / max(1, steps):.4f}", flush=True)
    path = save_dir / UNIFIED_FILE
    tmp = path.with_name(path.stem + ".saving.zip")
    student.save(str(tmp))
    tmp.replace(path)
    print(f"[DISTILL] unified model saved: {path}  (teachers: {', '.join(sources)})", flush=True)
    return path
