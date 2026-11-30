"""One-shot repair for a COLLAPSED policy: an agent whose steering output is stuck at one corner (for example +0.9 = always 'D' = driving in
circles) is given a neutral actor output again, without losing what it learned to SEE.

What is reset: the last layer of the actor (mean + spread of the action) and the entropy coefficient (exploration strength).
What is kept: the CNN, the shared layers of the actor and the critics, the replay memory and your demonstrations. Your recorded driving
(demos_<mode>) lives on disk, not in the weights: right after the reset the actor copies it for a few hundred steps, so it starts as YOU.

    python -m compute_brain.reset_actor --run models/v2 --mode driving      (stop the trainer first)

A backup of the checkpoint is written next to it (gtav_sac_<mode>_latest.before_reset_<time>.zip).
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # numpy and torch each bring an OpenMP runtime: without this Windows stops with 'OMP: Error #15'

import argparse
import math
import shutil
import time
from pathlib import Path


def reset_head_inplace(model, ent_coef: float = 0.3) -> None:
    """Neutral steering / throttle output again (small random weights, spread ~1) and a fresh exploration coefficient."""
    import torch as th

    actor = model.actor
    with th.no_grad():
        th.manual_seed(0)
        actor.mu.weight.normal_(0.0, 0.01)
        actor.mu.bias.zero_()
        actor.log_std.weight.normal_(0.0, 0.01)
        actor.log_std.bias.zero_()
        if getattr(model, "log_ent_coef", None) is not None:
            model.log_ent_coef.data.fill_(math.log(ent_coef))


def reset(run: Path, mode: str, ent_coef: float = 0.3, bc_steps: int = 800) -> Path:
    import compute_brain.rl_features  # noqa: F401  (registers the custom policy classes)
    from compute_brain.multi_policy import load_sac_with_upgrade

    path = run / f"gtav_sac_{mode}_latest.zip"
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    free = shutil.disk_usage(run).free
    need = 2.2 * path.stat().st_size  # the backup + the new checkpoint (+ headroom)
    if free < need:
        raise SystemExit(f"NOT ENOUGH DISK SPACE on the drive of {run}: {free / 1e9:.2f} GB free, {need / 1e9:.2f} GB needed (backup + new checkpoint). "
                         "Free some space first; a save that runs out of disk would damage the checkpoint.")
    backup = path.with_name(f"{path.stem}.before_reset_{time.strftime('%Y%m%d_%H%M%S')}.zip")
    shutil.copy2(path, backup)
    model, _ = load_sac_with_upgrade(path, device="cpu", buffer_size=64, shift_pad=2)
    reset_head_inplace(model, ent_coef)
    if bc_steps > 0:
        _copy_demos(model, run, mode, bc_steps)
    # the saved optimiser still holds the moments of the OLD (collapsed) output layer: start it fresh
    model.actor.optimizer = model.policy.optimizer_class(model.actor.parameters(), lr=model.lr_schedule(1), **model.policy.optimizer_kwargs)
    model.save(str(path))
    print(f"[RESET] {mode}: actor output layer and entropy coefficient reset (ent_coef={ent_coef}). Backup: {backup.name}")
    return backup


def _copy_demos(model, run: Path, mode: str, steps: int) -> None:
    """Right after the reset the actor copies YOUR recorded driving (demos_<mode>) for `steps` small steps, so it starts as you, not neutral."""
    import numpy as np
    import torch as th

    from compute_brain.demo_store import DemoStore

    sp = model.observation_space
    ddir = run / f"demos_{mode}"
    ds = DemoStore(ddir, cap=15000, vec_dim=sp["vec"].shape[0], act_dim=6, activity0_index=29,
                   hist_shape=sp["hist"].shape if "hist" in sp.spaces else None)
    if ds.count < 32:
        print(f"[RESET] only {ds.count} demonstration steps in {ddir}: skipping the copy-the-human step")
        return
    dev = "cuda" if th.cuda.is_available() else "cpu"
    model.policy.to(dev)
    model.policy.set_training_mode(True)

    def batch(n):
        obs, acts = ds.sample(n)
        for k in ("rwd", "tele"):
            if k in sp.spaces and k not in obs:
                obs[k] = np.zeros((len(acts),) + sp[k].shape, np.float32)  # demonstrations carry no reward breakdown / critic-only data
        ot, _ = model.policy.obs_to_tensor(obs)
        return ot, th.as_tensor(acts, device=next(model.actor.parameters()).device)

    def score(n=256):
        ot, tgt = batch(n)
        with th.no_grad():
            pred = model.actor(ot, deterministic=True)
        return float(th.nn.functional.mse_loss(pred, tgt)), pred.cpu().numpy(), tgt.cpu().numpy()

    opt = th.optim.Adam(model.actor.parameters(), lr=3e-4)  # a fresh optimiser: the saved one has its state on the CPU
    mse0, _, _ = score()
    for i in range(steps):
        ot, tgt = batch(128)
        loss = th.nn.functional.mse_loss(model.actor(ot, deterministic=True), tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i + 1) % 200 == 0:
            print(f"[RESET] copying your driving: step {i + 1}/{steps} loss {float(loss):.3f}", flush=True)
    model.policy.set_training_mode(False)
    mse1, pred, tgt = score()
    c = lambda j: float(np.corrcoef(pred[:, j], tgt[:, j])[0, 1]) if pred[:, j].std() > 1e-6 and tgt[:, j].std() > 1e-6 else float("nan")
    print(f"[RESET] copy of your driving: error {mse0:.3f} -> {mse1:.3f};  steering match {c(0):+.2f}, throttle match {c(1):+.2f}  (1.00 = identical to you)")
    model.policy.to("cpu")


def main() -> None:
    ap = argparse.ArgumentParser(description="Reset the action head of a collapsed agent (keeps its vision)")
    ap.add_argument("--run", default="models/v2")
    ap.add_argument("--mode", default="driving", help="driving | on_foot | fight | shoot")
    ap.add_argument("--ent-coef", type=float, default=0.3)
    ap.add_argument("--bc-steps", type=int, default=800, help="steps of copying your recorded driving right after the reset (0 = start neutral)")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    run = Path(args.run) if Path(args.run).is_absolute() else root / args.run
    reset(run, args.mode, args.ent_coef, args.bc_steps)


if __name__ == "__main__":
    main()
