"""Train an agent OFFLINE on all your recorded driving / playing (imitation learning), as often as you like.

It uses every demonstration it can find: the run's own demos_<mode> folder plus (optionally) the demos of older runs. The agent's actor is fitted to
what you pressed in those situations. Each call goes over the data several times (epochs), measures itself on pieces of your recordings that it never
trained on (validation), keeps the best state and saves it only if it really got better. Run it again and it continues from where it stopped.

    python -m compute_brain.train_on_demos --run models/v2                                (all agents, stop trainer first)
    python -m compute_brain.train_on_demos --run models/v2 --mode shoot                   (just one agent)
    python -m compute_brain.train_on_demos --run models/v2 --mode driving --epochs 12 --extra models/rl_checkpoints
    python -m compute_brain.train_on_demos --run models/v2 --mode driving --reset-head     (also resets a collapsed steering output first)

What the report means: 'val error' is the squared difference between the agent's action and yours on recordings it has not seen (lower = better;
'baseline' is the error of always guessing your average). 'match' is the correlation with what you pressed (1.00 = identical).
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # numpy and torch each bring an OpenMP runtime: without this Windows stops with 'OMP: Error #15'

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

KEYS_NEEDED = ("img", "vec", "act")
VEC_IN_VEHICLE = 4
WALL_SLOTS = (21, 22)          # free distance ahead / side with more room: older recordings hold other values there
BLOCK = 40                     # validation pieces are blocks of 40 consecutive steps (neighbouring frames are almost identical)
DIM_WEIGHT = np.array([1.0, 1.0, 0.3, 0.3, 0.3, 0.3], np.float32)  # driving: steer, throttle matter most; secondary outputs less
COMBAT_DIM_WEIGHT = np.array([1.0, 1.0, 1.0, 1.0, 0.3, 0.3], np.float32)  # shoot / fight: aim yaw, move, aim pitch, fire/punch all matter
FOOT_DIM_WEIGHT = np.array([1.0, 1.0, 0.5, 0.6, 0.5, 0.3], np.float32)
FOOT_MODES = ("on_foot", "shoot", "fight")
CORE_MODES = ("driving", "on_foot", "shoot", "fight")


def _dim_weights(mode: str) -> np.ndarray:
    if mode in ("shoot", "fight"):
        return COMBAT_DIM_WEIGHT
    if mode == "driving":
        return DIM_WEIGHT
    return FOOT_DIM_WEIGHT


def _discover_modes(run_dir: Path) -> list[str]:
    """Every saved agent checkpoint `<run_dir>/gtav_sac_<mode>_latest.zip`, core modes first."""
    found: set[str] = set()
    for p in sorted(run_dir.glob("gtav_sac_*_latest.zip")):
        name = p.name
        if ".old_" in name or ".before_" in name:
            continue
        mode = name[len("gtav_sac_"):-len("_latest.zip")]
        if mode and mode not in ("unified", "v2"):
            found.add(mode)
    ordered = [m for m in CORE_MODES if m in found]
    ordered.extend(sorted(found - set(CORE_MODES)))
    return ordered


def _running_trainer() -> bool:
    try:
        import psutil

        for p in psutil.process_iter(["cmdline"]):
            cmd = " ".join(p.info.get("cmdline") or [])
            if "compute_brain.train_rl" in cmd or "compute_brain/train_rl" in cmd:
                return True
    except Exception:
        pass
    return False


class Source:
    """One demos_<mode> folder, read lazily (memory-mapped)."""

    def __init__(self, folder: Path, mode: str) -> None:
        self.folder = folder
        self.arr = {k: np.load(folder / f"{k}.npy", mmap_mode="r") for k in KEYS_NEEDED}
        self.hist = np.load(folder / "hist.npy", mmap_mode="r") if (folder / "hist.npy").exists() else None
        n = len(self.arr["act"])
        in_veh = np.asarray(self.arr["vec"][:, VEC_IN_VEHICLE]) >= 0.5
        ok = in_veh if mode == "driving" else ~in_veh   # a foot skill never learns from steps taken in a vehicle, driving only from those
        self.rows = np.nonzero(ok)[0]
        self.n_total, self.n_used = n, len(self.rows)
        blocks = self.rows // BLOCK
        self.is_val = (blocks % 7) == 3


def _batch(sources: list[Source], picks: list[tuple[int, int]], model, vec_dim: int, hist_shape, neutral: bool):
    import torch as th

    imgs, vecs, acts, hists = [], [], [], []
    for si, row in picks:
        s = sources[si]
        imgs.append(np.array(s.arr["img"][row]))
        v = np.array(s.arr["vec"][row], np.float32)
        if len(v) < vec_dim:
            v = np.concatenate([v, np.zeros(vec_dim - len(v), np.float32)])
        if neutral:
            v[WALL_SLOTS[0]], v[WALL_SLOTS[1]] = 1.0, 0.0  # "free ahead, no side preference": old recordings never had wall data
        vecs.append(v)
        a = np.array(s.arr["act"][row], np.float32)
        if len(a) < 6:
            a = np.concatenate([a, np.full(6 - len(a), -1.0, np.float32)])
        acts.append(a)
        if hist_shape is not None:
            hists.append(np.array(s.hist[row], np.float32) if s.hist is not None else np.zeros(hist_shape, np.float32))
    obs = {"image": np.stack(imgs), "vec": np.stack(vecs)}
    sp = model.observation_space.spaces
    if hist_shape is not None:
        obs["hist"] = np.stack(hists)
    for k in ("rwd", "tele"):
        if k in sp:
            obs[k] = np.zeros((len(picks),) + sp[k].shape, np.float32)  # recordings carry no reward breakdown / critic-only data
    ot, _ = model.policy.obs_to_tensor(obs)
    dev = next(model.actor.parameters()).device
    return ot, th.as_tensor(np.stack(acts), device=dev)


def _train_one(args: argparse.Namespace, mode: str, required: bool = True) -> bool:
    import torch as th

    import compute_brain.rl_features  # noqa: F401  (registers the custom policy classes)
    from compute_brain.multi_policy import load_sac_with_upgrade

    root = Path(__file__).resolve().parent.parent
    run_dir = Path(args.run) if Path(args.run).is_absolute() else root / args.run
    path = run_dir / f"gtav_sac_{mode}_latest.zip"
    if not path.exists():
        if required:
            raise SystemExit(f"{path} does not exist")
        print(f"[DEMOS] skipping {mode}: {path.name} does not exist", flush=True)
        return False
    need = 2.2 * path.stat().st_size
    free = shutil.disk_usage(run_dir).free
    if free < need:
        raise SystemExit(f"NOT ENOUGH DISK SPACE: {free / 1e9:.2f} GB free, {need / 1e9:.2f} GB needed (backup + new checkpoint)")

    folders = [run_dir / f"demos_{mode}"] + [(Path(e) if Path(e).is_absolute() else root / e) / f"demos_{mode}" for e in args.extra]
    sources = []
    for f in folders:
        if (f / "act.npy").exists() and (f / "vec.npy").exists() and (f / "img.npy").exists():
            s = Source(f, mode)
            print(f"[DEMOS] {f}: {s.n_total} steps, {s.n_used} usable for {mode}", flush=True)
            sources.append(s)
    if not sources or sum(s.n_used for s in sources) < 64:
        if required:
            raise SystemExit("Not enough usable demonstrations for this agent.")
        print(f"[DEMOS] skipping {mode}: fewer than 64 usable steps", flush=True)
        return False

    train = [(i, int(r)) for i, s in enumerate(sources) for r, v in zip(s.rows, s.is_val) if not v]
    val = [(i, int(r)) for i, s in enumerate(sources) for r, v in zip(s.rows, s.is_val) if v]
    if not val:
        all_rows = [(i, int(r)) for i, s in enumerate(sources) for r in s.rows]
        train = [x for idx, x in enumerate(all_rows) if idx % 7 != 3]
        val = [x for idx, x in enumerate(all_rows) if idx % 7 == 3]
    print(f"[DEMOS] ({mode}) training on {len(train)} steps, validating on {len(val)} steps you recorded in other places/moments", flush=True)

    dev = "cuda" if th.cuda.is_available() else "cpu"
    model, upgraded = load_sac_with_upgrade(path, device="cpu", buffer_size=64, shift_pad=2)
    if args.reset_head:
        from compute_brain.reset_actor import reset_head_inplace

        reset_head_inplace(model, args.ent_coef)
        model.actor.optimizer = model.policy.optimizer_class(
            model.actor.parameters(), lr=model.lr_schedule(1), **model.policy.optimizer_kwargs
        )
        print(f"[BC] ({mode}) the output layer and actor optimizer were reset first", flush=True)
    sp = model.observation_space.spaces
    vec_dim = sp["vec"].shape[0]
    hist_shape = sp["hist"].shape if "hist" in sp else None
    model.policy.to(dev)
    model.policy.set_training_mode(True)
    lr = max(args.lr, 2e-4) if (upgraded or args.reset_head) else args.lr
    opt = th.optim.Adam(model.actor.parameters(), lr=lr)
    dw = _dim_weights(mode)
    w = th.as_tensor(dw, device=dev)

    def evaluate():
        model.policy.set_training_mode(False)
        preds, tgts = [], []
        with th.no_grad():
            for lo in range(0, len(val), 128):
                ot, tgt = _batch(sources, val[lo:lo + 128], model, vec_dim, hist_shape, not args.keep_wall_slots)
                preds.append(model.actor(ot, deterministic=True).cpu().numpy())
                tgts.append(tgt.cpu().numpy())
        model.policy.set_training_mode(True)
        p, t = np.concatenate(preds), np.concatenate(tgts)
        err = float((((p - t) ** 2) * dw).sum(1).mean() / dw.sum())
        base = float(((t - t.mean(0)) ** 2 * dw).sum(1).mean() / dw.sum())
        corr = [float(np.corrcoef(p[:, j], t[:, j])[0, 1]) if p[:, j].std() > 1e-6 and t[:, j].std() > 1e-6 else float("nan") for j in range(4)]
        return err, base, corr, p, t

    err0, base, corr0, p0, t0 = evaluate()
    extra_c0 = f" pitch {corr0[2]:+.2f} fire {corr0[3]:+.2f}" if mode in ("shoot", "fight") else ""
    print(f"[BC] ({mode}) before: val error {err0:.3f} (baseline {base:.3f}), match steer {corr0[0]:+.2f} throttle {corr0[1]:+.2f}{extra_c0}", flush=True)
    best = (err0, {k: v.detach().cpu().clone() for k, v in model.actor.state_dict().items()}, 0)
    rng = np.random.default_rng(int(time.time()))
    bad = 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        tot, nb = 0.0, 0
        for lo in range(0, len(order), args.batch):
            picks = [train[i] for i in order[lo:lo + args.batch]]
            if len(picks) < 8:
                continue
            ot, tgt = _batch(sources, picks, model, vec_dim, hist_shape, not args.keep_wall_slots)
            pred = model.actor(ot, deterministic=True)
            loss = (((pred - tgt) ** 2) * w).mean()
            opt.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(model.actor.parameters(), 5.0)
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        err, base, corr, p, t = evaluate()
        flag = ""
        if err < best[0] - 1e-4:
            best = (err, {k: v.detach().cpu().clone() for k, v in model.actor.state_dict().items()}, epoch)
            bad, flag = 0, "  <- best so far"
        else:
            bad += 1
        extra_c = f" pitch {corr[2]:+.2f} fire {corr[3]:+.2f}" if mode in ("shoot", "fight") else ""
        print(f"[BC] ({mode}) epoch {epoch}/{args.epochs}: train loss {tot / max(nb, 1):.3f} | val error {err:.3f} | match steer {corr[0]:+.2f} throttle {corr[1]:+.2f}{extra_c} "
              f"| {time.time() - t_start:.0f}s{flag}", flush=True)
        if bad >= args.patience:
            print(f"[BC] ({mode}) no improvement for {args.patience} epochs: stopping (it would only memorise the recordings)", flush=True)
            break

    model.actor.load_state_dict(best[1])
    with th.no_grad():
        # Tighten exploration noise after supervised BC so live rollouts follow the learned policy instead of ~0.9 Gaussian jitter
        model.actor.log_std.weight.mul_(0.25)
        model.actor.log_std.bias.fill_(-1.2)
        if getattr(model, "log_ent_coef", None) is not None:
            import math
            model.log_ent_coef.data.fill_(math.log(0.1))
    model.policy.set_training_mode(False)
    err, base, corr, p, t = evaluate()
    print(f"[BC] ({mode}) best epoch {best[2]}: val error {err0:.3f} -> {err:.3f} (baseline {base:.3f}); match steer {corr0[0]:+.2f} -> {corr[0]:+.2f}, throttle {corr0[1]:+.2f} -> {corr[1]:+.2f}", flush=True)
    print(f"[BC] ({mode}) steering to the right (>0.15): you {100 * (t[:, 0] > 0.15).mean():.0f}% | agent {100 * (p[:, 0] > 0.15).mean():.0f}%   "
          f"to the left (<-0.15): you {100 * (t[:, 0] < -0.15).mean():.0f}% | agent {100 * (p[:, 0] < -0.15).mean():.0f}%", flush=True)
    if best[2] == 0 and not args.reset_head and not upgraded:
        print(f"[BC] ({mode}) it did not get better than it was: NOT saved (the checkpoint is unchanged)", flush=True)
        return False
    model.policy.to("cpu")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.before_bc_{stamp}.zip")
    if path.exists():
        shutil.copy2(path, backup)
    for old in sorted(path.parent.glob(f"{path.stem}.before_bc_*.zip"))[:-2]:
        old.unlink()  # only the last two backups are kept
    model.actor.optimizer = model.policy.optimizer_class(model.actor.parameters(), lr=model.lr_schedule(1), **model.policy.optimizer_kwargs)
    model.save(str(path))
    msg_bak = f" (backup {backup.name})" if backup.exists() else ""
    print(f"[BC] ({mode}) saved {path.name}{msg_bak}. Run it again to continue; start the trainer when you are happy.", flush=True)
    return True


def run(args: argparse.Namespace) -> None:
    if _running_trainer():
        raise SystemExit("The trainer is running: close it first (it owns the checkpoint).")
    root = Path(__file__).resolve().parent.parent
    run_dir = Path(args.run) if Path(args.run).is_absolute() else root / args.run
    raw_mode = (getattr(args, "mode", "all") or "all").strip()
    if raw_mode.lower() == "all":
        modes = _discover_modes(run_dir)
        if not modes:
            raise SystemExit(f"No agent checkpoints found in {run_dir}")
        print(f"[DEMOS] training ALL modes found in {run_dir}: {', '.join(modes)}", flush=True)
        trained = [m for m in modes if _train_one(args, m, required=False)]
        print(f"[DEMOS] finished all modes (saved: {', '.join(trained) if trained else 'none — already optimal or <64 steps'})", flush=True)
        return
    _train_one(args, raw_mode, required=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline imitation training on all your recordings")
    ap.add_argument("--run", default="models/v2")
    ap.add_argument("--mode", default="all", help="all | driving | on_foot | shoot | fight (or any skill checkpoint name)")
    ap.add_argument("--extra", nargs="*", default=[], help="more run folders whose demos_<mode> are used too, e.g. models/rl_checkpoints")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without a better validation error")
    ap.add_argument("--reset-head", action="store_true", help="reset the steering / throttle output layer first (for a policy collapsed to one corner)")
    ap.add_argument("--ent-coef", type=float, default=0.3)
    ap.add_argument("--keep-wall-slots", action="store_true", help="do not neutralise the two wall-sensor inputs of old recordings")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
