"""Split-policy SAC: one specialist agent per game mode, all trained simultaneously in ONE play session.

Every step the current mode is read from live telemetry (`route_mode`), the matching agent chooses
the action, and the transition is stored in *that agent's* replay buffer and trained on its own.
You never have to switch anything by hand: when the character gets into a car the driving agent takes
over, when it gets out the on-foot agent takes over, and both keep learning during the same run.

Mode-switch semantics (important for correct credit assignment):
* A switch ends the acting agent's "episode" (stored as a terminal transition), so e.g. the -25 early
  car-exit penalty lands on the *driving* agent that caused it and the +35 boarding bonus lands on the
  *on-foot* agent that earned it. The game itself is NOT reset on a switch.
* A real environment end (crash, stuck, timeout) resets the game as before.

Adding a new mode later (aircraft, boat, ...): add a name to `MODES`, extend `route_mode` with the
telemetry flag for it (RLTelemetry.cs currently has no aircraft flag) and add its reward branch in
`reward_engine.py`. Nothing else in the trainer changes.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

from compute_brain.demo_store import DemoStore
from compute_brain.mmap_buffer import MmapDictReplayBuffer
from compute_brain.rl_features import AsymmetricSACPolicy, GTAFeaturesExtractor
from compute_brain.train_rl import resolve_training_device, transfer_cnn_weights

MODE_DRIVING = "driving"
MODE_ON_FOOT = "on_foot"
MODES: tuple[str, ...] = (MODE_DRIVING, MODE_ON_FOOT)


def route_mode(raw: Optional[dict[str, Any]], prev: Optional[str] = None) -> str:
    """Which specialist should act, from raw telemetry (boats count as driving; swimming as on-foot)."""
    if not raw:
        return prev or MODE_DRIVING
    return MODE_DRIVING if bool(raw.get("in_vehicle", True)) else MODE_ON_FOOT


def _recovering(env: Any) -> bool:
    """True while the trainer itself is in the 'find a vehicle' activity (the recovery after losing the car). The Game PC menu keeps
    showing the chosen activity then, so its name cannot be used."""
    try:
        act = env.registry.get(getattr(env, "_activity_id", 0))
        return bool(act is not None and str(act.name).lower().startswith("find"))
    except Exception:
        return False


def pick_agent(env: Any, raw: Optional[dict[str, Any]], prev: Optional[str] = None) -> str:
    """Which agent acts: the chosen activity's OWN skill agent if it has one, else driving / on-foot by situation."""
    reg = getattr(env, "registry", None)
    if reg is not None:
        act = reg.get(getattr(env, "_activity_id", 0))
        if act is not None and act.agent not in ("", "auto"):
            if act.agent in ("shoot", "fight") and raw and bool(raw.get("in_vehicle", False)):
                return MODE_DRIVING  # a driving step inside the shoot activity must not be stored as a shooting example
            return act.agent
    return route_mode(raw, prev if prev in MODES else None)


class _SpaceStubEnv(gym.Env):
    """Gives SB3 the observation/action spaces; the real env is driven by our own loop."""

    def __init__(self, observation_space: spaces.Space, action_space: spaces.Space) -> None:
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed=None, options=None):  # pragma: no cover - never called
        raise NotImplementedError

    def step(self, action):  # pragma: no cover - never called
        raise NotImplementedError


DEMO_MAX = 15000  # human demonstration steps kept per agent (saved to gtav_demos_<mode>.npz, reloaded on every start)


def _demo_dir(save_dir: Path, mode: str) -> Path:
    return save_dir / f"demos_{mode}"


def _batch(obs: Any) -> Any:
    if isinstance(obs, dict):
        return {k: np.asarray(v)[None] for k, v in obs.items()}
    return np.asarray(obs)[None]


def _valid_zip(path: Path) -> bool:
    import zipfile

    try:
        if path.stat().st_size < 5_000_000:  # a real agent checkpoint is ~130 MB; tiny files are cut-off saves
            return False
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None and any(n.endswith("policy.pth") for n in z.namelist())
    except Exception:
        return False


def _find_donor(save_dir: Path, mode: str) -> Optional[Path]:
    """A readable checkpoint whose vision CNN can seed a replacement agent: the other agent first, then backups."""
    others = [_model_path(save_dir, m) for m in MODES if m != mode]
    backups = sorted(
        [p for pat in ("gtav_sac_*_latest.old_*.zip", "gtav_*_v2_*_steps.zip", "gtav_sac_v2_latest.zip") for p in save_dir.glob(pat)],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    for cand in others + backups:
        if cand.exists() and _valid_zip(cand):
            return cand
    return None


def _atomic_save(model: Any, path: Path) -> None:
    """Write to a temporary file first: a crash in the middle can no longer leave a cut-off checkpoint behind."""
    tmp = path.with_name(path.stem + ".saving.zip")
    model.save(str(tmp))
    os.replace(tmp, path)


def _mmap_dir(save_dir: Path, mode: str) -> Path:
    return save_dir / f"replay_{mode}"


def _model_path(save_dir: Path, mode: str) -> Path:
    return save_dir / f"gtav_sac_{mode}_latest.zip"


def _replay_path(save_dir: Path, mode: str) -> Path:
    return save_dir / f"gtav_sac_{mode}_replay.pkl"


class ModeAgent:
    """One SAC specialist with its own replay buffer and episode statistics."""

    ASYNC = False  # train_multi switches it on: the gradient steps then run in a background thread while the game / picture is awaited

    def __init__(
        self,
        mode: str,
        model: SAC,
        learning_starts: int,
        train_freq: int,
        gradient_steps: int,
        batch_size: int,
    ) -> None:
        self.mode = mode
        self.model = model
        self.learning_starts = int(learning_starts)
        self.train_freq = max(1, int(train_freq))
        self.gradient_steps = max(1, int(gradient_steps))
        self.batch_size = int(batch_size)
        self.steps = int(model.num_timesteps)
        self.episodes = 0
        self.cur_ret = 0.0
        self.cur_len = 0
        self.ep_rets: deque[float] = deque(maxlen=100)
        self.ep_lens: deque[int] = deque(maxlen=100)
        self.human_pos: set[int] = set()  # replay-buffer slots that hold human demonstrations
        self.demos: Optional[DemoStore] = None  # on-disk human demonstration steps (set by load_demos)
        self.bc_weight = 0.0
        self.bc_batch = 128
        self.human_steps = 0
        self.aux_weight = 0.0
        self.aux_head: Optional[Any] = None
        self.aux_opt: Optional[Any] = None
        self.aux_loss = float("nan")
        self._rounds = 0
        model.set_logger(configure(None, []))
        self.lock = threading.RLock()  # guards the model + replay buffer between the playing loop and the learner thread
        self._wake = threading.Event()
        self._owed = 0                 # learning rounds waiting for the learner thread
        self._worker: Optional[threading.Thread] = None
        self.train_error = ""

    def act(self, obs: Any, action_space: spaces.Box) -> np.ndarray:
        if self.steps < self.learning_starts:
            return action_space.sample()
        with self.lock:
            action, _ = self.model.predict(obs, deterministic=False)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def store(self, obs: Any, next_obs: Any, action: np.ndarray, reward: float, done: bool, timeout: bool,
              human: bool = False) -> None:
        with self.lock:
            self._store(obs, next_obs, action, reward, done, timeout, human)

    def _store(self, obs: Any, next_obs: Any, action: np.ndarray, reward: float, done: bool, timeout: bool, human: bool) -> None:
        slot = int(self.model.replay_buffer.pos)
        if human:
            self.human_pos.add(slot)
            self.human_steps += 1
            if self.demos is not None:
                self.demos.add(obs, next_obs, action, float(reward), bool(done))
        else:
            self.human_pos.discard(slot)  # an agent step overwrote an old demonstration
        self.model.replay_buffer.add(
            _batch(obs),
            _batch(next_obs),
            np.asarray(action, dtype=np.float32).reshape(1, -1),
            np.array([reward], dtype=np.float32),
            np.array([done]),
            [{"TimeLimit.truncated": bool(timeout)}],
        )
        self.steps += 1
        self.model.num_timesteps = self.steps
        self.cur_ret += float(reward)
        self.cur_len += 1

    def _train_sac_step(self) -> None:
        """Run one SAC gradient step; during early critic warmup on large buffers, keep actor/ent_coef frozen so random Q never wrecks BC weights."""
        warm = (
            getattr(self.model.replay_buffer, "buffer_size", 0) >= 1000
            and int(getattr(self.model, "_n_updates", 0)) < 800
        )
        # SB3's SAC.train() calls _update_learning_rate() which overwrites param_group['lr'], so noop optimizer.step() during warmup.
        noop = lambda *a, **k: None
        restorers: list[tuple[Any, Any]] = []
        if warm:
            for opt in (getattr(self.model.actor, "optimizer", None), getattr(self.model, "ent_coef_optimizer", None)):
                if opt is not None:
                    restorers.append((opt, opt.step))
                    opt.step = noop
        try:
            self.model.train(gradient_steps=1, batch_size=self.batch_size)
        finally:
            for opt, orig_step in restorers:
                opt.step = orig_step

    def _train_round(self) -> None:
        """One learning round: gradient_steps SAC updates (one at a time, so the playing loop never waits long), then imitation + aux."""
        self._rounds += 1
        for _ in range(self.gradient_steps):
            with self.lock:
                self._train_sac_step()
        for _ in range(max(1, self.train_freq // 2)):
            with self.lock:
                self.behaviour_clone()
        if self._rounds % 2 == 0:
            with self.lock:
                self.aux_step(force=True)

    def _learner(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._owed > 0:
                self._owed -= 1
                try:
                    self._train_round()
                except Exception as exc:  # a failed round must not kill learning for good
                    self.train_error = str(exc)
                    print(f"[WARN] background training round failed for {self.mode}: {exc}", flush=True)
                    time.sleep(1.0)

    def maybe_train(self) -> None:
        due = (
            self.steps >= self.learning_starts
            and self.steps % self.train_freq == 0
            and self.model.replay_buffer.size() >= self.batch_size
        )
        if not ModeAgent.ASYNC:
            if due:
                for _ in range(self.gradient_steps):
                    self._train_sac_step()
            self.behaviour_clone()
            self.aux_step()
            return
        if self._worker is None:
            self._worker = threading.Thread(target=self._learner, daemon=True, name=f"learner-{self.mode}")
            self._worker.start()
        if due and self._owed < 3:  # never a backlog: if the learner is slower than the game, it simply does fewer rounds
            self._owed += 1
            self._wake.set()

    def setup_aux(self, weight: float, save_dir: Path) -> None:
        """Auxiliary task: the vision network must also PREDICT the game's numbers (speed, distances, water, health ...) from
        the picture. It makes the visual features meaningful much sooner; at play time the head is simply not used."""
        self.aux_weight = float(weight)
        if self.aux_weight <= 0.0:
            return
        try:
            import torch as th

            fe = self.model.actor.features_extractor
            tele_dim = int(self.model.observation_space["tele"].shape[0])
            self.aux_head = th.nn.Sequential(th.nn.Linear(int(fe.image_net.features_dim), 256), th.nn.ReLU(),
                                             th.nn.Linear(256, tele_dim)).to(self.model.device)
            path = save_dir / f"aux_{self.mode}.pt"
            if path.exists():
                try:
                    self.aux_head.load_state_dict(th.load(path, map_location=self.model.device))
                except Exception:
                    pass
            self.aux_opt = th.optim.Adam(list(fe.image_net.parameters()) + list(self.aux_head.parameters()), lr=1e-4)
        except Exception as exc:
            print(f"[AUX] auxiliary head disabled ({exc})", flush=True)
            self.aux_weight = 0.0

    def aux_step(self, force: bool = False) -> None:
        if self.aux_weight <= 0.0 or self.aux_head is None or self.steps < self.learning_starts:
            return
        rb = self.model.replay_buffer
        if rb.size() < self.batch_size or (not force and self.steps % (self.train_freq * 2) != 0):
            return
        try:
            import torch as th

            from compute_brain.rl_features import random_shift

            data = rb.sample(min(256, self.batch_size))
            fe = self.model.actor.features_extractor
            fe.train()
            img = data.observations["image"].float() / 255.0
            if fe.shift_pad > 0:
                img = random_shift(img, fe.shift_pad)
            tgt = data.observations["tele"]
            ok = (tgt.abs().sum(dim=1) > 0)  # rows copied from demonstrations carry no tele: not a target
            if int(ok.sum()) < 8:
                return
            pred = self.aux_head(fe.image_net(img))
            loss = self.aux_weight * th.nn.functional.mse_loss(pred[ok], tgt[ok])
            self.aux_opt.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(list(fe.image_net.parameters()) + list(self.aux_head.parameters()), 5.0)
            self.aux_opt.step()
            self.aux_loss = float(loss.detach().cpu())
        except Exception as exc:  # a bonus task never stops training
            if not getattr(self, "_aux_warned", False):
                self._aux_warned = True
                print(f"[AUX] skipped ({exc})", flush=True)
            self.aux_weight = 0.0

    def behaviour_clone(self) -> None:
        """Pull the actor toward what the human pressed (small random batches read from the on-disk demonstrations)."""
        if self.bc_weight <= 0.0 or self.demos is None or self.demos.count < 16:
            return
        try:
            import torch as th

            obs, acts = self.demos.sample(self.bc_batch)
            rwd_space = getattr(self.model.observation_space, "spaces", {}).get("rwd")
            if rwd_space is not None and "rwd" not in obs:
                obs["rwd"] = np.zeros((len(acts),) + tuple(rwd_space.shape), dtype=np.float32)  # demonstrations carry no reward breakdown
            obs_t, _ = self.model.policy.obs_to_tensor(obs)
            target = th.as_tensor(acts, device=self.model.device)
            actor = self.model.actor
            actor.set_training_mode(True)
            pred = actor(obs_t, deterministic=True)
            loss = self.bc_weight * th.nn.functional.mse_loss(pred, target)
            actor.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            actor.optimizer.step()
            self.bc_loss = float(loss.detach().cpu())
        except Exception as exc:  # imitation is a bonus: never let it stop training
            if not getattr(self, "_bc_warned", False):
                self._bc_warned = True
                print(f"[DEMO] behaviour cloning skipped ({exc})", flush=True)
            self.bc_weight = 0.0

    def save_demos(self, save_dir: Path, min_new: int = 1) -> None:
        if self.demos is None or self.demos.unsaved < max(1, min_new):
            return
        try:
            self.demos.save()
        except Exception as exc:
            print(f"[WARN] demonstration save failed for {self.mode}: {exc}", flush=True)

    def _has_hist(self) -> bool:
        try:
            return "hist" in self.model.observation_space.spaces
        except Exception:
            return False

    def _tele_dim(self) -> int:
        try:
            return int(self.model.observation_space["tele"].shape[0])
        except Exception:
            return 0

    def _rwd_dim(self) -> int:
        try:
            return int(self.model.observation_space["rwd"].shape[0])
        except Exception:
            return 0

    def _open_demos(self, directory: Path) -> DemoStore:
        vec_dim = act_dim = None
        try:
            vec_dim = int(self.model.observation_space["vec"].shape[0])
            act_dim = int(self.model.action_space.shape[0])
        except Exception:
            pass
        hist_shape = None
        try:
            hist_shape = tuple(self.model.observation_space["hist"].shape)
        except Exception:
            pass
        return DemoStore(directory, cap=DEMO_MAX, vec_dim=vec_dim, act_dim=act_dim, activity0_index=29, hist_shape=hist_shape)

    def load_demos(self, save_dir: Path) -> int:
        """Open the on-disk demonstrations and feed them into the replay buffer a small chunk at a time
        (read a chunk, add it, drop it, next chunk): the whole set is never in memory."""
        try:
            d = _demo_dir(save_dir, self.mode)
            legacy = save_dir / f"gtav_demos_{self.mode}.npz"
            if not d.exists() and legacy.exists():
                DemoStore.import_npz(legacy, d)
                legacy.unlink()
            self.demos = self._open_demos(d)
            n = self.demos.count
            rb = self.model.replay_buffer
            if getattr(rb, "resumed", False) or rb.size() > 0:
                return n  # the replay buffer continues from disk and already holds them: copying them in again filled it with duplicates (tele = 0)
            seed_cap = rb.buffer_size // 3 if rb.buffer_size >= 1000 else rb.buffer_size
            seeded = 0
            for chunk in self.demos.chunks(128):
                for img, vec, nimg, nvec, act, rew, done, hist, nhist in chunk:
                    if seeded >= seed_cap:
                        break
                    self.human_pos.add(int(rb.pos))
                    extra = {"tele": np.zeros(self._tele_dim(), np.float32)} if self._tele_dim() else {}
                    if self._rwd_dim():
                        extra["rwd"] = np.zeros(self._rwd_dim(), np.float32)  # demonstrations carry no reward breakdown
                    h_o = {"hist": np.asarray(hist, np.float32)} if self._has_hist() else {}
                    h_n = {"hist": np.asarray(nhist, np.float32)} if self._has_hist() else {}
                    rb.add(_batch({"image": img, "vec": vec, **extra, **h_o}), _batch({"image": nimg, "vec": nvec, **extra, **h_n}),
                           np.asarray(act, np.float32)[None], np.array([rew], np.float32), np.array([bool(done)]),
                           [{"TimeLimit.truncated": False}])
                    seeded += 1
                del chunk
                if seeded >= seed_cap:
                    break
            return n
        except Exception as exc:
            print(f"[WARN] could not load demonstrations for {self.mode}: {exc}", flush=True)
            if self.demos is None:
                self.demos = self._open_demos(_demo_dir(save_dir, self.mode))
            return 0

    def end_episode(self) -> tuple[float, int]:
        ret, length = self.cur_ret, self.cur_len
        self.ep_rets.append(ret)
        self.ep_lens.append(length)
        self.episodes += 1
        self.cur_ret, self.cur_len = 0.0, 0
        return ret, length

    def stat(self, key: str) -> Any:
        vals = getattr(getattr(self.model, "logger", None), "name_to_value", {}) or {}
        return vals.get(key, "")

    def save(self, save_dir: Path, include_replay: bool) -> None:
        with self.lock:
            self._save(save_dir, include_replay)

    def _save(self, save_dir: Path, include_replay: bool) -> None:
        self.model.num_timesteps = self.steps
        _atomic_save(self.model, _model_path(save_dir, self.mode))
        if self.aux_head is not None:
            try:
                import torch as th

                th.save(self.aux_head.state_dict(), save_dir / f"aux_{self.mode}.pt")
            except Exception:
                pass
        self.save_demos(save_dir, min_new=1 if include_replay else 1500)
        if include_replay:
            try:
                if isinstance(self.model.replay_buffer, MmapDictReplayBuffer):
                    self.model.replay_buffer.flush()  # the buffer already lives in files; this stores its write position
                else:
                    self.model.save_replay_buffer(str(_replay_path(save_dir, self.mode)))
            except Exception as exc:  # disk full etc. must not kill a long run
                print(f"[WARN] replay save failed for {self.mode}: {exc}", flush=True)


def _replay_kwargs(dict_obs: bool, replay_dir: Optional[Path]) -> dict[str, Any]:
    kw: dict[str, Any] = {"replay_buffer_kwargs": {"handle_timeout_termination": dict_obs}}
    if replay_dir is not None and dict_obs:
        kw["replay_buffer_class"] = MmapDictReplayBuffer
        kw["replay_buffer_kwargs"]["mmap_dir"] = str(replay_dir)
    return kw


def _new_sac(stub: _SpaceStubEnv, device: str, buffer_size: int, batch_size: int, shift_pad: int, learning_starts: int,
             replay_dir: Optional[Path] = None, vision: str = "cnn", frame_channels: int = 1) -> SAC:
    dict_obs = isinstance(stub.observation_space, spaces.Dict)
    act_dim = int(np.prod(stub.action_space.shape))
    model = SAC(
        policy=AsymmetricSACPolicy if dict_obs else "CnnPolicy",
        env=stub,
        learning_rate=3e-4,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        tau=0.005,
        gamma=0.98,
        ent_coef="auto_0.2",
        target_entropy=-0.5 * float(act_dim),
        optimize_memory_usage=not dict_obs,
        **_replay_kwargs(dict_obs, replay_dir),
        policy_kwargs={
            "features_extractor_class": GTAFeaturesExtractor,
            "features_extractor_kwargs": {"features_dim": 512, "shift_pad": shift_pad, "vision": vision, "frame_channels": frame_channels},
            "net_arch": [512, 512],
        },
        verbose=0,
        device=device,
    )
    try:
        import torch as th

        with th.no_grad():
            model.actor.log_std.bias.fill_(-0.7)  # start with ~0.5 exploration std instead of ~0.9 random saturation
    except Exception:
        pass
    return model


def load_sac_with_upgrade(
    path: Path,
    stub: Optional[_SpaceStubEnv] = None,
    device: str = "cpu",
    buffer_size: int = 64,
    batch_size: int = 256,
    shift_pad: int = 2,
    learning_starts: int = 256,
    replay_dir: Optional[Path] = None,
    vision: str = "cnn",
    frame_channels: int = 1,
    freeze_cnn: bool = False,
) -> tuple[SAC, bool]:
    """Load an SB3 SAC checkpoint; if its layout/features changed, back it up and upgrade via CNN transfer."""
    from stable_baselines3.common.save_util import load_from_zip_file

    try:
        if stub is not None:
            model = SAC.load(
                str(path), env=stub, device=device, buffer_size=buffer_size,
                **_replay_kwargs(isinstance(stub.observation_space, spaces.Dict), replay_dir),
            )
        else:
            model = SAC.load(str(path), device=device)
        return model, False
    except Exception as exc:  # noqa: BLE001
        if not (isinstance(exc, (ValueError, RuntimeError)) and (
            "do not match" in str(exc) or "state_dict" in str(exc) or "size mismatch" in str(exc)
        )):
            raise
        reason = str(exc)[:90]
    if stub is None:
        data, _, _ = load_from_zip_file(str(path), device="cpu")
        stub = _SpaceStubEnv(data["observation_space"], data["action_space"])
        fe_kw = (data.get("policy_kwargs") or {}).get("features_extractor_kwargs", {})
        vision = fe_kw.get("vision", vision)
        frame_channels = int(fe_kw.get("frame_channels", frame_channels))
        shift_pad = int(fe_kw.get("shift_pad", shift_pad))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.old_{stamp}.zip")
    shutil.move(str(path), str(backup))
    print(
        f"[TRAIN] {path.name} uses an older observation/action layout ({reason}...). "
        f"Backed up to {backup.name}; creating a new agent with the old vision weights.",
        flush=True,
    )
    model = _new_sac(stub, device, buffer_size, batch_size, shift_pad, learning_starts, replay_dir, vision, frame_channels)
    transfer_cnn_weights(backup, model, freeze_cnn=freeze_cnn)
    return model, True


def build_agents(
    stub: _SpaceStubEnv,
    save_dir: Path,
    device: str,
    fresh: bool,
    transfer_from: Optional[str],
    freeze_cnn: bool,
    buffer_size: int,
    batch_size: int,
    gradient_steps: int,
    train_freq: int,
    learning_starts: int,
    shift_pad: int,
    modes: Optional[tuple] = None,
    vision: str = "cnn",
    frame_channels: int = 1,
) -> dict[str, ModeAgent]:
    modes = tuple(modes) if modes else MODES
    if transfer_from is None and not fresh and modes == MODES:
        for legacy in ("gtav_sac_v2_latest.zip", "gtav_sac_latest.zip"):
            if (save_dir / legacy).exists() and not any(_model_path(save_dir, m).exists() for m in MODES):
                transfer_from = str(save_dir / legacy)
                break

    agents: dict[str, ModeAgent] = {}
    for mode in modes:
        path = _model_path(save_dir, mode)
        if path.exists() and not fresh:
            print(f"[TRAIN] Resuming {mode} specialist from {path}", flush=True)
            try:
                model, upgraded = load_sac_with_upgrade(
                    path, stub=stub, device=device, buffer_size=buffer_size, batch_size=batch_size,
                    shift_pad=shift_pad, learning_starts=learning_starts,
                    replay_dir=_mmap_dir(save_dir, mode), vision=vision, frame_channels=frame_channels,
                    freeze_cnn=freeze_cnn,
                )
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, (RuntimeError, EOFError, KeyError, OSError, ValueError)) or type(exc).__name__ == "BadZipFile":
                    # The file is unreadable (a save was cut off by a crash). Keep it aside, start a fresh agent and
                    # borrow the vision CNN from the best readable checkpoint instead of crashing in a loop.
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    broken = path.with_name(f"{path.stem}.old_{stamp}.zip")
                    shutil.move(str(path), str(broken))
                    donor = _find_donor(save_dir, mode)
                    print(
                        f"[TRAIN] The {mode} checkpoint is corrupt ({str(exc)[:70]}...). Moved to {broken.name}; "
                        f"creating a new {mode} agent"
                        + (f" with the vision weights from {donor.name}." if donor else " (no readable checkpoint to borrow from)."),
                        flush=True,
                    )
                    model = _new_sac(stub, device, buffer_size, batch_size, shift_pad, learning_starts, _mmap_dir(save_dir, mode), vision, frame_channels)
                    if donor is not None:
                        transfer_cnn_weights(donor, model, freeze_cnn=freeze_cnn)
                    agents[mode] = ModeAgent(mode, model, learning_starts, train_freq, gradient_steps, batch_size)
                    continue
                raise
            if upgraded:
                rp_old = _replay_path(save_dir, mode)
                if rp_old.exists():
                    shutil.move(str(rp_old), str(rp_old.with_name(f"{rp_old.stem}.old_{time.strftime('%Y%m%d_%H%M%S')}.pkl")))
                agents[mode] = ModeAgent(mode, model, learning_starts, train_freq, gradient_steps, batch_size)
                continue
            rp = _replay_path(save_dir, mode)
            if isinstance(model.replay_buffer, MmapDictReplayBuffer):
                if model.replay_buffer.resumed:
                    print(f"[TRAIN] {mode}: replay buffer continues from disk ({model.replay_buffer.size()} steps)", flush=True)
                elif rp.exists():
                    print(f"[TRAIN] {mode}: the old {rp.name} (RAM format, old reward scale) is not reused; "
                          f"starting an empty on-disk buffer. You can delete it.", flush=True)
            elif rp.exists():
                try:
                    model.load_replay_buffer(str(rp))
                except Exception as exc:
                    print(f"[WARN] Could not reload {mode} replay buffer ({exc})", flush=True)
        else:
            print(f"[TRAIN] Creating new {mode} specialist", flush=True)
            model = _new_sac(stub, device, buffer_size, batch_size, shift_pad, learning_starts, _mmap_dir(save_dir, mode), vision, frame_channels)
            if transfer_from:
                src = Path(transfer_from)
                if not src.exists():
                    raise FileNotFoundError(f"Transfer source checkpoint not found: {src}")
                transfer_cnn_weights(src, model, freeze_cnn=freeze_cnn)
        agents[mode] = ModeAgent(mode, model, learning_starts, train_freq, gradient_steps, batch_size)
    return agents


MULTI_CSV_COLUMNS: tuple[str, ...] = (
    "timestamp", "wall_sec", "step", "mode", "mode_switched", "agent_steps", "episode",
    "step_reward", "reward_raw", "terminated", "truncated", "steer", "throttle", "handbrake",
    "objective", "episode_steps", "speed_kmh", "pos_x", "pos_y", "road_dist", "on_road",
    "heading_diff", "engine_health", "body_health", "crashed", "stuck_steps", "wanted_level",
    "kills", "unique_vehs", "clean_drive_sec", "on_foot_sec", "in_boat", "is_swimming",
    "points_episode", "points_total", "peds_hit", "hit_events", "damage_dealt", "health_lost", "dead_seen",
    "hits_head", "hits_neck", "hits_torso", "hits_arms", "hits_legs", "hits_other", "last_hit_region", "telemetry_new", "script_errors",
    "zone", "zones_visited", "ped_speed", "veh_class", "traffic_ahead_dist", "ped_ahead_dist",
    "wanted_center_dist", "shots_fired", "headshot_kills", "player_armor", "is_busted",
    "vehicle_danger", "veh_crashes", "veh_punishment", "exit_out", "exit_penalty", "escaped_damaged_vehicle", "exit_dwell_sec",
    "task", "fire", "cops_hit", "cops_killed", "nearest_cop_dist", "player_health", "stars_flashing",
    "activity_name", "hold_sec_done", "interrupt", "human", "unit_reward", "points_raw",
    "agent_ep_rew_mean", "agent_ep_len_mean", "actor_loss", "critic_loss", "ent_coef", "n_updates", "aux_loss", "bc_loss", "demo_steps", "agent_name", "matrix_column", "matrix_top", "matrix_reward",
)


class _CsvLog:
    def __init__(self, path: Path, append: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        if append and path.exists() and path.stat().st_size > 0:
            try:
                with path.open("r", encoding="utf-8", newline="") as fp:
                    ok = tuple(next(csv.reader(fp), [])) == MULTI_CSV_COLUMNS
            except Exception:
                ok = False
        if not ok and path.exists() and path.stat().st_size > 0:
            # Different column layout (older version): keep the old log instead of overwriting it
            backup = path.with_name(f"{path.stem}.old_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
            shutil.move(str(path), str(backup))
            print(f"[CSV] Old-format log kept as {backup.name}", flush=True)
        self.fp = path.open("a" if ok else "w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.fp, fieldnames=MULTI_CSV_COLUMNS)
        if not ok:
            self.writer.writeheader()
        print(f"[CSV] {path} (mode={'append' if ok else 'new'})", flush=True)

    def write(self, row: dict[str, Any], flush: bool) -> None:
        self.writer.writerow({k: row.get(k, "") for k in MULTI_CSV_COLUMNS})
        if flush:
            self.fp.flush()

    def close(self) -> None:
        try:
            self.fp.flush()
            self.fp.close()
        except Exception:
            pass


def _end_reason(info: dict[str, Any], term: bool, trunc: bool, switched: bool) -> str:
    if switched and not (term or trunc):
        return "mode_switch"
    if trunc and not term:
        return "timeout"
    if info.get("wrecked"):
        return "wrecked"
    if info.get("crashed"):
        return "crashed"
    if info.get("stuck"):
        return "stuck"
    if info.get("is_dead"):
        return "dead"
    return "ended"


def train_multi(
    env: Any,
    save_dir: Path,
    total_timesteps: int,
    batch_size: int = 512,
    device: str = "cuda",
    fresh: bool = False,
    transfer_from: Optional[str] = None,
    freeze_cnn: bool = False,
    buffer_size: int = 20_000,
    gradient_steps: int = 4,
    train_freq: int = 4,
    learning_starts: int = 256,
    shift_pad: int = 4,
    save_every_steps: int = 500,
    replay_every_steps: int = 10_000,
    print_every_steps: int = 20,
    cleanup_keep: Optional[int] = None,
    protect_paths: tuple = (),
    bc_weight: float = 1.0,
    aux_weight: float = 0.1,
    skill_buffer_size: int = 8000,
    vision: str = "cnn",
    frame_channels: Optional[int] = None,
) -> dict[str, Path]:
    dev = resolve_training_device(device)
    save_dir.mkdir(parents=True, exist_ok=True)
    stub = _SpaceStubEnv(env.observation_space, env.action_space)
    fch = int(frame_channels if frame_channels is not None else getattr(env, "frame_channels", 1))
    agents = build_agents(
        stub, save_dir, dev, fresh, transfer_from, freeze_cnn, buffer_size, batch_size,
        gradient_steps, train_freq, learning_starts, shift_pad, vision=vision, frame_channels=fch,
    )
    # skill agents that already exist on disk (an activity with its own agent) continue where they stopped
    known = [p.name[len("gtav_sac_"):-len("_latest.zip")] for p in save_dir.glob("gtav_sac_*_latest.zip")]
    extra_names = tuple(n for n in known if n and n not in MODES and ".old_" not in n and n not in ("unified", "v2") and not fresh)
    if extra_names:
        agents.update(build_agents(stub, save_dir, dev, False, None, freeze_cnn, skill_buffer_size, batch_size,
                                   gradient_steps, train_freq, learning_starts, shift_pad, modes=extra_names, vision=vision, frame_channels=fch))
    resumed = any(a.steps > 0 for a in agents.values())
    for _a in agents.values():
        _a.bc_weight = float(bc_weight)
        _a.setup_aux(aux_weight, save_dir)
        _n = _a.load_demos(save_dir)
        if _n:
            print(f"[DEMO] {_a.mode}: loaded {_n} of your recorded steps (they are replayed and imitated)", flush=True)

    def _cleanup() -> None:
        if cleanup_keep:
            from compute_brain.cleanup import cleanup_checkpoints

            try:
                cleanup_checkpoints(save_dir, keep=cleanup_keep, protect=protect_paths)
            except Exception as exc:  # cleaning must never stop training
                print(f"[CLEANUP] skipped ({exc})", flush=True)

    _cleanup()  # right after (possibly) converting old agents: their backups are only needed for that conversion
    csv_log = _CsvLog(save_dir / "gtav_sac_split_metrics.csv", append=resumed and not fresh)
    start_wall = time.monotonic()
    total_episodes = sum(a.episodes for a in agents.values())
    last_save = last_replay = 0

    def save_all(include_replay: bool) -> None:
        if include_replay and hasattr(env, "release_controls"):
            env.release_controls()
        for a in agents.values():
            if a.steps > 0:
                a.save(save_dir, include_replay)
        if include_replay:
            _cleanup()

    if hasattr(env, "on_connection_lost"):
        # Network/Game PC dropped: checkpoints + replay buffers are written before waiting for it to return
        last_loss_save = {"steps": -1}

        def _save_on_loss() -> None:
            total_now = sum(a.steps for a in agents.values())
            if total_now == last_loss_save["steps"]:
                print("[NET] Nothing new since the last save - not saving again.", flush=True)
                return
            last_loss_save["steps"] = total_now
            save_all(True)

        env.on_connection_lost = _save_on_loss

    def get_agent(name: str) -> ModeAgent:
        """The agent for `name`; a new skill agent (an activity with its own agent) is created the first time it is needed,
        starting from the vision weights of the best agent that exists."""
        if name in agents:
            return agents[name]
        donor = _find_donor(save_dir, name)
        print(f"[SKILL] new agent '{name}'" + (f" (vision weights from {donor.name})" if donor else ""), flush=True)
        new = build_agents(stub, save_dir, dev, False, str(donor) if donor else None, freeze_cnn, skill_buffer_size, batch_size,
                           gradient_steps, train_freq, learning_starts, shift_pad, modes=(name,), vision=vision, frame_channels=fch)[name]
        new.bc_weight = float(bc_weight)
        new.setup_aux(aux_weight, save_dir)
        new.load_demos(save_dir)
        agents[name] = new
        return new

    obs, info = env.reset()
    mode = pick_agent(env, info.get("raw"))
    ModeAgent.ASYNC = os.environ.get("GTA_ASYNC_TRAIN", "1") != "0"
    if ModeAgent.ASYNC:
        print("[TRAIN] learning runs in a background thread (the GPU works while the game is awaited). GTA_ASYNC_TRAIN=0 turns it off.", flush=True)
    t = 0
    last_skip_reason = ""
    try:
        while total_timesteps <= 0 or t < total_timesteps:
            t += 1
            ag = get_agent(mode)
            action = ag.act(obs, env.action_space)
            next_obs, reward, term, trunc, info = env.step(action)
            if info.get("connection_lost"):
                print("[NET] Connection restored - restarting the episode and continuing training.", flush=True)
                obs, info = env.reset()
                mode = pick_agent(env, info.get("raw"), mode)
                continue
            new_mode = pick_agent(env, info.get("raw"), mode)
            switched = new_mode != mode
            done = bool(term or trunc or switched)
            is_human = bool(info.get("human"))
            human_ok = is_human and bool(info.get("human_valid", True))
            if is_human and not human_ok and info.get("human_reason") and info.get("human_reason") != last_skip_reason:
                last_skip_reason = str(info.get("human_reason"))
                print(f"[DEMO] not recorded: {last_skip_reason}", flush=True)
            if info.get("executed_override") is not None and not is_human:
                action = np.asarray(info["executed_override"], dtype=np.float32)  # the drill changed the keys: learn from what was pressed
            if is_human:
                action = np.asarray(info["executed_action"], dtype=np.float32)  # what the human pressed, not the agent's guess
            only = tuple(getattr(env, "focus_modes", ()) or ())  # focus (--focus / F10): the other agents still act when needed but keep their weights
            learn = (not only) or mode in only or _recovering(env)
            if learn and (not is_human or human_ok):  # noise (death, cut-scenes, respawns, wrong activity) is never learned from
                ag.store(obs, next_obs, action, float(reward), done, timeout=bool((trunc or switched) and not term),
                         human=is_human)
            if learn:
                ag.maybe_train()
            if t % 10 == 0 and hasattr(env, "stats_extra"):
                try:
                    al, cl = ag.stat("train/actor_loss"), ag.stat("train/critic_loss")
                    env.stats_extra = {
                        "agent": mode, "steps": int(sum(a.steps for a in agents.values())), "updates": int(ag.stat("train/n_updates") or 0),
                        "episodes": int(sum(a.episodes for a in agents.values())),
                        "actor_loss": round(float(al), 2) if al != "" else None, "critic_loss": round(float(cl), 2) if cl != "" else None,
                        "ep_rew_mean": round(float(np.mean(ag.ep_rets)), 2) if ag.ep_rets else None,
                    }
                except Exception:
                    pass

            if done:
                ep_ret, ep_len = ag.end_episode()
                if term or trunc:
                    total_episodes += 1
                print(
                    f"[EPISODE {mode}#{ag.episodes}] end={_end_reason(info, term, trunc, switched)} "
                    f"len={ep_len} return={ep_ret:+.2f} points={info.get('points_episode', 0):+.0f} "
                    f"mean100={np.mean(ag.ep_rets):+.2f}",
                    flush=True,
                )

            speed = info.get("speed")
            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "wall_sec": round(time.monotonic() - start_wall, 2),
                "step": sum(a.steps for a in agents.values()),
                "mode": mode,
                "mode_switched": switched,
                "agent_steps": ag.steps,
                "episode": total_episodes,
                "step_reward": round(float(reward), 4),
                "reward_raw": info.get("reward_raw", ""),
                "terminated": bool(term),
                "truncated": bool(trunc),
                "steer": round(float(action[0]), 4) if len(action) > 0 else "",
                "throttle": round(float(action[1]), 4) if len(action) > 1 else "",
                "handbrake": round(float(action[2]), 4) if len(action) > 2 else "",
                "objective": info.get("objective", ""),
                "task": info.get("task", ""),
                "points_episode": info.get("points_episode", ""),
                "points_total": info.get("points_total", ""),
                "fire": round(float(action[3]), 4) if len(action) > 3 else "",
                "exit_out": round(float(action[4]), 4) if len(action) > 4 else "",
                "episode_steps": info.get("episode_steps", ""),
                "speed_kmh": round(float(speed) * 3.6, 2) if speed is not None else "",
                "agent_ep_rew_mean": round(float(np.mean(ag.ep_rets)), 4) if ag.ep_rets else "",
                "agent_ep_len_mean": round(float(np.mean(ag.ep_lens)), 2) if ag.ep_lens else "",
                "actor_loss": ag.stat("train/actor_loss"),
                "critic_loss": ag.stat("train/critic_loss"),
                "ent_coef": ag.stat("train/ent_coef"),
                "n_updates": ag.stat("train/n_updates"),
                "aux_loss": round(ag.aux_loss, 5) if ag.aux_loss == ag.aux_loss else "",
                "bc_loss": round(getattr(ag, "bc_loss", float("nan")), 5) if getattr(ag, "bc_loss", float("nan")) == getattr(ag, "bc_loss", float("nan")) else "",
                "demo_steps": ag.human_steps,
                "agent_name": mode,
            }
            for key in (
                "pos_x", "pos_y", "road_dist", "on_road", "heading_diff", "engine_health", "body_health",
                "crashed", "stuck_steps", "wanted_level", "kills", "unique_vehs", "clean_drive_sec",
                "on_foot_sec", "in_boat", "is_swimming", "peds_hit", "hit_events", "damage_dealt", "health_lost", "dead_seen", "cops_hit", "cops_killed", "nearest_cop_dist",
                "player_health", "stars_flashing",
            ):
                row[key] = info.get(key, (info.get("raw") or {}).get(key, ""))
            for key in ("hold_sec_done", "interrupt", "human", "unit_reward", "points_raw", "matrix_column", "matrix_top", "matrix_reward"):
                row[key] = info.get(key, "")
            row["activity_name"] = info.get("activity_name", "")
            for key in ("hits_head", "hits_neck", "hits_torso", "hits_arms", "hits_legs", "hits_other",
                        "last_hit_region", "telemetry_new", "script_errors"):
                row[key] = info.get(key, (info.get("raw") or {}).get(key, ""))
            for key in ("vehicle_danger", "veh_crashes", "veh_punishment", "exit_penalty", "escaped_damaged_vehicle", "exit_dwell_sec"):
                row[key] = info.get(key, "")
            for key in ("zone", "zones_visited", "ped_speed", "veh_class", "traffic_ahead_dist", "ped_ahead_dist",
                        "wanted_center_dist", "shots_fired", "headshot_kills", "player_armor", "is_busted"):
                row[key] = info.get(key, (info.get("raw") or {}).get(key, ""))
            csv_log.write(row, flush=done or t % 20 == 0)

            if t % max(1, print_every_steps) == 0:
                print(
                    f"[{mode.upper()} t={t} drv={agents[MODE_DRIVING].steps} foot={agents[MODE_ON_FOOT].steps}] "
                    f"PTS ep={info.get('points_episode', 0):+.0f} total={info.get('points_total', 0):+.0f} "
                    f"Task={info.get('task', '')} Obj={info.get('objective', '')} R={float(reward):+.2f} "
                    f"Upd={ag.stat('train/n_updates') or 0} Spd={(float(speed) * 3.6 if speed is not None else 0.0):.1f}km/h "
                    f"Stars={info.get('wanted_level', 0)} Kills={info.get('kills', 0)} Hits={info.get('hit_events', 0)} "
                    f"Dealt={info.get('damage_dealt', 0)} Lost={info.get('health_lost', 0)} DeadSeen={info.get('dead_seen', 0)} Vehs={info.get('unique_vehs', 0)} "
                    f"Telemetry={'NEW' if info.get('telemetry_new') else 'OLD!'}",
                    flush=True,
                )

            total_steps = sum(a.steps for a in agents.values())
            if total_steps - last_save >= save_every_steps:
                last_save = total_steps
                do_replay = total_steps - last_replay >= replay_every_steps
                if do_replay:
                    last_replay = total_steps
                save_all(do_replay)

            if term or trunc:
                obs, info = env.reset()
                mode = pick_agent(env, info.get("raw"), new_mode)
            else:
                obs, mode = next_obs, new_mode
    except KeyboardInterrupt:
        print("\n[TRAIN] Interrupted (Ctrl+C) - saving both specialists...", flush=True)
    except Exception as exc:
        print(f"\n[TRAIN] Stopped due to error ({exc}) - saving recovery checkpoints...", flush=True)
        save_all(True)
        raise
    finally:
        csv_log.close()
    save_all(True)
    _cleanup()
    paths = {m: _model_path(save_dir, m) for m in agents}
    print(f"[TRAIN] Saved: {', '.join(str(p) for p in paths.values())}", flush=True)
    return paths


def load_policy_fn(
    stub: _SpaceStubEnv, save_dir: Path, device: str, unified: bool = False
) -> Callable[[Any, str], np.ndarray]:
    """Loads every trained agent (driving, on-foot and any skill agents) or the one distilled unified model."""
    models: dict[str, SAC] = {}
    if unified:
        p = save_dir / "gtav_sac_unified_latest.zip"
        if not p.exists():
            raise SystemExit(f"No unified model at {p}: run  --mode distill  first.")
        models["unified"] = SAC.load(str(p), env=stub, device=device)
    else:
        for mode in MODES:
            p = _model_path(save_dir, mode)
            if p.exists():
                models[mode] = SAC.load(str(p), env=stub, device=device)
            else:
                print(f"[PLAY] no {mode} agent trained yet - the other agents cover that situation", flush=True)
        for q in sorted(save_dir.glob("gtav_sac_*_latest.zip")):
            name = q.name[len("gtav_sac_"):-len("_latest.zip")]
            if name and name not in models and ".old_" not in name and name not in ("unified", "v2"):
                try:
                    models[name] = SAC.load(str(q), env=stub, device=device)
                except Exception as exc:
                    print(f"[PLAY] skill agent '{name}' not loaded ({str(exc)[:80]})", flush=True)
        if not models:
            raise SystemExit(f"No trained agent found in {save_dir} (train first with --mode train).")

    def policy(obs: Any, mode: str) -> np.ndarray:
        if "unified" in models:
            model = models["unified"]
        elif mode in models:
            model = models[mode]
        else:  # a skill agent that was never trained: the situation decides (vec[4] = in a vehicle)
            in_vehicle = isinstance(obs, dict) and float(np.asarray(obs["vec"])[4]) > 0.5
            model = models.get(MODE_DRIVING if in_vehicle else MODE_ON_FOOT) or next(iter(models.values()))
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    return policy


def _new_ep() -> dict[str, Any]:
    return {"ret": 0.0, "len": 0, "drv": 0, "foot": 0, "switches": 0, "tasks": set(), "escapes": 0, "foot_kills": 0}


def _ep_row(ep: dict[str, Any], last: dict[str, Any], end: str) -> dict[str, Any]:
    return {
        "return": round(ep["ret"], 2),
        "steps": ep["len"],
        "driving_steps": ep["drv"],
        "on_foot_steps": ep["foot"],
        "mode_switches": ep["switches"],
        "tasks": sorted(ep["tasks"]),
        "max_disp_m": float(last.get("max_disp") or 0.0),
        "cops_killed": int(last.get("cops_killed") or 0),
        "escapes": ep["escapes"],
        "end": end,
    }


def evaluate_multi(
    env: Any,
    save_dir: Path,
    steps: int = 500,
    episodes: int = 0,
    device: str = "cuda",
    report_path: Optional[Path] = None,
    unified: bool = False,
    selector_path: Optional[Path] = None,
) -> dict[str, float]:
    """Deterministic benchmark / play loop of the combined driving + on-foot system.

    Runs `episodes` episodes (or `steps` steps if episodes=0). Ctrl+C stops cleanly (used by --mode play).
    The commanded task comes from the env's TaskManager (--task ... / task.json).
    """
    dev = resolve_training_device(device)
    stub = _SpaceStubEnv(env.observation_space, env.action_space)
    policy = load_policy_fn(stub, save_dir, dev, unified=unified)
    scale = float(getattr(env, "reward_scale", 1.0)) or 1.0
    if selector_path is not None:
        if selector_path.exists():
            from compute_brain.selector import SelectorRunner

            env.selector = SelectorRunner(selector_path, device="cpu")
            print("[SELECTOR] the learned selector chooses the activity while the Game PC says 'mix'", flush=True)
        else:
            print(f"[SELECTOR] {selector_path} not found: train it with --mode selector (continuing without)", flush=True)

    obs, info = env.reset()
    mode = pick_agent(env, info.get("raw"))
    rows: list[dict[str, Any]] = []
    ep = _new_ep()
    total = 0
    last: dict[str, Any] = {}
    try:
        while True:
            total += 1
            obs, reward, term, trunc, last = env.step(policy(obs, mode))
            new_mode = pick_agent(env, last.get("raw"), mode)
            ep["ret"] += reward / scale
            ep["len"] += 1
            ep["drv" if mode == MODE_DRIVING else "foot"] += 1
            if last.get("task"):
                ep["tasks"].add(last["task"])
            if last.get("escaped_police"):
                ep["escapes"] += 1
            if new_mode != mode:
                ep["switches"] += 1
            mode = new_mode
            if term or trunc:
                rows.append(_ep_row(ep, last, _end_reason(last, term, trunc, False)))
                print(f"[EVAL episode {len(rows)}] {rows[-1]}", flush=True)
                ep = _new_ep()
                obs, info = env.reset()
                mode = pick_agent(env, info.get("raw"), mode)
                if episodes > 0 and len(rows) >= episodes:
                    break
            if episodes <= 0 and total >= steps:
                break
    except KeyboardInterrupt:
        print("[PLAY/EVAL] Stopped by user.", flush=True)
    if not rows:
        rows.append(_ep_row(ep, last, "unfinished"))
    summary = {
        "episodes": float(len(rows)),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_max_disp_m": float(np.mean([r["max_disp_m"] for r in rows])),
        "crash_rate": float(np.mean([r["end"] in ("crashed", "wrecked") for r in rows])),
        "cops_killed": float(sum(r["cops_killed"] for r in rows)),
        "police_escapes": float(sum(r["escapes"] for r in rows)),
        "driving_step_share": float(
            sum(r["driving_steps"] for r in rows) / max(1, sum(r["steps"] for r in rows))
        ),
    }
    print("[EVAL SUMMARY] " + ", ".join(f"{k}={v:.2f}" for k, v in summary.items()), flush=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8")
        print(f"[EVAL] Report written to {report_path}", flush=True)
    return summary
