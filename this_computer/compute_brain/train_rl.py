"""Phase 2 verification loop and Stable-Baselines3 RL trainer (3-axis + CNN transfer)."""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from compute_brain.config import Settings
from gymnasium import spaces as gym_spaces

from compute_brain.remote_gtav_env import RemoteGTAVEnv
from compute_brain.rl_features import GTAFeaturesExtractor
from shared.rl_protocol import DEFAULT_RL_PORT


def resolve_training_device(requested: str = "cuda") -> str:
    """Resolve and validate the PyTorch device ('cuda', 'cpu', or 'auto')."""
    req = requested.lower()
    cuda_ok = torch.cuda.is_available()

    if req == "cuda":
        if not cuda_ok:
            raise RuntimeError(
                f"GPU training requested (--device cuda), but PyTorch is {torch.__version__} "
                f"(torch.cuda.is_available() == False)."
            )
    elif req == "auto":
        if not cuda_ok:
            return "cpu"
    elif req == "cpu":
        return "cpu"
    else:
        raise ValueError(f"Unsupported device: {requested!r}")

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"[DEVICE] Using GPU: {props.name} ({vram_gb:.1f} GB VRAM, torch {torch.__version__})")
    return "cuda"


class RollingCheckpointCallback(BaseCallback):
    """Saves fast weights frequently and giant SAC replay buffer less often (with controls released)."""

    def __init__(
        self,
        save_dir: Path,
        algo: str,
        save_every_steps: int = 250,
        replay_every_steps: int = 2000,
        env_ref: Optional[RemoteGTAVEnv] = None,
    ) -> None:
        super().__init__(verbose=0)
        self.save_dir = save_dir
        self.algo = algo
        self.save_every_steps = max(1, int(save_every_steps))
        self.replay_every_steps = max(self.save_every_steps, int(replay_every_steps))
        self.env_ref = env_ref
        self._last_saved_at_steps = 0
        self._last_replay_at_steps = 0

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_saved_at_steps) >= self.save_every_steps:
            self._last_saved_at_steps = self.num_timesteps
            save_replay = (self.num_timesteps - self._last_replay_at_steps) >= self.replay_every_steps
            if save_replay:
                self._last_replay_at_steps = self.num_timesteps
                if self.env_ref is not None:
                    self.env_ref.release_controls()
            save_rolling_state(self.model, self.save_dir, self.algo, include_replay=save_replay)
        return True


class LiveTelemetryLogCallback(BaseCallback):
    """Prints shared Game PC telemetry variables directly in the Compute PC trainer console."""

    def __init__(self, print_every_steps: int = 20) -> None:
        super().__init__(verbose=0)
        self.print_every_steps = max(1, int(print_every_steps))

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        if not infos:
            return True
        info = infos[0]
        dones = self.locals.get("dones")
        done = bool(dones[0]) if dones is not None and len(dones) > 0 else False
        if not (done or self.num_timesteps % self.print_every_steps == 0):
            return True

        if not info.get("telemetry_ok", False):
            print(f"[GAME t={self.num_timesteps}] telemetry_ok=False in_vehicle={info.get('in_vehicle')}", flush=True)
            return True

        speed_kmh = float(info.get("speed", 0.0)) * 3.6
        disp = info.get("net_disp")
        disp_str = f"{disp:.1f}m" if disp is not None else "-"
        px, py = info.get("pos_x"), info.get("pos_y")
        pos_str = f"({px:.1f},{py:.1f})" if px is not None and py is not None else "(-,-)"
        rewards = self.locals.get("rewards")
        step_rew = float(rewards[0]) if rewards is not None and len(rewards) > 0 else 0.0
        log_vals = getattr(getattr(self.model, "logger", None), "name_to_value", {}) or {}
        n_upd = int(log_vals.get("train/n_updates", 0))
        foot_sec = info.get("on_foot_sec")
        foot_str = f" Foot={foot_sec:.0f}s" if (foot_sec is not None and not info.get("in_vehicle", True)) else ""
        print(
            f"[GAME t={self.num_timesteps}] PTS ep={info.get('points_episode', 0):+.0f} total={info.get('points_total', 0):+.0f} Obj={info.get('objective', 'balanced')} R={step_rew:+.2f} Upd={n_upd}{foot_str} Spd={speed_kmh:4.1f}km/h Disp={disp_str} MaxD={info.get('max_disp', 0.0):.1f}m ZoneCamp={info.get('zone_camp', 0)} Pos={pos_str} "
            f"Road={info.get('road_dist', 0.0):.1f}m(On={info.get('on_road')},Hdg={info.get('heading_diff', 0.0):+.0f}) "
            f"Eng={info.get('engine_health', 0.0):.0f} Body={info.get('body_health', 0.0):.0f} Vehs={info.get('unique_vehs', 0)} Clean={info.get('clean_drive_sec', 0.0):.0f}s "
            f"Kills={info.get('kills', 0)} Boat={info.get('in_boat', False)} Swim={info.get('is_swimming', False)} "
            f"Stars={info.get('wanted_level', 0)}(Flash={info.get('stars_flashing', False)}) "
            f"Crash={info.get('crashed', False)} Wreck={info.get('wrecked', False)} Stuck={info.get('stuck_steps', 0)}",
            flush=True,
        )
        return True


CSV_METRIC_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "wall_sec",
    "step",
    "episode",
    "ep_rew_mean",
    "ep_len_mean",
    "step_reward",
    "terminated",
    "truncated",
    "steer",
    "throttle",
    "handbrake",
    "objective",
    "episode_steps",
    "telemetry_ok",
    "in_vehicle",
    "veh_id",
    "unique_vehs",
    "clean_drive_sec",
    "speed_kmh",
    "pos_x",
    "pos_y",
    "net_disp",
    "max_disp",
    "long_disp",
    "zone_camp",
    "road_dist",
    "on_road",
    "heading_diff",
    "engine_health",
    "body_health",
    "crashed",
    "wrecked",
    "stuck",
    "stuck_steps",
    "offroad_steps",
    "pending_abandon",
    "trapped_resets",
    "wanted_level",
    "stars_flashing",
    "hiding_unseen",
    "escaped_police",
    "kills",
    "peds_hit",
    "vehs_hit",
    "in_boat",
    "is_swimming",
    "in_water",
    "boat_steps",
    "swim_steps",
    "actor_loss",
    "critic_loss",
    "ent_coef",
    "ent_coef_loss",
    "learning_rate",
    "n_updates",
)


class StepCsvLoggerCallback(BaseCallback):
    """Records per-step telemetry, rewards, rolling episode averages, and SB3 losses to CSV."""

    def __init__(
        self,
        csv_path: Path,
        append: bool = False,
        flush_every_steps: int = 20,
    ) -> None:
        super().__init__(verbose=0)
        self.csv_path = csv_path
        self.append = append
        self.flush_every_steps = max(1, int(flush_every_steps))
        self._fp: Optional[Any] = None
        self._writer: Optional[csv.DictWriter] = None
        self._start_wall = time.monotonic()
        self._episodes_done = 0

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        can_append = False
        if self.append and self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            try:
                with self.csv_path.open("r", encoding="utf-8", newline="") as chk:
                    first_line = next(csv.reader(chk), [])
                can_append = tuple(first_line) == CSV_METRIC_COLUMNS
                if can_append:
                    with self.csv_path.open("r", encoding="utf-8", newline="") as chk:
                        rows = list(csv.DictReader(chk))
                        if rows and rows[-1].get("episode", "").isdigit():
                            self._episodes_done = int(rows[-1]["episode"])
            except Exception:
                can_append = False

        mode = "a" if can_append else "w"
        self._fp = self.csv_path.open(mode, encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._fp, fieldnames=CSV_METRIC_COLUMNS)
        if not can_append:
            self._writer.writeheader()
            self._fp.flush()
        self._start_wall = time.monotonic()
        print(f"[CSV] Logging per-step metrics to {self.csv_path} (mode={'append' if can_append else 'new'})")

    def _on_step(self) -> bool:
        if self._writer is None or self._fp is None:
            return True

        infos = self.locals.get("infos") or []
        info = dict(infos[0]) if infos else {}
        rewards = self.locals.get("rewards")
        step_reward = float(rewards[0]) if rewards is not None and len(rewards) > 0 else 0.0
        dones = self.locals.get("dones")
        done = bool(dones[0]) if dones is not None and len(dones) > 0 else False
        truncated = bool(info.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)
        if done:
            self._episodes_done += 1

        actions = self.locals.get("actions")
        steer = throttle = handbrake = ""
        if actions is not None and len(actions) > 0:
            act = np.asarray(actions[0]).reshape(-1)
            if act.size >= 1:
                steer = round(float(act[0]), 4)
            if act.size >= 2:
                throttle = round(float(act[1]), 4)
            if act.size >= 3:
                handbrake = round(float(act[2]), 4)

        ep_rew_mean = ""
        ep_len_mean = ""
        ep_buf = getattr(self.model, "ep_info_buffer", None)
        if ep_buf:
            ep_rew_mean = round(float(np.mean([ep["r"] for ep in ep_buf])), 4)
            ep_len_mean = round(float(np.mean([ep["l"] for ep in ep_buf])), 2)

        log_vals = getattr(getattr(self.model, "logger", None), "name_to_value", {}) or {}
        speed_val = info.get("speed")
        speed_kmh = round(float(speed_val) * 3.6, 2) if speed_val is not None else ""

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "wall_sec": round(time.monotonic() - self._start_wall, 2),
            "step": int(self.num_timesteps),
            "episode": int(self._episodes_done),
            "ep_rew_mean": ep_rew_mean,
            "ep_len_mean": ep_len_mean,
            "step_reward": round(step_reward, 4),
            "terminated": terminated,
            "truncated": truncated,
            "steer": steer,
            "throttle": throttle,
            "handbrake": handbrake,
            "objective": info.get("objective", ""),
            "episode_steps": info.get("episode_steps", ""),
            "telemetry_ok": info.get("telemetry_ok", ""),
            "in_vehicle": info.get("in_vehicle", ""),
            "veh_id": info.get("veh_id", ""),
            "unique_vehs": info.get("unique_vehs", ""),
            "clean_drive_sec": info.get("clean_drive_sec", ""),
            "speed_kmh": speed_kmh,
            "pos_x": info.get("pos_x", ""),
            "pos_y": info.get("pos_y", ""),
            "net_disp": info.get("net_disp", ""),
            "max_disp": info.get("max_disp", ""),
            "long_disp": info.get("long_disp", ""),
            "zone_camp": info.get("zone_camp", ""),
            "road_dist": info.get("road_dist", ""),
            "on_road": info.get("on_road", ""),
            "heading_diff": info.get("heading_diff", ""),
            "engine_health": info.get("engine_health", ""),
            "body_health": info.get("body_health", ""),
            "crashed": info.get("crashed", ""),
            "wrecked": info.get("wrecked", ""),
            "stuck": info.get("stuck", ""),
            "stuck_steps": info.get("stuck_steps", ""),
            "offroad_steps": info.get("offroad_steps", ""),
            "pending_abandon": info.get("pending_abandon", ""),
            "trapped_resets": info.get("trapped_resets", ""),
            "wanted_level": info.get("wanted_level", ""),
            "stars_flashing": info.get("stars_flashing", ""),
            "hiding_unseen": info.get("hiding_unseen", ""),
            "escaped_police": info.get("escaped_police", ""),
            "kills": info.get("kills", ""),
            "peds_hit": info.get("peds_hit", ""),
            "vehs_hit": info.get("vehs_hit", ""),
            "in_boat": info.get("in_boat", ""),
            "is_swimming": info.get("is_swimming", ""),
            "in_water": info.get("in_water", ""),
            "boat_steps": info.get("boat_steps", ""),
            "swim_steps": info.get("swim_steps", ""),
            "actor_loss": log_vals.get("train/actor_loss", ""),
            "critic_loss": log_vals.get("train/critic_loss", ""),
            "ent_coef": log_vals.get("train/ent_coef", ""),
            "ent_coef_loss": log_vals.get("train/ent_coef_loss", ""),
            "learning_rate": log_vals.get("train/learning_rate", ""),
            "n_updates": log_vals.get("train/n_updates", ""),
        }
        self._writer.writerow(row)
        if done or (self.num_timesteps % self.flush_every_steps == 0):
            self._fp.flush()
        return True

    def _on_training_end(self) -> None:
        self.close()

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            except Exception:
                pass
            self._fp = None
            self._writer = None


def save_rolling_state(model: PPO | SAC, save_dir: Path, algo: str, include_replay: bool = True) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / f"gtav_{algo}_v2_latest.zip"
    model.save(str(latest_path))
    if include_replay and algo == "sac" and hasattr(model, "save_replay_buffer"):
        replay_path = save_dir / f"gtav_{algo}_v2_replay.pkl"
        try:
            model.save_replay_buffer(str(replay_path))
        except Exception:
            pass
    return latest_path


def find_latest_checkpoint(save_dir: Path, algo: str) -> Optional[Path]:
    if not save_dir.exists():
        return None
    candidates: list[Path] = []
    for name in (f"gtav_{algo}_v2_latest.zip", f"gtav_{algo}_v2_final.zip"):
        p = save_dir / name
        if p.exists():
            candidates.append(p)
    candidates.extend(save_dir.glob(f"gtav_{algo}_v2_*_steps.zip"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _iter_feature_extractors(model: PPO | SAC) -> list[torch.nn.Module]:
    extractors: list[torch.nn.Module] = []
    seen_ids: set[int] = set()
    policy = model.policy

    for cand in (
        getattr(policy, "features_extractor", None),
        getattr(policy, "pi_features_extractor", None),
        getattr(policy, "vf_features_extractor", None),
        getattr(getattr(policy, "actor", None), "features_extractor", None),
        getattr(getattr(policy, "critic", None), "features_extractor", None),
        getattr(getattr(policy, "critic_target", None), "features_extractor", None),
    ):
        if isinstance(cand, torch.nn.Module) and id(cand) not in seen_ids:
            seen_ids.add(id(cand))
            extractors.append(cand)
    return extractors


from shared.focus import FOCUS_ALIASES  # noqa: E402,F401


def transfer_cnn_weights(src_path: Path, dst_model: PPO | SAC, freeze_cnn: bool = False) -> int:
    """Transfer trained CNN backbone weights (works across 2-action <-> 3-action & PPO <-> SAC)."""
    src_model: Optional[PPO | SAC] = None
    for cls in (SAC, PPO):
        try:
            src_model = cls.load(str(src_path), device="cpu")
            break
        except Exception:
            continue
    src_extractors = _iter_feature_extractors(src_model) if src_model is not None else []
    if src_extractors:
        src_state = {k: v.detach().cpu().clone() for k, v in src_extractors[0].state_dict().items()}
    else:
        from stable_baselines3.common.save_util import load_from_zip_file

        try:
            _, params, _ = load_from_zip_file(str(src_path), device="cpu")
        except Exception as exc:
            raise ValueError(f"Could not load source checkpoint for transfer learning: {src_path}") from exc
        pol = (params or {}).get("policy", {})
        prefix = next((p for p in ("actor.features_extractor.", "features_extractor.") if any(k.startswith(p) for k in pol)), "")
        src_state = {
            k[len(prefix):]: v.detach().cpu().clone()
            for k, v in pol.items()
            if k.startswith(prefix + "image_net.") or k.startswith(prefix + "cnn.") or (not prefix and k.startswith("cnn."))
        }
        if not src_state:
            raise ValueError(f"Could not load source checkpoint for transfer learning: {src_path}")

    transferred = 0
    for dst_ext in _iter_feature_extractors(dst_model):
        dst_state = dst_ext.state_dict()
        compatible = {}
        for k, v in src_state.items():
            for dk in (k, f"image_net.{k}"):  # GTAFeaturesExtractor nests the Nature-CNN
                if dk in dst_state and dst_state[dk].shape == v.shape:
                    compatible[dk] = v
                    break
                if (dk in dst_state and v.ndim == 4 and dst_state[dk].ndim == 4 and dst_state[dk].shape[0] == v.shape[0]
                        and dst_state[dk].shape[2:] == v.shape[2:] and dst_state[dk].shape[1] != v.shape[1]):
                    # first convolution of a picture with another number of channels (grey x4 -> colour x3 ...): the edge filters it learned are
                    # copied to every input channel (grey = the average of the colours), so the new network starts with working edge detectors
                    cin_src, cin_dst = v.shape[1], dst_state[dk].shape[1]
                    compatible[dk] = (v.mean(dim=1, keepdim=True).repeat(1, cin_dst, 1, 1) * (cin_src / cin_dst)).to(dst_state[dk].dtype)
                    break
        dst_ext.load_state_dict(compatible, strict=False)
        if freeze_cnn:
            for name, param in dst_ext.named_parameters():
                if name in compatible:
                    param.requires_grad = False
        transferred += 1

    print(
        f"[TRANSFER] Loaded CNN visual backbone from {src_path} into {transferred} "
        f"module(s) (freeze_cnn={freeze_cnn})"
    )
    return transferred


def run_random_test(env: RemoteGTAVEnv, steps: int = 100) -> dict[str, float]:
    obs, info = env.reset()
    img = obs["image"] if isinstance(obs, dict) else obs
    print(f"[TEST] Initial obs shape={img.shape} dtype={img.dtype} vec={'vec' in obs if isinstance(obs, dict) else False} info={info}")

    latencies_ms: list[float] = []
    total_reward = 0.0
    episodes = 1

    t_start = time.perf_counter()
    for step_idx in range(1, steps + 1):
        action = env.action_space.sample()
        t0 = time.perf_counter()
        obs, reward, terminated, truncated, step_info = env.step(action)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        total_reward += reward

        if step_idx % 20 == 0 or terminated or truncated:
            print(
                f"Step {step_idx:3d}/{steps} | act=({action[0]:+.2f},{action[1]:+.2f},{action[2]:+.2f}) | "
                f"r={reward:+.2f} | term={terminated} | lat={lat_ms:5.1f} ms"
            )

        if terminated or truncated:
            episodes += 1
            env.reset()

    total_sec = max(1e-6, time.perf_counter() - t_start)
    avg_fps = steps / total_sec
    return {
        "fps": avg_fps,
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "total_reward": total_reward,
        "episodes": float(episodes),
    }


def train_agent(
    env: RemoteGTAVEnv,
    algo: str,
    total_timesteps: int,
    save_dir: Path,
    batch_size: int = 256,
    resume_path: str | None = None,
    device: str = "cuda",
    fresh: bool = False,
    transfer_from: str | None = None,
    freeze_cnn: bool = False,
    rolling_save_steps: int = 250,
    buffer_size: int = 50_000,
    gradient_steps: int = 2,
    learning_starts: int = 256,
    n_epochs: int = 12,
    shift_pad: int = 4,
) -> Path:
    resolved_device = resolve_training_device(device)
    save_dir.mkdir(parents=True, exist_ok=True)
    monitored = Monitor(env)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(500, total_timesteps // 10),
        save_path=str(save_dir),
        name_prefix=f"gtav_{algo}_v2",
    )
    rolling_cb = RollingCheckpointCallback(
        save_dir=save_dir,
        algo=algo,
        save_every_steps=min(max(500, rolling_save_steps), max(50, total_timesteps // 4)),
        replay_every_steps=10_000,
        env_ref=env,
    )
    telem_cb = LiveTelemetryLogCallback(print_every_steps=20)

    chosen_resume: Optional[Path] = None
    if resume_path and os.path.exists(resume_path):
        chosen_resume = Path(resume_path)
    elif not fresh and not transfer_from:
        chosen_resume = find_latest_checkpoint(save_dir, algo)
        if chosen_resume is None:
            # Seamlessly seed CNN from an earlier Phase 1 (2-action) checkpoint if present
            legacy_sac = save_dir / f"gtav_{algo}_latest.zip"
            if legacy_sac.exists():
                transfer_from = str(legacy_sac)

    dict_obs = isinstance(env.observation_space, gym_spaces.Dict)
    policy_name = "MultiInputPolicy" if dict_obs else "CnnPolicy"
    extractor_kwargs = {"features_dim": 512, "shift_pad": shift_pad}

    reset_num_timesteps = True
    if chosen_resume is not None:
        print(f"[TRAIN] Auto-resuming {algo.upper()} v2 from {chosen_resume} on {resolved_device}")
        cls = PPO if algo == "ppo" else SAC
        model = cls.load(str(chosen_resume), env=monitored, device=resolved_device)
        reset_num_timesteps = False
        replay_path = save_dir / f"gtav_{algo}_v2_replay.pkl"
        if algo == "sac" and replay_path.exists() and hasattr(model, "load_replay_buffer"):
            try:
                model.load_replay_buffer(str(replay_path))
            except Exception as exc:
                print(f"[WARN] Could not reload SAC replay buffer ({exc})")
    elif algo == "ppo":
        model = PPO(
            policy=policy_name,
            env=monitored,
            learning_rate=2.5e-4,
            n_steps=max(64, batch_size * 2),
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs={
                "features_extractor_class": GTAFeaturesExtractor,
                "features_extractor_kwargs": extractor_kwargs,
                "net_arch": {"pi": [512, 256], "vf": [512, 256]},
            },
            verbose=1,
            device=resolved_device,
        )
    else:
        eff_starts = min(learning_starts, max(batch_size, total_timesteps // 4))
        eff_train_freq = 4 if total_timesteps >= 1000 else 1
        model = SAC(
            policy=policy_name,
            env=monitored,
            learning_rate=3e-4,
            buffer_size=buffer_size,
            learning_starts=eff_starts,
            batch_size=batch_size,
            tau=0.005,
            gamma=0.99,
            train_freq=eff_train_freq,
            gradient_steps=gradient_steps,
            # optimize_memory_usage is not supported for Dict observations; with it off we can also
            # handle time-limit truncation correctly (no fake terminal state at max_episode_steps).
            optimize_memory_usage=not dict_obs,
            replay_buffer_kwargs={"handle_timeout_termination": dict_obs},
            policy_kwargs={
                "features_extractor_class": GTAFeaturesExtractor,
                "features_extractor_kwargs": extractor_kwargs,
                "net_arch": [512, 512],
            },
            verbose=1,
            device=resolved_device,
        )

    if chosen_resume is None and transfer_from:
        src = Path(transfer_from)
        if not src.exists():
            raise FileNotFoundError(f"Transfer source checkpoint not found: {src}")
        transfer_cnn_weights(src, model, freeze_cnn=freeze_cnn)

    csv_cb = StepCsvLoggerCallback(
        csv_path=save_dir / f"gtav_{algo}_metrics.csv",
        append=(not reset_num_timesteps) and (not fresh),
        flush_every_steps=20,
    )

    # If the Game PC / network drops, save weights + replay buffer, wait for it, and keep training
    _loss_saved = {"steps": -1}

    def _save_on_loss() -> None:
        if int(model.num_timesteps) == _loss_saved["steps"]:
            print("[NET] Nothing new since the last save - not saving again.", flush=True)
            return
        _loss_saved["steps"] = int(model.num_timesteps)
        save_rolling_state(model, save_dir, algo, include_replay=True)

    env.on_connection_lost = _save_on_loss

    completed_cleanly = False
    target_timesteps = (
        int(model.num_timesteps) + int(total_timesteps)
        if not reset_num_timesteps
        else int(total_timesteps)
    )
    try:
        model.learn(
            total_timesteps=target_timesteps,
            callback=[checkpoint_cb, rolling_cb, telem_cb, csv_cb],
            log_interval=1,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=False,
        )
        completed_cleanly = True
    except KeyboardInterrupt:
        print("\n[TRAIN] Interrupted (Ctrl+C) — saving latest v2 model before exiting...")
        saved = save_rolling_state(model, save_dir, algo)
        print(f"[TRAIN] Recovery checkpoint saved to {saved}")
    except Exception as exc:
        print(f"\n[TRAIN] Stopped due to error ({exc}) — saving recovery checkpoint...")
        saved = save_rolling_state(model, save_dir, algo)
        print(f"[TRAIN] Recovery checkpoint saved to {saved}")
        raise
    finally:
        csv_cb.close()

    latest_path = save_rolling_state(model, save_dir, algo)
    if completed_cleanly:
        out_path = save_dir / f"gtav_{algo}_v2_final.zip"
        model.save(str(out_path))
        print(f"[TRAIN] Saved final model to {out_path} (latest={latest_path})")
        return out_path
    return latest_path


def evaluate_agent(
    env: RemoteGTAVEnv,
    model_path: Path,
    algo: str,
    steps: int = 500,
    device: str = "cuda",
    episodes: int = 0,
    report_path: Optional[Path] = None,
) -> dict[str, float]:
    """Deterministic benchmark. Runs `episodes` episodes (or `steps` total steps if episodes=0).

    Reports per-episode return (unscaled), steps survived, farthest displacement and why it ended,
    so versions of the reward/policy can be compared on something other than training reward.
    """
    resolved_device = resolve_training_device(device)
    cls = PPO if algo == "ppo" else SAC
    model = cls.load(str(model_path), env=env, device=resolved_device)
    obs, _ = env.reset()
    scale = float(getattr(env, "reward_scale", 1.0)) or 1.0
    rows: list[dict[str, Any]] = []
    ep_ret = 0.0
    ep_len = 0
    total_steps = 0
    last_info: dict[str, Any] = {}
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_ret += reward / scale
        ep_len += 1
        total_steps += 1
        last_info = info
        if total_steps % 25 == 0:
            print(f"[EVAL step {total_steps}] ep_ret={ep_ret:+.1f} ep_len={ep_len} speed={info.get('speed', 'n/a')}", flush=True)
        if terminated or truncated:
            reason = (
                "truncated" if truncated and not terminated
                else "wrecked" if last_info.get("wrecked")
                else "crashed" if last_info.get("crashed")
                else "stuck" if last_info.get("stuck")
                else "other"
            )
            rows.append(
                {
                    "return": round(ep_ret, 2),
                    "steps": ep_len,
                    "max_disp_m": float(last_info.get("max_disp") or 0.0),
                    "end": reason,
                }
            )
            print(f"[EVAL episode {len(rows)}] {rows[-1]}", flush=True)
            ep_ret, ep_len = 0.0, 0
            obs, _ = env.reset()
            if episodes > 0 and len(rows) >= episodes:
                break
        if episodes <= 0 and total_steps >= steps:
            break
    if not rows:  # no episode finished in the step budget
        rows.append({"return": round(ep_ret, 2), "steps": ep_len, "max_disp_m": float(last_info.get("max_disp") or 0.0), "end": "unfinished"})
    summary = {
        "episodes": float(len(rows)),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_max_disp_m": float(np.mean([r["max_disp_m"] for r in rows])),
        "best_max_disp_m": float(np.max([r["max_disp_m"] for r in rows])),
        "crash_rate": float(np.mean([r["end"] in ("crashed", "wrecked") for r in rows])),
    }
    print("[EVAL SUMMARY] " + ", ".join(f"{k}={v:.2f}" for k, v in summary.items()), flush=True)
    if report_path is not None:
        import json

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({"model": str(model_path), "summary": summary, "episodes": rows}, indent=2),
            encoding="utf-8",
        )
        print(f"[EVAL] Report written to {report_path}")
    return summary


def run_supervised(run_once, env: Any, max_restarts: int) -> Any:
    """Run `run_once(attempt)`; if it crashes for any reason (not Ctrl+C), the training already saved a checkpoint,
    so wait a few seconds and resume from it (attempt > 0 never uses --fresh / --transfer-from again)."""
    import traceback

    attempt = 0
    while True:
        try:
            return run_once(attempt)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            attempt += 1
            print(f"\n[SUPERVISOR] Training crashed: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            if max_restarts > 0 and attempt > max_restarts:
                print(f"[SUPERVISOR] Giving up after {max_restarts} automatic restarts.", flush=True)
                raise
            try:
                env._drop_connection()
            except Exception:
                pass
            print(
                f"[SUPERVISOR] Restarting automatically in 5 s (restart #{attempt}); resuming from the latest "
                f"checkpoint. Ctrl+C to quit.",
                flush=True,
            )
            time.sleep(5.0)


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Phase 2 Remote GTA V RL client & trainer (System B)")
    parser.add_argument("--mode", choices=("test", "train", "eval", "play", "distill", "selector"), default="test",
                        help="distill: merge all agents into one unified model (no game needed). selector: train the activity selector from the recordings")
    parser.add_argument(
        "--host",
        default=settings.game_host,
        help="Game PC IP, or 'auto' to find it on the LAN (also used automatically if the IP does not answer)",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_RL_PORT)
    parser.add_argument("--transport", choices=("tcp", "zmq"), default="tcp")
    parser.add_argument("--algo", choices=("ppo", "sac"), default="sac")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total training steps before stopping (default 1,000,000; 0 = run until Ctrl+C in split mode)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--gradient-steps", type=int, default=4)
    parser.add_argument("--buffer-size", type=int, default=20_000, help="Replay size PER AGENT (Dict obs: ~107 KB/step in RAM)")
    parser.add_argument("--learning-starts", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=12)
    parser.add_argument("--device", choices=("cuda", "auto", "cpu"), default="cuda")
    parser.add_argument("--save-dir", default="models/rl_checkpoints")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--objective", choices=("balanced", "calm", "rogue"), default="balanced")
    parser.add_argument("--driving-only", action="store_true", help="Terminate episode immediately when on foot")
    parser.add_argument("--transfer-from", default="")
    parser.add_argument("--freeze-cnn", action="store_true")
    parser.add_argument(
        "--task",
        choices=("random", "file", "free", "drive", "foot", "evade", "all"),
        default=None,
        help="Command for the agent. train default: random (learns to obey all tasks). play default: free. "
        "'all' (eval only) benchmarks every task in turn. 'file' hot-reloads <save-dir>/task.json ({\"task\": \"drive\"}) so you can change it live.",
    )
    parser.add_argument("--task-switch-sec", type=float, default=240.0, help="random mode: re-roll the task every N game seconds")
    parser.add_argument(
        "--reconnect-timeout-min",
        type=float,
        default=0.0,
        help="If the Game PC becomes unreachable: save, then wait this many minutes for it (0 = wait forever)",
    )
    parser.add_argument(
        "--bc-weight",
        type=float,
        default=1.0,
        help="Strength of imitation learning on your demonstrations (press H in the game to play yourself); 0 = off",
    )
    parser.add_argument(
        "--action-repeat",
        type=int,
        default=1,
        help="Client-side repeat of each decision (N back-to-back ticks). The agent now chooses its own hold time (6th output), so 1 is right",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("unit", "points"),
        default="unit",
        help="unit: every scoring component is +1 or -1 (nothing, like kills, can dominate). points: the original point sizes",
    )
    parser.add_argument("--no-driving-quality", action="store_true",
                        help="Turn off the road-position / speed quality reward while driving (only the exact spec rules remain)")
    parser.add_argument("--reward-system", choices=("matrix", "spec"), default="matrix",
                        help="matrix (default): reward = weight[parameter, activity] x value over every telemetry value, edited in reward_matrix.csv. "
                             "spec: the earlier hand-written rules")
    parser.add_argument("--no-stats-broadcast", action="store_true", help="Do not stream the live statistics (score, rewards, deaths ...) to the Game PC HUD")
    parser.add_argument("--stats-port", type=int, default=5559, help="UDP port of the Game PC HUD")
    parser.add_argument("--no-telemetry-log", action="store_true",
                        help="Do not keep telemetry_log.csv (every telemetry value per decision, used by matrix_report to calibrate the reward matrix)")
    parser.add_argument("--no-hold", action="store_true", help="Ignore the hold output (every decision is a single tick, the old behaviour)")
    parser.add_argument("--drive-max-hold", type=float, default=0.20, help="Max seconds per driving decision (default 0.20 -> ~5-8 Hz reaction rate)")
    parser.add_argument("--foot-max-hold", type=float, default=0.50, help="Max seconds per on-foot decision (default 0.50 -> ~2-5 Hz reaction rate)")
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=3,
        help="Stale model files are deleted automatically; keep the newest N of each kind (default 3)",
    )
    parser.add_argument("--no-cleanup", action="store_true", help="Never delete old checkpoints / replay backups")
    parser.add_argument(
        "--legacy-rewards",
        action="store_true",
        help="Use the old per-step reward shaping instead of the points-per-second scoring spec",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=20,
        help="Automatic restarts after a crash (training resumes from the latest checkpoint). 0 = never restart.",
    )
    parser.add_argument("--on-foot-limit-min", type=float, default=5.0, help="Minutes on foot before the LINEAR penalty starts")
    parser.add_argument(
        "--policy-mode",
        choices=("split", "single"),
        default="split",
        help="split = separate driving + on-foot SAC specialists trained together in one run (default); "
        "single = legacy one-policy-for-everything",
    )
    parser.add_argument("--reward-scale", type=float, default=None,
                        help="Multiply rewards seen by the learner (default: 1.0 for the matrix, whose values are already about +-1; 0.1 for the old point rules)")
    parser.add_argument("--shift-pad", type=int, default=None, help="DrQ random-shift augmentation pixels (0 = off; default: the profile's value)")
    parser.add_argument("--coach", type=float, default=0.0, help="Share (0..0.9) of the DRIVING time in which a scripted coach drives and the trainer learns from it like from your F11 demonstrations (marked human in the log, never counted as the agent). 0 = off")
    parser.add_argument("--shoot-drill", action="store_true", help="In the shoot-practice activity: stand still and scan / shoot for 25 s (no idle penalty), then walk 3 s to a new spot, repeat")
    parser.add_argument("--focus", default="", help="Train ONE thing only: calm | rogue | shoot | fight | explore | vehicle | rogue_agent (or an activity name). The activity is locked to it "
                        "(whatever the Game PC menu says) and only the matching agent learns; the others keep their weights")
    parser.add_argument("--reward-vector", action="store_true", help="Also give the agent the per-group reward of the last decision (what paid / what cost, not only the sum). Changes the network input: a NEW run (an old checkpoint cannot be resumed)")
    parser.add_argument("--no-vector-obs", action="store_true", help="Legacy image-only observations (no speed/heading/objective vector)")
    parser.add_argument("--eval-episodes", type=int, default=0, help="Eval mode: run N episodes instead of --steps")
    parser.add_argument("--frame-profile", default=None,
                        help="Override the picture mode of the .env file (FRAME_COLOR / FRAME_SIZE): fast = 84x160 grey, quality = 128x224 RGB, "
                             "hd = 180x320 RGB, or HxW[xC] e.g. 320x320x3. The Game PC follows automatically.")
    parser.add_argument("--vision", choices=("cnn", "resnet18"), default="cnn",
                        help="cnn: the small Nature-CNN on the 4-frame stack (default). resnet18: ALSO a frozen ImageNet ResNet-18 on the newest frame "
                             "(better features from little data, but 2-3x slower updates)")
    parser.add_argument("--aux-weight", type=float, default=0.0,
                        help="Auxiliary task: the vision network also predicts the game's numbers from the picture (0 = off)")
    parser.add_argument("--skill-buffer-size", type=int, default=8000,
                        help="Replay size of each extra skill agent (activities with their own agent)")
    parser.add_argument("--unified", action="store_true", help="play/eval: use the distilled unified model for every situation")
    parser.add_argument("--auto-activity", action="store_true",
                        help="play/eval: the learned selector chooses the activity while the Game PC says 'mix' (train it with --mode selector)")
    parser.add_argument("--distill-epochs", type=int, default=4)
    parser.add_argument("--selector-epochs", type=int, default=6)
    args = parser.parse_args()
    try:
        import shutil as _sh

        _free = _sh.disk_usage(Path(args.save_dir).resolve().anchor or ".").free / 1e9
        if _free < 3.0:
            print(f"[DISK] !!! only {_free:.2f} GB free on the drive of {args.save_dir}: checkpoints and replay buffers will be cut off. Free at least 15 GB.", flush=True)
    except Exception:
        pass
    if args.reward_scale is None:
        args.reward_scale = 1.0 if args.reward_system == "matrix" else 0.1

    from shared.frame_profiles import get_profile

    from shared.frame_profiles import profile_from_settings

    profile = get_profile(args.frame_profile) if args.frame_profile else profile_from_settings(settings.frame_color, settings.frame_size)
    args.frame_profile = profile.name
    print(f"[PICTURE] {'COLOUR' if profile.channels == 3 else 'grey'} {profile.height}x{profile.width}, {profile.stack} frames "
          f"(set FRAME_COLOR / FRAME_SIZE in the .env file to change it)", flush=True)
    if args.shift_pad is None:
        args.shift_pad = profile.shift_pad
    if args.buffer_size > profile.max_buffer:
        print(f"[PROFILE] '{profile.name}' ({profile.height}x{profile.width}, {'RGB' if profile.channels == 3 else 'grey'}, {profile.stack} frames): "
              f"replay buffer {args.buffer_size} -> {profile.max_buffer} steps (~{profile.max_buffer * profile.bytes_per_step / 2**30:.1f} GB on disk per agent)", flush=True)
        args.buffer_size = profile.max_buffer
    args.skill_buffer_size = min(args.skill_buffer_size, max(1000, profile.max_buffer * 2 // 5))
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cleanup_protect = tuple(p for p in (args.transfer_from, args.model_path) if p)
    if args.mode == "train" and not args.no_cleanup:
        from compute_brain.cleanup import cleanup_checkpoints

        cleanup_checkpoints(save_dir, keep=args.keep_checkpoints, protect=cleanup_protect)
    if args.mode == "distill":
        from compute_brain.distill import distill

        distill(save_dir, device=args.device, epochs=args.distill_epochs)
        return
    if args.mode == "selector":
        from compute_brain.selector import train_selector

        train_selector(save_dir, device=args.device, epochs=args.selector_epochs)
        return
    obj_file = save_dir / "objective.json"
    obj_file.write_text(f'{{"objective": "{args.objective}"}}\n', encoding="utf-8")

    from compute_brain.discovery import discover_game_host, resolve_game_host

    host = args.host
    host_resolver = None
    if args.transport == "tcp":
        host = resolve_game_host(args.host, args.port)  # 'auto' / unreachable IP -> find the Game PC on the LAN
        host_resolver = lambda: discover_game_host(args.port, beacon_wait=1.0, verbose=False)
    print(f"[ENV] Connecting to System A at {args.transport}://{host or '(searching...)'}:{args.port} (objective={args.objective}, on_foot_rl={not args.driving_only}) ...")
    from compute_brain.reward_engine import LocalRewardEngine
    rules_file = save_dir / "custom_rewards.json"
    if not rules_file.exists():
        rules_file.write_text(
            '{"_help": "rules: field (any telemetry field, e.g. hits_head or x_my_query), mode (delta|neg_delta|level|flag), '
            'weight, optional tasks, objectives, max_per_step. Hot-reloaded.", "rules": []}',
            encoding="utf-8",
        )
    reward_engine = LocalRewardEngine(
        spec_scoring=not args.legacy_rewards,
        agent_controls_exit=True,
        custom_rules_file=rules_file,
        objective=args.objective,
        objective_file=obj_file,
        terminate_on_foot=args.driving_only,
        on_foot_grace_sec=args.on_foot_limit_min * 60.0,
    )
    reward_engine.driving_quality = not args.no_driving_quality
    from compute_brain.scoreboard import ScoreBoard
    from compute_brain.tasks import TaskManager

    task_mode = args.task or ("random" if args.mode == "train" else "free")
    task_file = save_dir / "task.json"
    if task_mode == "file" and not task_file.exists():
        task_file.write_text('{"task": "free"}', encoding="utf-8")
    task_manager = TaskManager(task_mode, switch_sec=args.task_switch_sec, task_file=task_file)
    print(f"[TASK] mode={task_mode} start={task_manager.current}", flush=True)
    env = RemoteGTAVEnv(
        task_manager=task_manager,
        raw_dump_path=str(save_dir / "last_raw.json"),
        scoreboard=ScoreBoard(
            save_dir / ("scoreboard.json" if args.mode == "train" else f"scoreboard_{args.mode}.json"),
            save_dir / ("scoreboard.txt" if args.mode == "train" else f"scoreboard_{args.mode}.txt"),
            resume=(args.mode == "train" and not args.fresh),  # eval / play scores never mix into the training total
        ),
        reconnect_timeout_sec=args.reconnect_timeout_min * 60.0,
        host_resolver=host_resolver,
        host=host,
        port=args.port,
        transport=args.transport,
        reward_engine=reward_engine,
        vector_obs=not args.no_vector_obs,
        reward_vector=args.reward_vector,
        coach_share=args.coach,
        shoot_drill=args.shoot_drill,
        focus=args.focus,
        reward_scale=1.0 if args.mode in ("test", "play") else args.reward_scale,
        action_repeat=args.action_repeat,
        unit_rewards=(args.reward_mode == "unit"),
        activities_path=str(save_dir / "activities.json"),
        constraints_path=str(save_dir / "constraints.json"),
        use_hold=not args.no_hold,
        drive_max_hold_sec=args.drive_max_hold,
        foot_max_hold_sec=args.foot_max_hold,
        frame_profile=args.frame_profile,
        reward_system=args.reward_system,
        matrix_path=str(save_dir / "reward_matrix.csv") if args.reward_system == "matrix" else None,
        telemetry_log_path=None if args.no_telemetry_log else str(save_dir / "telemetry_log.csv"),
        stats_port=None if (args.no_stats_broadcast or args.mode == "test") else args.stats_port,
    )
    try:
        if args.mode == "test":
            run_random_test(env, steps=args.steps)
        elif args.mode == "train" and args.policy_mode == "split":
            if args.algo != "sac":
                raise SystemExit("--policy-mode split supports --algo sac only")
            from compute_brain.multi_policy import train_multi

            def _run_split(attempt: int) -> Any:
                return train_multi(
                    env=env,
                    save_dir=Path(args.save_dir),
                    total_timesteps=args.timesteps,
                    batch_size=args.batch_size,
                    device=args.device,
                    fresh=args.fresh and attempt == 0,
                    transfer_from=(args.transfer_from or None) if attempt == 0 else None,
                    freeze_cnn=args.freeze_cnn,
                    buffer_size=args.buffer_size,
                    gradient_steps=args.gradient_steps,
                    learning_starts=args.learning_starts,
                    shift_pad=args.shift_pad,
                    cleanup_keep=None if args.no_cleanup else args.keep_checkpoints,
                    protect_paths=cleanup_protect,
                    bc_weight=args.bc_weight,
                    aux_weight=args.aux_weight,
                    skill_buffer_size=args.skill_buffer_size,
                    vision=args.vision,
                )

            run_supervised(_run_split, env, args.max_restarts)
        elif args.mode == "train":
            def _run_single(attempt: int) -> Any:
                return train_agent(
                    env=env,
                    algo=args.algo,
                    total_timesteps=args.timesteps,
                    save_dir=Path(args.save_dir),
                    batch_size=args.batch_size,
                    resume_path=args.model_path or None,
                    device=args.device,
                    fresh=args.fresh and attempt == 0,
                    transfer_from=(args.transfer_from or None) if attempt == 0 else None,
                    freeze_cnn=args.freeze_cnn,
                    buffer_size=args.buffer_size,
                    gradient_steps=args.gradient_steps,
                    learning_starts=args.learning_starts,
                    n_epochs=args.n_epochs,
                    shift_pad=args.shift_pad,
                )

            run_supervised(_run_single, env, args.max_restarts)
        elif args.policy_mode == "split":
            from compute_brain.multi_policy import evaluate_multi

            play = args.mode == "play"
            if task_mode == "all":
                from compute_brain.tasks import TASKS

                per_task: dict[str, dict[str, float]] = {}
                for name in TASKS:
                    env.task_manager = TaskManager(name)
                    print(f"[EVAL] ===== task: {name} =====", flush=True)
                    per_task[name] = evaluate_multi(
                        env,
                        save_dir=Path(args.save_dir),
                        steps=args.steps,
                        episodes=args.eval_episodes,
                        device=args.device,
                        report_path=Path(args.save_dir) / f"eval_report_{name}.json",
                    )
                print("[EVAL ALL TASKS] " + " | ".join(
                    f"{n}: ret={v['mean_return']:+.1f} crash={v['crash_rate']:.2f} escapes={v['police_escapes']:.0f} "
                    f"cop_kills={v['cops_killed']:.0f} drv_share={v['driving_step_share']:.2f}"
                    for n, v in per_task.items()), flush=True)
                return
            evaluate_multi(
                env,
                save_dir=Path(args.save_dir),
                steps=10**9 if play else args.steps,
                episodes=args.eval_episodes,
                device=args.device,
                report_path=None if play else Path(args.save_dir) / "eval_report_split.json",
                unified=args.unified,
                selector_path=(Path(args.save_dir) / "selector.pt") if args.auto_activity else None,
            )
        else:
            model_path = Path(args.model_path) if args.model_path else find_latest_checkpoint(Path(args.save_dir), args.algo)
            if model_path is None or not model_path.exists():
                raise SystemExit("No checkpoint found to evaluate (pass --model-path).")
            evaluate_agent(
                env,
                model_path=model_path,
                algo=args.algo,
                steps=args.steps,
                device=args.device,
                episodes=args.eval_episodes,
                report_path=Path(args.save_dir) / "eval_report.json",
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
