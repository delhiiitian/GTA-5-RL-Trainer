"""Pre-flight check ("doctor") for the trainer PC: run it before a long training and after any change.

    python -m compute_brain.doctor [--host auto] [--save-dir models/rl_checkpoints]

It checks the machine (GPU, memory, disk), the saved models (readable? which layout?), the Game PC (reachable, server version,
which telemetry fields really arrive, activity list in sync) and prints a clear OK / WARN / FAIL line for each, with the fix.
Exit code 0 = ready to train, 1 = something must be fixed first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Callable

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def _line(level: str, what: str, detail: str = "") -> str:
    print(f"[{level}] {what}" + (f" - {detail}" if detail else ""), flush=True)
    return level


def check_machine(save_dir: Path) -> list[str]:
    out = []
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out.append(_line(OK, "GPU", f"{p.name}, {p.total_memory / 2**30:.1f} GB VRAM, torch {torch.__version__}"))
        else:
            out.append(_line(WARN, "GPU", "CUDA not available: training will be very slow (use --device cpu only for tests)"))
    except Exception as exc:
        out.append(_line(FAIL, "PyTorch", f"cannot import torch ({exc})"))
    try:
        import psutil

        vm = psutil.virtual_memory()
        free_gb = vm.available / 2**30
        out.append(_line(OK if free_gb >= 8 else WARN, "free RAM", f"{free_gb:.1f} GB of {vm.total / 2**30:.1f} GB"
                         + ("" if free_gb >= 8 else "  -> close other programs / stop a second trainer")))
    except Exception:
        out.append(_line(WARN, "RAM", "psutil missing, not checked (pip install psutil)"))
    usage = shutil.disk_usage(save_dir if save_dir.exists() else save_dir.parent)
    free = usage.free / 2**30
    out.append(_line(OK if free >= 15 else (WARN if free >= 6 else FAIL), "free disk (checkpoints / replay)", f"{free:.1f} GB"
                     + ("" if free >= 15 else "  -> the replay buffers need ~4.5 GB for two agents plus ~1 GB per skill agent")))
    return out


def check_models(save_dir: Path) -> list[str]:
    out = []
    mp = save_dir / "reward_matrix.csv"
    if mp.exists():
        try:
            from compute_brain.reward_matrix import RewardMatrix

            m = RewardMatrix(mp)
            out.append(_line(OK, "reward matrix", f"{len(m.rows)} rows x {len(m.columns)} profiles ({', '.join(c for c in m.columns if c != 'ALL')}) in {mp.name}"))
        except Exception as exc:
            out.append(_line(FAIL, "reward matrix", f"{mp.name} cannot be read ({exc})"))
    else:
        out.append(_line(OK, "reward matrix", "will be created with the defaults at the first start (models\\rl_checkpoints\\reward_matrix.csv)"))
    zips = sorted(save_dir.glob("gtav_sac_*_latest.zip"))
    if not zips:
        return [_line(OK, "saved models", "none yet (a fresh start)")]
    from compute_brain.multi_policy import _valid_zip

    for z in zips:
        name = z.name[len("gtav_sac_"):-len("_latest.zip")]
        if ".old_" in name:
            continue
        out.append(_line(OK if _valid_zip(z) else FAIL, f"checkpoint '{name}'",
                         f"{z.stat().st_size / 2**20:.0f} MB" if _valid_zip(z) else "unreadable / cut off: it is moved aside and rebuilt automatically at the next start"))
    for d in sorted(save_dir.glob("replay_*")):
        meta = d / "meta.json"
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            out.append(_line(OK, f"replay buffer {d.name}", f"{m.get('pos', 0) if not m.get('full') else m['buffer_size']} steps stored on disk"))
        except Exception:
            out.append(_line(WARN, f"replay buffer {d.name}", "no meta.json yet (empty or never flushed)"))
    return out


def check_game_pc(host: str, port: int, save_dir: Path, timeout: float = 20.0) -> list[str]:
    out = []
    try:
        from compute_brain.remote_gtav_env import RemoteGTAVEnv
        from compute_brain.discovery import resolve_game_host
        from shared.telemetry_schema import FIELDS

        h = resolve_game_host(host, port)
        env = RemoteGTAVEnv(host=h, port=port, timeout_sec=timeout, activities_path=str(save_dir / "activities.json"))
        _, info = env.reset()
        raw = info.get("raw") or {}
        out.append(_line(OK, "Game PC reachable", f"{h}:{port}"))
        try:
            from compute_brain.config import Settings

            st = Settings()
            fs = tuple(env._last_frame.shape) if env._last_frame is not None else ()
            out.append(_line(OK, "picture", f"{'COLOUR' if st.frame_color else 'grey'} {st.frame_size or 'default size'} (FRAME_COLOR / FRAME_SIZE in .env); "
                             f"the Game PC sends {fs}"))
        except Exception:
            pass
        ver = info.get("server_version")
        out.append(_line(OK if ver and str(ver) >= "v4" else WARN, "server version", str(ver or "unknown (old server: copy the new rl_server.py)")))
        have = [f for f in FIELDS if f in raw]
        out.append(_line(OK if len(have) >= 60 else WARN, "telemetry fields arriving", f"{len(have)} of {len(FIELDS)}"
                         + ("" if len(have) >= 60 else "  -> RLTelemetry.cs on the Game PC is old / not reloaded (press Insert in game)")))
        for need in ("cam_pitch", "is_free_aiming", "ped_speed", "hits_head"):
            if need not in raw:
                out.append(_line(WARN, f"field '{need}' missing", "body-part hits / aiming / pitch will not work until the new script runs"))
        for extra in ("x_cutscene", "x_faded_out"):
            if extra not in raw:
                out.append(_line(WARN, f"field '{extra}' missing", "copy game_computer\\telemetry_extra.txt to <GTA V>\\scripts\\ (cut-scene filter)"))
        out.append(_line(OK, "activities", f"{len(env.registry.items)} known, list v{env.registry.version}"))
        env.close()
    except Exception as exc:
        out.append(_line(FAIL, "Game PC", f"{type(exc).__name__}: {str(exc)[:120]}  -> start run_rl_server.bat on the Game PC (GTA V running)"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-flight check for GTA V RL training")
    ap.add_argument("--save-dir", default="models/rl_checkpoints")
    ap.add_argument("--host", default="auto")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--no-game", action="store_true", help="skip the Game PC checks")
    a = ap.parse_args(argv)
    save_dir = Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results: list[str] = []
    checks: list[Callable[[], list[str]]] = [lambda: check_machine(save_dir), lambda: check_models(save_dir)]
    if not a.no_game:
        checks.append(lambda: check_game_pc(a.host, a.port, save_dir))
    for c in checks:
        results += c()
    bad = results.count(FAIL)
    print(f"\n{'READY' if not bad else 'NOT READY'}: {results.count(OK)} ok, {results.count(WARN)} warnings, {bad} failures", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
