"""Human demonstrations: stored, imitated, saved to their own file and reloaded."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from compute_brain.multi_policy import ModeAgent, _SpaceStubEnv, _new_sac
from compute_brain.remote_gtav_env import RemoteGTAVEnv  # noqa: F401  (spaces come from the env class)
from gymnasium import spaces


def _agent(tmp: Path) -> ModeAgent:
    obs_space = spaces.Dict({"image": spaces.Box(0, 255, (4, 84, 160), np.uint8), "vec": spaces.Box(-5, 5, (29,), np.float32)})
    act_space = spaces.Box(-1, 1, (5,), np.float32)
    model = _new_sac(_SpaceStubEnv(obs_space, act_space), "cpu", 300, 8, 4, 10)
    return ModeAgent("on_foot", model, 10, 1, 1, 8)


def _o(v: int) -> dict:
    return {"image": np.full((4, 84, 160), v, np.uint8), "vec": np.full((29,), v / 10.0, np.float32)}


def test_demonstrations_are_imitated_saved_and_reloaded(tmp_path: Path) -> None:
    a = _agent(tmp_path)
    assert a.load_demos(tmp_path) == 0
    a.bc_weight = 1.0
    a.bc_batch = 16
    target = np.array([0.5, 1.0, 0.0, -1.0, -1.0], np.float32)
    for i in range(60):
        a.store(_o(i % 5), _o((i + 1) % 5), target, 1.0, False, False, human=True)
    assert a.human_steps == 60 and a.demos.count == 60
    obs = {k: v[None] for k, v in _o(1).items()}
    first = float(np.abs(a.model.predict(obs, deterministic=True)[0] - target).mean())
    for _ in range(150):
        a.behaviour_clone()
    last = float(np.abs(a.model.predict(obs, deterministic=True)[0] - target).mean())
    assert last < first  # the actor moved toward the human's inputs
    a.save_demos(tmp_path)
    assert (tmp_path / "demos_on_foot" / "act.npy").exists() and a.demos.unsaved == 0
    import gc

    a.demos = None  # one agent owns the demo files at a time (Windows cannot replace files another object maps)
    gc.collect()
    b = _agent(tmp_path)
    assert b.load_demos(tmp_path) == 60 and b.demos.count == 60 and b.model.replay_buffer.size() == 60
    obs, acts = b.demos.sample(16)
    assert obs["image"].shape == (16, 4, 84, 160) and acts.shape == (16, 5)
    # more steps are appended to the files, the oldest dropped beyond the cap
    b.demos.cap = 70
    for i in range(30):
        b.store(_o(i % 5), _o((i + 1) % 5), target, 1.0, False, False, human=True)
    b.save_demos(tmp_path)
    assert b.demos.count == 70


def test_old_single_file_demos_are_converted(tmp_path: Path) -> None:
    n = 12
    np.savez_compressed(tmp_path / "gtav_demos_on_foot.npz", img=np.zeros((n, 4, 84, 160), np.uint8), vec=np.zeros((n, 29), np.float32),
                        nimg=np.zeros((n, 4, 84, 160), np.uint8), nvec=np.zeros((n, 29), np.float32),
                        act=np.zeros((n, 5), np.float32), rew=np.zeros(n, np.float32), done=np.zeros(n, bool))
    a = _agent(tmp_path)
    assert a.load_demos(tmp_path) == n and not (tmp_path / "gtav_demos_on_foot.npz").exists()


def test_corrupt_checkpoint_is_replaced_not_crashed_on(tmp_path: Path) -> None:
    from compute_brain.multi_policy import _atomic_save, build_agents, _model_path, _SpaceStubEnv as Stub

    obs_space = spaces.Dict({"image": spaces.Box(0, 255, (4, 84, 160), np.uint8), "vec": spaces.Box(-5, 5, (29,), np.float32)})
    stub = Stub(obs_space, spaces.Box(-1, 1, (5,), np.float32))
    good = _new_sac(stub, "cpu", 50, 8, 4, 10)
    _atomic_save(good, _model_path(tmp_path, "on_foot"))
    (tmp_path / "gtav_sac_driving_latest.zip").write_bytes(b"PK\x03\x04 cut off in the middle of a save")
    import compute_brain.multi_policy as mp

    mp._valid_zip = lambda p: p.name == "gtav_sac_on_foot_latest.zip"  # the tiny test model is below the real-size check
    agents = build_agents(stub, tmp_path, "cpu", False, None, False, 50, 8, 1, 1, 10, 4)
    assert set(agents) == {"driving", "on_foot"}
    assert list(tmp_path.glob("gtav_sac_driving_latest.old_*.zip"))  # the broken file was kept aside
    assert not list(tmp_path.glob("*.saving.zip"))
