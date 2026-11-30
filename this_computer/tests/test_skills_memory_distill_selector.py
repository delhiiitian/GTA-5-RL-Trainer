"""Skill agents, memory (GRU over recent decisions), pretrained vision, auxiliary head, distillation and the learned selector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces

from compute_brain.multi_policy import (
    ModeAgent,
    _mmap_dir,
    _model_path,
    _new_sac,
    _SpaceStubEnv,
    build_agents,
    load_policy_fn,
    pick_agent,
)
from compute_brain.remote_gtav_env import HIST_DIM, HIST_STEPS, VEC_BASE_DIM, VEC_OBS_DIM, RemoteGTAVEnv
from shared.activities import ACTIVITY_SLOTS, ActivityRegistry
from shared.telemetry_schema import TELE_DIM


def _space(with_hist: bool = True) -> spaces.Dict:
    d = {
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "tele": spaces.Box(-30, 30, (TELE_DIM,), np.float32),
    }
    if with_hist:
        d["hist"] = spaces.Box(-5, 5, (HIST_STEPS, HIST_DIM), np.float32)
    return spaces.Dict(d)


ACT = spaces.Box(-1, 1, (6,), np.float32)


def _obs(activity: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vec = np.zeros(VEC_OBS_DIM, np.float32)
    vec[:20] = rng.random(20)
    vec[VEC_BASE_DIM + activity] = 1.0
    return {"image": rng.integers(0, 255, (4, 84, 160), dtype=np.uint8), "vec": vec,
            "tele": rng.random(TELE_DIM).astype(np.float32), "hist": rng.random((HIST_STEPS, HIST_DIM)).astype(np.float32)}


def _fill(agent: ModeAgent, activity: int, n: int = 70) -> None:
    for i in range(n):
        agent.store(_obs(activity, i), _obs(activity, i + 1), np.full(6, 0.2, np.float32), 1.0, False, False)


def _agent(tmp: Path, name: str, vision: str = "cnn") -> ModeAgent:
    model = _new_sac(_SpaceStubEnv(_space(), ACT), "cpu", 120, 16, 4, 20, _mmap_dir(tmp, name), vision)
    return ModeAgent(name, model, 20, 1, 1, 16)


# ---------------------------------------------------------------- memory in the observation
def test_the_observation_carries_a_memory_of_recent_decisions() -> None:
    env = RemoteGTAVEnv(host="127.0.0.1", port=1)
    assert env.observation_space["hist"].shape == (HIST_STEPS, HIST_DIM)
    env._last_raw = {"speed": 10.0, "in_vehicle": True, "wanted_level": 2}
    env._last_action = np.array([0.1, 1.0, -1, -1, -1, 0.5], np.float32)
    env._push_hist({"hold_sec_done": 2.0, "interrupt": "blocked"}, 0.8)
    env._push_hist({"hold_sec_done": 0.5}, -1.0)
    h = env._hist_array()
    assert h.shape == (HIST_STEPS, HIST_DIM) and not h[: HIST_STEPS - 2].any()  # older rows are empty padding in front
    assert h[-2, 9] == pytest.approx(0.5) and h[-2, 10] == pytest.approx(0.1) and h[-1, 12] == -1.0
    for _ in range(env.frame_stack):
        env._frames.append(np.zeros((84, 160), np.uint8))
    assert env._stacked_obs()["hist"].shape == (HIST_STEPS, HIST_DIM)


def test_actor_and_critic_read_the_memory_through_a_gru() -> None:
    model = _new_sac(_SpaceStubEnv(_space(), ACT), "cpu", 50, 8, 4, 10)
    assert model.actor.features_extractor.has_hist and hasattr(model.actor.features_extractor, "hist_net")
    obs = {k: v[None] for k, v in _obs(3).items()}
    a1, _ = model.predict(obs, deterministic=True)
    obs2 = {k: v.copy() for k, v in obs.items()}
    obs2["hist"] = np.zeros_like(obs2["hist"])
    a2, _ = model.predict(obs2, deterministic=True)
    assert a1.shape == (1, 6) and not np.allclose(a1, a2)  # the memory changes what the agent does


# ---------------------------------------------------------------- pretrained vision
def test_pretrained_resnet_branch_is_frozen_and_works() -> None:
    pytest.importorskip("torchvision")
    model = _new_sac(_SpaceStubEnv(_space(), ACT), "cpu", 50, 8, 4, 10, None, "resnet18")
    fe = model.actor.features_extractor
    assert fe.vision == "resnet18" and not any(p.requires_grad for p in fe.pre_backbone.parameters())
    assert any(p.requires_grad for p in fe.pre_head.parameters())
    action, _ = model.predict({k: v[None] for k, v in _obs(1).items()}, deterministic=True)
    assert action.shape == (1, 6)


# ---------------------------------------------------------------- skill agents
def test_an_activity_can_have_its_own_agent(tmp_path: Path) -> None:
    reg = ActivityRegistry()
    assert reg.get(4).agent == "shoot" and reg.get(1).agent == "auto"
    new = reg.add("parkour", agent="Park our!")
    assert new.agent == "park_our"  # cleaned into a safe file-name word (letters, digits, underscore)
    env = RemoteGTAVEnv(host="127.0.0.1", port=1)
    env.registry = reg
    env._activity_id = 4
    assert pick_agent(env, {"in_vehicle": False}) == "shoot"
    env._activity_id = 1
    assert pick_agent(env, {"in_vehicle": True}) == "driving" and pick_agent(env, {"in_vehicle": False}) == "on_foot"
    agents = build_agents(_SpaceStubEnv(_space(), ACT), tmp_path, "cpu", False, None, False, 100, 16, 1, 1, 20, 4, modes=("shoot",))
    assert set(agents) == {"shoot"}
    agents["shoot"].save(tmp_path, include_replay=True)
    assert _model_path(tmp_path, "shoot").exists() and (tmp_path / "replay_shoot" / "meta.json").exists()


def test_auxiliary_head_learns_to_predict_the_game_numbers(tmp_path: Path) -> None:
    a = _agent(tmp_path, "driving")
    a.setup_aux(1.0, tmp_path)
    _fill(a, 1, 80)
    a.steps = 40
    losses = []
    for _ in range(25):
        a.steps += a.train_freq * 2
        a.aux_step()
        losses.append(a.aux_loss)
    assert np.isfinite(losses[-1]) and losses[-1] <= losses[0]
    a.save(tmp_path, include_replay=False)
    assert (tmp_path / "aux_driving.pt").exists()


# ---------------------------------------------------------------- learned selector
def test_selector_learns_to_tell_activities_apart(tmp_path: Path) -> None:
    from compute_brain.selector import SelectorRunner, train_selector

    for name, act in (("driving", 1), ("on_foot", 3)):
        a = _agent(tmp_path, name)
        for i in range(120):
            o = _obs(act, i)
            o["image"][:] = 40 if act == 1 else 200  # an obvious visual difference between the two situations
            a.store(o, o, np.zeros(6, np.float32), 0.0, False, False)
        a.save(tmp_path, include_replay=True)
        del a
    path = train_selector(tmp_path, device="cpu", epochs=14, batch=16)
    assert path is not None and path.exists()
    runner = SelectorRunner(path, min_conf=0.5, patience=2)
    o = _obs(0, 1)
    o["image"][:] = 40
    picks = [runner.propose(o) for _ in range(4)]
    assert 1 in picks  # it recognised the "driving" situation without being told the activity
    # a single recorded activity is not enough to learn a choice
    solo = tmp_path / "solo"
    solo.mkdir()
    assert train_selector(solo, device="cpu") is None


# ---------------------------------------------------------------- distillation
def test_distillation_merges_the_agents_into_one_unified_model(tmp_path: Path) -> None:
    from compute_brain.distill import distill

    for name, act in (("driving", 1), ("on_foot", 3)):
        a = _agent(tmp_path, name)
        _fill(a, act, 90)
        a.save(tmp_path, include_replay=True)
        del a
    out = distill(tmp_path, device="cpu", epochs=2, batch=32, max_per_teacher=80)
    assert out is not None and out.exists()
    policy = load_policy_fn(_SpaceStubEnv(_space(), ACT), tmp_path, "cpu", unified=True)
    action = policy({k: v for k, v in _obs(1).items()}, "driving")
    assert action.shape == (6,) and np.all(np.abs(action) <= 1.0)


# ---------------------------------------------------------------- doctor / CLI wiring
def test_doctor_reports_machine_and_models_without_a_game(tmp_path: Path, capsys) -> None:
    from compute_brain.doctor import main

    (tmp_path / "gtav_sac_driving_latest.zip").write_bytes(b"PK cut off")  # a broken checkpoint must be reported, not crash
    code = main(["--no-game", "--save-dir", str(tmp_path)])
    text = capsys.readouterr().out
    assert code == 1 and "checkpoint 'driving'" in text and "NOT READY" in text and "free disk" in text


def test_new_command_line_modes_exist() -> None:
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "compute_brain.train_rl", "--help"], capture_output=True, text=True, timeout=120).stdout
    for flag in ("distill", "selector", "--vision", "--aux-weight", "--skill-buffer-size", "--unified", "--auto-activity", "--reward-mode", "--no-hold"):
        assert flag in out, flag
