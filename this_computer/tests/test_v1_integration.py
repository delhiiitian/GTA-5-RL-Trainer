"""v1 build glue: activity sync in the env, old demonstrations / checkpoints still usable after the layout change."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gymnasium import spaces

from compute_brain.demo_store import DemoStore
from compute_brain.multi_policy import ModeAgent, _model_path, _new_sac, _SpaceStubEnv, build_agents
from compute_brain.remote_gtav_env import ACTIVITY_SLOTS, VEC_BASE_DIM, VEC_OBS_DIM, RemoteGTAVEnv, build_vec_obs
from shared.activities import ActivityRegistry
from shared.telemetry_schema import TELE_DIM


def test_the_activity_chosen_on_the_game_pc_drives_task_objective_and_observation(tmp_path: Path) -> None:
    env = RemoteGTAVEnv(host="127.0.0.1", port=1, activities_path=str(tmp_path / "act.json"))
    game = ActivityRegistry()
    env._sync_activity({"activities": game.to_payload(), "activity_id": 1})  # "drive calm"
    assert env.task_manager.current == "drive" and env.reward_engine.objective_lock == "calm"
    assert env._stacked_obs.__func__ is not None
    v = build_vec_obs({"in_vehicle": True}, "calm", "drive", 0.0, None, 1, np.arange(6, dtype=np.float32) / 10.0)
    assert v.shape == (VEC_OBS_DIM,) and v[VEC_BASE_DIM + 1] == 1.0 and v[VEC_BASE_DIM + ACTIVITY_SLOTS + 2] == np.float32(0.2)
    env._sync_activity({"activity_id": 2})  # "drive rogue": free task, rogue objective
    assert env.task_manager.current == "free" and env.reward_engine.objective_lock == "rogue"
    env._sync_activity({"activity_id": 0})  # back to the mix: nothing is pinned any more
    assert env.reward_engine.objective_lock is None and env.task_manager._forced is None
    assert env.action_space.shape == (6,) and "tele" in env.observation_space.spaces


def test_hold_output_becomes_seconds_with_the_activity_cap(tmp_path: Path) -> None:
    # Default high-FPS caps keep driving responsive (~5-8 Hz) and foot responsive (~2-5 Hz)
    fast = RemoteGTAVEnv(host="127.0.0.1", port=1)
    fast._activity_id = 0
    fast._last_raw = {"in_vehicle": True}
    assert abs(fast._hold_seconds(1.0) - 0.20) < 1e-6
    fast._last_raw = {"in_vehicle": False}
    assert abs(fast._hold_seconds(1.0) - 0.50) < 1e-6

    # Custom higher caps still honour each activity's max_hold_sec
    env = RemoteGTAVEnv(host="127.0.0.1", port=1, drive_max_hold_sec=2.0, foot_max_hold_sec=4.0)
    env._activity_id = 4  # shoot practice: max hold 1.5 s
    env._last_raw = {"in_vehicle": False}
    assert env._hold_seconds(1.0) == 1.5 and abs(env._hold_seconds(-1.0) - 0.1) < 1e-6
    env._activity_id = 0
    assert env._hold_seconds(1.0) == 4.0
    env._last_raw = {"in_vehicle": True}
    assert env._hold_seconds(1.0) == 2.0


def test_old_demonstrations_are_padded_to_the_new_layout(tmp_path: Path) -> None:
    d = tmp_path / "demos"
    n = 5
    d.mkdir()
    for k, arr in {"img": np.zeros((n, 4, 84, 160), np.uint8), "vec": np.ones((n, 29), np.float32),
                   "nimg": np.zeros((n, 4, 84, 160), np.uint8), "nvec": np.ones((n, 29), np.float32),
                   "act": np.full((n, 5), 0.3, np.float32), "rew": np.zeros(n, np.float32), "done": np.zeros(n, bool)}.items():
        np.save(d / f"{k}.npy", arr)
    store = DemoStore(d, vec_dim=VEC_OBS_DIM, act_dim=6, activity0_index=VEC_BASE_DIM)
    obs, acts = store.sample(3)
    assert obs["vec"].shape == (3, VEC_OBS_DIM) and acts.shape == (3, 6)
    assert obs["vec"][0, VEC_BASE_DIM] == 1.0 and obs["vec"][0, 5] == 1.0  # old values kept, slot 0 ("mix") marked
    assert abs(acts[0, 5] - (-0.13)) < 1e-6 and acts[0, 0] == np.float32(0.3)


def test_an_old_checkpoint_is_converted_keeping_its_vision_weights(tmp_path: Path) -> None:
    old_obs = spaces.Dict({"image": spaces.Box(0, 255, (4, 84, 160), np.uint8), "vec": spaces.Box(-2, 2, (29,), np.float32)})
    old = _new_sac(_SpaceStubEnv(old_obs, spaces.Box(-1, 1, (5,), np.float32)), "cpu", 40, 8, 4, 10)
    for mode in ("driving", "on_foot"):
        old.save(str(_model_path(tmp_path, mode)))
    new_obs = spaces.Dict({"image": spaces.Box(0, 255, (4, 84, 160), np.uint8), "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
                           "tele": spaces.Box(-30, 30, (TELE_DIM,), np.float32)})
    stub = _SpaceStubEnv(new_obs, spaces.Box(-1, 1, (6,), np.float32))
    agents = build_agents(stub, tmp_path, "cpu", False, None, False, 40, 8, 1, 1, 10, 4)
    assert set(agents) == {"driving", "on_foot"}
    assert agents["driving"].model.action_space.shape == (6,)
    assert list(tmp_path.glob("gtav_sac_driving_latest.old_*.zip"))  # the old agent is kept as a backup
    old_cnn = old.actor.features_extractor.image_net.cnn[0].weight.detach().cpu().numpy()
    new_cnn = agents["driving"].model.actor.features_extractor.image_net.cnn[0].weight.detach().cpu().numpy()
    assert np.allclose(old_cnn, new_cnn)  # the pretrained vision layers were carried over


def test_the_shared_modules_are_identical_on_both_pcs() -> None:
    root = Path(__file__).resolve().parents[2]
    for name in ("rl_protocol", "activities", "constraints", "telemetry_schema", "frame_profiles", "reward_templates"):
        a = (root / "game_computer" / "shared" / f"{name}.py").read_bytes()
        b = (root / "this_computer" / "shared" / f"{name}.py").read_bytes()
        assert a == b, f"{name}.py differs between game_computer/shared and this_computer/shared"


def test_each_decision_is_worth_the_real_time_that_passed() -> None:
    import time

    from compute_brain.reward_engine import LocalRewardEngine

    e = LocalRewardEngine(spec_scoring=True)
    e.unsmoothed_dt = True
    e._last_wall = time.monotonic() - 3.0  # the previous decision was 3 s ago (a 2.7 s hold + trainer latency)
    assert abs(e._tick_dt() - 3.0) < 0.2
    e._last_wall = time.monotonic() - 0.1
    assert abs(e._tick_dt() - 0.1) < 0.05  # not smoothed with the long one
    legacy = LocalRewardEngine(spec_scoring=True)  # the old behaviour: a slow average clamped to 1 s
    legacy._last_wall = time.monotonic() - 3.0
    assert legacy._tick_dt() < 0.5
