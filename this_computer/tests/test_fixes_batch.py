"""Regression tests for the diagnosis batch: demo duplicates, replay cleaning, aux masking, routing, braking, coach self-check, lane_align gate."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium import spaces

from compute_brain.mmap_buffer import MmapDictReplayBuffer

ROOT = Path(__file__).resolve().parents[2]


def _space():
    return spaces.Dict({"image": spaces.Box(0, 255, (2, 8, 8), np.uint8), "vec": spaces.Box(-2, 2, (4,), np.float32),
                        "tele": spaces.Box(-30, 30, (6,), np.float32), "rwd": spaces.Box(-1, 1, (3,), np.float32)})


def _fill(buf: MmapDictReplayBuffer, zero_every: int, n: int = 40) -> None:
    for i in range(n):
        z = (i % zero_every == 0)
        obs = {"image": np.full((1, 2, 8, 8), i, np.uint8), "vec": np.full((1, 4), i, np.float32),
               "tele": np.zeros((1, 6), np.float32) if z else np.ones((1, 6), np.float32),
               "rwd": np.zeros((1, 3), np.float32) if z else np.ones((1, 3), np.float32)}
        buf.add(obs, obs, np.zeros((1, 2), np.float32), np.array([float(i)], np.float32), np.array([False]), [{}])
    buf.flush()


def test_clean_replay_removes_only_the_copies_and_keeps_the_order(tmp_path: Path) -> None:
    from compute_brain.clean_replay import clean

    run = tmp_path
    box = spaces.Box(-1, 1, (2,), np.float32)
    buf = MmapDictReplayBuffer(64, _space(), box, device="cpu", mmap_dir=str(run / "replay_driving"))
    _fill(buf, zero_every=2)  # every second step is a copy without critic data
    buf.observations.clear(); buf.next_observations.clear()
    del buf
    import gc
    gc.collect()
    clean(run, "driving")
    assert (run / "replay_driving.before_clean").exists()
    nb = MmapDictReplayBuffer(64, _space(), box, device="cpu", mmap_dir=str(run / "replay_driving"))
    assert nb.resumed and nb.pos == 20
    vec = np.asarray(nb.observations["vec"][:20, 0, 0])
    assert list(vec) == [float(i) for i in range(40) if i % 2 == 1]  # the real steps, in their original order
    assert float(np.abs(nb.observations["tele"][:20]).sum(axis=-1).min()) > 0
    assert list(nb.rewards[:20, 0]) == [float(i) for i in range(40) if i % 2 == 1]
    nb.observations.clear(); nb.next_observations.clear()


def test_load_demos_does_not_copy_demos_into_a_resumed_buffer(tmp_path: Path) -> None:
    from compute_brain.multi_policy import ModeAgent

    stub = SimpleNamespace(replay_buffer=SimpleNamespace(resumed=True, size=lambda: 10, pos=10), num_timesteps=0, set_logger=lambda *_: None,
                           observation_space=_space())
    agent = ModeAgent.__new__(ModeAgent)
    agent.mode, agent.model, agent.human_pos = "driving", stub, set()
    agent._open_demos = lambda d: SimpleNamespace(count=7, chunks=lambda n: (_ for _ in ()).throw(AssertionError("demos were copied again")))
    assert agent.load_demos(tmp_path) == 7  # opens the demos (for imitation) but adds nothing to the buffer


def test_foot_skills_hand_vehicle_steps_to_the_driving_agent() -> None:
    from compute_brain.multi_policy import pick_agent

    act = SimpleNamespace(agent="shoot")
    env = SimpleNamespace(registry=SimpleNamespace(get=lambda i: act), _activity_id=3)
    assert pick_agent(env, {"in_vehicle": True}) == "driving"
    assert pick_agent(env, {"in_vehicle": False}) == "shoot"


def test_braking_works_while_rolling_and_turns_into_coasting_when_stopped() -> None:
    sys.path.insert(0, str(ROOT / "game_computer"))
    from game_connector.rl_server import RLBridgeServer

    def pkt(speed, fwd):
        raw = {"veh_fwd_speed": fwd}
        return SimpleNamespace(in_vehicle=True, speed=speed, on_road=True, stars_flashing=False, to_raw=lambda: raw)

    srv = SimpleNamespace(allow_reverse=False, _veh_slow_since=None, _reverse_until=0.0)
    assert RLBridgeServer._gate_reverse(srv, -0.7, pkt(12.0, 12.0), update=False) == -0.7  # brake for traffic
    assert RLBridgeServer._gate_reverse(srv, -0.7, pkt(0.2, 0.2), update=False) == 0.0     # standing: S does not start a reverse by itself


def test_coach_self_check_survives_block_ends() -> None:
    from compute_brain.coach import DrivingCoach, SELF_CHECK_WINDOW

    t = [0.0]
    coach = DrivingCoach(share=1.0, seed=1, clock=lambda: t[0])
    raw = {"in_vehicle": True, "on_road": False, "speed": 6.0, "veh_fwd_speed": 6.0, "heading_diff": 0.0}
    for i in range(SELF_CHECK_WINDOW + 5):
        t[0] += 0.5
        coach.act(raw, "drive calm")
        if coach.switched_off:
            break
    assert coach.switched_off == 1  # it drove off the road the whole time: it must switch itself off


def test_coach_steers_back_to_the_road_when_the_road_angle_is_known() -> None:
    from compute_brain.coach import DrivingCoach

    c = DrivingCoach(share=1.0, seed=1, clock=lambda: 0.0)
    raw = {"in_vehicle": True, "on_road": False, "speed": 6.0, "veh_fwd_speed": 6.0, "heading_diff": 0.0,
           "nearest_road_dist": 12.0, "nearest_road_angle": 60.0}
    assert c._control(raw)[0] > 0.5  # the road is to the right: steer right


def test_lane_align_pays_nothing_for_a_parked_or_off_road_car() -> None:
    from compute_brain.reward_matrix import RewardMatrix

    m = RewardMatrix.__new__(RewardMatrix)
    m.__init__("drive_calm") if "profile" in RewardMatrix.__init__.__code__.co_varnames else m.__init__()
    raw = {"in_vehicle": True, "speed": 0.5, "on_road": True, "heading_diff": 3.0, "pos_x": 0.0, "pos_y": 0.0}
    cur = {k: float(v) for k, v in raw.items()}
    m._derive(cur, raw, 0.5)
    assert cur.get("heading_diff") is None  # standing: no lane alignment reward
    raw2 = dict(raw, speed=12.0, on_road=False)
    cur2 = {k: float(v) for k, v in raw2.items()}
    m._derive(cur2, raw2, 0.5)
    assert cur2.get("heading_diff") is None  # off the road: none either
    raw3 = dict(raw, speed=12.0, on_road=True)
    cur3 = {k: float(v) for k, v in raw3.items()}
    m._derive(cur3, raw3, 0.5)
    assert cur3.get("heading_diff") == 3.0  # driving along a road: it counts


def test_recovery_uses_the_trainers_activity_not_the_game_pc_menu_name() -> None:
    from compute_brain.multi_policy import _recovering

    regs = {5: SimpleNamespace(name="find a vehicle"), 1: SimpleNamespace(name="drive calm")}
    env = SimpleNamespace(registry=SimpleNamespace(get=lambda i: regs.get(i)), _activity_id=5)
    assert _recovering(env)  # the trainer is in the recovery activity although the Game PC menu still says "drive calm"
    env._activity_id = 1
    assert not _recovering(env)


def test_auto_unstick_reverse_runs_its_full_time_and_zero_fwd_speed_is_real() -> None:
    import time

    sys.path.insert(0, str(ROOT / "game_computer"))
    from game_connector.rl_server import RLBridgeServer

    srv = SimpleNamespace(allow_reverse=False, _veh_slow_since=None, _reverse_until=0.0, _auto_reverse_until=time.monotonic() + 2.0)
    pk = SimpleNamespace(in_vehicle=True, speed=3.0, on_road=True, stars_flashing=False, to_raw=lambda: {"veh_fwd_speed": -3.0})
    assert RLBridgeServer._gate_reverse(srv, 0.9, pk, update=False) == -0.8  # the agent holds W, the unstick reverse still finishes
    srv._auto_reverse_until = 0.0
    pk2 = SimpleNamespace(in_vehicle=True, speed=5.0, on_road=True, stars_flashing=False, to_raw=lambda: {"veh_fwd_speed": 0.0})
    assert RLBridgeServer._gate_reverse(srv, -0.7, pk2, update=False) == 0.0  # sliding sideways (fwd = 0.0 exactly): not "rolling forward"


def test_gate_reverse_requires_genuine_stuck_and_reversing_earns_no_lane_or_road_points() -> None:
    import time
    from compute_brain.reward_matrix import RewardMatrix

    sys.path.insert(0, str(ROOT / "game_computer"))
    from game_connector.rl_server import RLBridgeServer

    srv = SimpleNamespace(allow_reverse=False, _veh_slow_since=None, _reverse_until=0.0, _auto_reverse_until=0.0)
    off_slow = SimpleNamespace(in_vehicle=True, speed=0.5, on_road=False, stars_flashing=False, to_raw=lambda: {"veh_fwd_speed": 0.4})
    # First brief slow off-road dip (< 1.0s) must coast (0.0), not immediately unlock 3s of reversing
    assert RLBridgeServer._gate_reverse(srv, -0.6, off_slow, update=True) == 0.0
    assert srv._reverse_until == 0.0

    # Once genuinely slow for >= 1.0s, reversing unlocks; pressing W or rolling forward cancels it at once
    srv._veh_slow_since = time.monotonic() - 1.2
    assert RLBridgeServer._gate_reverse(srv, -0.6, off_slow, update=True) == -0.6
    assert srv._reverse_until > 0.0
    assert RLBridgeServer._gate_reverse(srv, 0.5, off_slow, update=True) == 0.5
    assert srv._reverse_until == 0.0

    # Reversing down a road must NOT earn lane_align or road_centre, and mix must penalise reversing
    m = RewardMatrix(None)
    fwd = {"in_vehicle": True, "speed": 9.0, "veh_fwd_speed": 9.0, "on_road": True, "road_dist": 0.5, "heading_diff": 2.0, "pos_x": 0.0, "pos_y": 0.0}
    m.evaluate(fwd, "mix", 1.0)
    _, parts_fwd = m.evaluate(fwd, "mix", 1.0)
    assert parts_fwd["lane_align"] > 0.0 and parts_fwd["road_centre"] > 0.0
    for _ in range(7):  # >6s after any stuck state -> unprovoked reversing
        rev = {**fwd, "veh_fwd_speed": -4.0}
        r_rev, parts_rev = m.evaluate(rev, "mix", 1.0)
    assert "lane_align" not in parts_rev and "road_centre" not in parts_rev and parts_rev["reversing"] < 0.0 and r_rev < 0.0


def test_clean_demos_drops_vehicle_steps(tmp_path: Path) -> None:
    from compute_brain.clean_demos import clean

    d = tmp_path / "demos_shoot"
    d.mkdir()
    n = 10
    vec = np.zeros((n, 6), np.float32)
    vec[:4, 4] = 1.0  # four steps recorded in a vehicle
    for key, arr in {"img": np.zeros((n, 1, 4, 4), np.uint8), "vec": vec, "nimg": np.zeros((n, 1, 4, 4), np.uint8), "nvec": vec.copy(),
                     "act": np.zeros((n, 6), np.float32), "rew": np.arange(n, dtype=np.float32), "done": np.zeros(n, bool),
                     "hist": np.zeros((n, 2, 2), np.float32), "nhist": np.zeros((n, 2, 2), np.float32)}.items():
        np.save(d / f"{key}.npy", arr)
    clean(tmp_path, "shoot")
    assert list(np.load(d / "rew.npy")) == [float(i) for i in range(4, 10)]
    assert len(np.load(d / "vec.npy")) == 6 and (tmp_path / "demos_shoot.before_clean").exists()


def test_train_on_demos_source_filters_by_vehicle_and_splits_validation_by_blocks(tmp_path: Path) -> None:
    from compute_brain.train_on_demos import BLOCK, Source

    d = tmp_path / "demos_driving"
    d.mkdir()
    n = 700
    vec = np.zeros((n, 67), np.float32)
    vec[:200, 4] = 0.0   # on foot
    vec[200:, 4] = 1.0   # in a vehicle
    np.save(d / "vec.npy", vec)
    np.save(d / "act.npy", np.zeros((n, 6), np.float32))
    np.save(d / "img.npy", np.zeros((n, 1, 2, 2), np.uint8))
    s = Source(d, "driving")
    assert s.n_used == 500 and s.rows.min() == 200            # driving learns only from the vehicle steps
    assert s.is_val.any() and not s.is_val.all()
    # whole blocks of neighbouring steps are validation, never single steps scattered between training steps
    for b in np.unique(s.rows // BLOCK):
        flags = s.is_val[(s.rows // BLOCK) == b]
        assert flags.all() or not flags.any()
    assert Source(d, "shoot").n_used == 200                  # a foot skill learns only from the foot steps


def test_actor_shortcut_dropout_and_critic_tele_dropout() -> None:
    import torch
    from gymnasium import spaces
    from compute_brain.rl_features import GTAFeaturesExtractor
    from compute_brain.remote_gtav_env import VEC_OBS_DIM

    space = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "hist": spaces.Box(-2, 2, (8, 16), np.float32),
        "rwd": spaces.Box(-5, 5, (22,), np.float32),
        "tele": spaces.Box(-5, 5, (160,), np.float32),
    })
    obs = {
        "image": torch.zeros(4, 4, 84, 160),
        "vec": torch.zeros(4, VEC_OBS_DIM),
        "hist": torch.ones(4, 8, 16),
        "rwd": torch.ones(4, 22),
        "tele": torch.ones(4, 160),
    }
    obs["vec"][:, -6:] = 1.0  # last_action slots

    actor_fe = GTAFeaturesExtractor(space, shift_pad=0, role="actor", vec_dropout=0.0, shortcut_dropout=1.0)
    actor_fe.train()
    f_drop = actor_fe(obs)
    # With shortcut_dropout=1.0 during training, hist/rwd/last_action are all masked out -> changing them has zero effect
    obs_alt = {k: v.clone() for k, v in obs.items()}
    obs_alt["hist"].zero_()
    obs_alt["rwd"].zero_()
    obs_alt["vec"][:, -6:].zero_()
    assert torch.allclose(f_drop, actor_fe(obs_alt))

    actor_fe.eval()
    assert not torch.allclose(actor_fe(obs), actor_fe(obs_alt))  # at play/eval time, memory is active

    critic_fe = GTAFeaturesExtractor(space, shift_pad=0, role="critic", tele_dropout=1.0)
    critic_fe.train()
    obs_tele = {k: (torch.zeros_like(v) if k == "rwd" else v) for k, v in obs.items()}
    obs_no_tele = {k: (torch.zeros_like(v) if k == "tele" else v) for k, v in obs_tele.items()}
    assert torch.allclose(critic_fe(obs_tele), critic_fe(obs_no_tele))


def test_async_train_round_runs_aux_even_when_steps_skewed(tmp_path: Path) -> None:
    import pytest
    from gymnasium import spaces
    from compute_brain.multi_policy import ModeAgent, _SpaceStubEnv, _new_sac
    from compute_brain.remote_gtav_env import VEC_OBS_DIM

    sp = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "hist": spaces.Box(-2, 2, (8, 16), np.float32),
        "rwd": spaces.Box(-5, 5, (22,), np.float32),
        "tele": spaces.Box(-5, 5, (160,), np.float32),
    })
    act = spaces.Box(-1, 1, (6,), np.float32)
    model = _new_sac(_SpaceStubEnv(sp, act), "cpu", 100, 16, 2, 10)
    assert model.gamma == pytest.approx(0.98)
    assert model.target_entropy == pytest.approx(-3.0)

    ag = ModeAgent("driving", model, learning_starts=10, train_freq=4, gradient_steps=1, batch_size=16)
    ag.setup_aux(0.1, tmp_path)
    for i in range(24):
        obs = {
            "image": np.full((4, 84, 160), (i * 17) % 255, np.uint8),
            "vec": np.ones((VEC_OBS_DIM,), np.float32) * 0.1,
            "hist": np.zeros((8, 16), np.float32),
            "rwd": np.zeros((22,), np.float32),
            "tele": np.ones((160,), np.float32) * 0.5,
        }
        ag.store(obs, obs, np.zeros(6, np.float32), 0.1, False, False)
    ag.steps = 25  # odd step (mod 8 != 0), simulating main-thread advancement under ASYNC=True
    assert not np.isfinite(ag.aux_loss)
    ag._train_round()  # round 1
    ag._train_round()  # round 2 -> forces aux_step regardless of step parity
    assert np.isfinite(ag.aux_loss)


def test_vehicle_camera_yaw_centers_sideways_view() -> None:
    sys.path.insert(0, str(ROOT / "game_computer"))
    import game_connector.rl_server as rs
    from shared.rl_protocol import RLAction, pack_action

    moves = []
    orig_send = rs._send_relative_mouse
    rs._send_relative_mouse = lambda dx, dy: moves.append((dx, dy))
    try:
        pkt = SimpleNamespace(
            in_vehicle=True, entering_vehicle=False, is_dead=False, speed=5.0,
            on_road=True, wanted_level=0, stars_flashing=False, cam_player_angle=65.0,
            cam_pitch=-8.0, player_health=200.0, body_health=1000.0, nearest_ped_dist=-1.0,
            nearest_veh_dist=-1.0, nearest_cop_dist=-1.0, in_water=False,
            to_raw=lambda: {"veh_fwd_speed": 5.0, "in_vehicle": True},
        )
        srv = rs.RLBridgeServer.__new__(rs.RLBridgeServer)
        srv.telemetry = SimpleNamespace(get_latest=lambda: pkt, bound_port=5555)
        srv.grabber = SimpleNamespace(grab_gray=lambda: np.zeros((84, 160), np.uint8), frame_shape=(84, 160))
        srv.tracker = SimpleNamespace(evaluate=lambda *a, **k: (0.0, False, False, {}), episode_steps=1)
        srv.actuator = SimpleNamespace(
            camera_sensitivity=3.5, apply_step=lambda *a, **k: None, release_all=lambda: None,
            _gamepad=None,
        )
        srv.human = SimpleNamespace(active=False)
        srv.commands = SimpleNamespace(send=lambda **k: None)
        srv.menu = None
        srv.step_tick_sec = 0.035
        srv.allow_reverse = True
        srv._recent_step_times = []
        srv._missing_telem_steps = 0
        srv._foot_hist = []
        srv._last_veh_cam_at = 0.0
        srv._pack = lambda *a, **k: b"ok"
        req = pack_action(RLAction(steering=0.0, throttle_brake=0.8, handbrake=0.0, hold_sec=0.0))
        srv._process_request(req)
        assert any(dx > 0 and dy == 0 for dx, dy in moves)
    finally:
        rs._send_relative_mouse = orig_send


def test_load_sac_with_upgrade_migrates_old_state_dict_for_bc_and_reset(tmp_path: Path) -> None:
    import zipfile
    from gymnasium import spaces
    from compute_brain.multi_policy import _SpaceStubEnv, _new_sac, load_sac_with_upgrade
    from compute_brain.remote_gtav_env import VEC_OBS_DIM
    from compute_brain.train_on_demos import run as run_bc

    sp = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "hist": spaces.Box(-2, 2, (8, 16), np.float32),
        "rwd": spaces.Box(-5, 5, (22,), np.float32),
        "tele": spaces.Box(-5, 5, (160,), np.float32),
    })
    act = spaces.Box(-1, 1, (6,), np.float32)
    model = _new_sac(_SpaceStubEnv(sp, act), "cpu", 64, 16, 2, 10)
    zp = tmp_path / "gtav_sac_driving_latest.zip"
    model.save(str(zp))

    # Simulate an older checkpoint whose features_extractor lacks img_norm (causes state_dict mismatch on SAC.load)
    import io, torch
    old_zp = tmp_path / "old_tmp.zip"
    with zipfile.ZipFile(zp, "r") as zin, zipfile.ZipFile(old_zp, "w") as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "policy.pth":
                sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                sd = {k: v for k, v in sd.items() if "img_norm" not in k}
                buf = io.BytesIO()
                torch.save(sd, buf)
                raw = buf.getvalue()
            zout.writestr(item, raw)
    shutil.move(str(old_zp), str(zp))

    upgraded_m, did_upgrade = load_sac_with_upgrade(zp, device="cpu", buffer_size=64)
    assert did_upgrade and upgraded_m.gamma == pytest.approx(0.98)
    assert list(tmp_path.glob("gtav_sac_driving_latest.old_*.zip"))

    # Save the upgraded layout, then verify train_on_demos also upgrades a fresh copy end-to-end
    ddir = tmp_path / "demos_driving"
    ddir.mkdir()
    n = 200  # >= 4 blocks of 40 so validation block (block % 7 == 3) is non-empty
    vec = np.zeros((n, VEC_OBS_DIM), np.float32)
    vec[:, 4] = 1.0
    np.save(ddir / "img.npy", np.zeros((n, 4, 84, 160), np.uint8))
    np.save(ddir / "vec.npy", vec)
    np.save(ddir / "act.npy", np.full((n, 6), 0.25, np.float32))
    np.save(ddir / "hist.npy", np.zeros((n, 8, 16), np.float32))
    # Put old layout back at zp and run train_on_demos.run (ignore any unrelated background trainer in tests)
    import compute_brain.train_on_demos as td
    orig_running = td._running_trainer
    td._running_trainer = lambda: False
    try:
        shutil.copy2(next(tmp_path.glob("gtav_sac_driving_latest.old_*.zip")), zp)
        ns = SimpleNamespace(run=str(tmp_path), mode="driving", extra=[], epochs=1, batch=16, lr=1e-5, patience=3,
                             reset_head=False, ent_coef=0.3, keep_wall_slots=False)
        run_bc(ns)
    finally:
        td._running_trainer = orig_running
    assert zp.exists()
    upgraded_after, did_again = load_sac_with_upgrade(zp, device="cpu", buffer_size=64)
    assert not did_again and upgraded_after is not None
    # BC also tightens log_std so rollouts do not drown in ~0.9 Gaussian noise
    assert float(upgraded_after.actor.log_std.bias.mean()) == pytest.approx(-1.2, abs=1e-4)


def test_critic_warmup_freezes_actor_until_800_updates() -> None:
    import torch
    from gymnasium import spaces
    from compute_brain.multi_policy import ModeAgent, _SpaceStubEnv, _new_sac
    from compute_brain.remote_gtav_env import VEC_OBS_DIM

    sp = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "hist": spaces.Box(-2, 2, (8, 16), np.float32),
        "rwd": spaces.Box(-5, 5, (22,), np.float32),
        "tele": spaces.Box(-5, 5, (160,), np.float32),
    })
    act = spaces.Box(-1, 1, (6,), np.float32)
    model = _new_sac(_SpaceStubEnv(sp, act), "cpu", 1000, 16, 2, 10)
    ag = ModeAgent("driving", model, learning_starts=10, train_freq=4, gradient_steps=1, batch_size=16)
    obs = {
        "image": np.zeros((4, 84, 160), np.uint8),
        "vec": np.zeros((VEC_OBS_DIM,), np.float32),
        "hist": np.zeros((8, 16), np.float32),
        "rwd": np.zeros((22,), np.float32),
        "tele": np.ones((160,), np.float32),
    }
    for _ in range(20):
        ag.store(obs, obs, np.zeros(6, np.float32), 0.1, False, False)

    mu_before = model.actor.mu.weight.detach().clone()
    q_before = model.critic.qf0[0].weight.detach().clone()
    ag._train_sac_step()  # _n_updates == 0 < 800 -> critic updates, actor stays untouched
    assert torch.allclose(model.actor.mu.weight, mu_before)
    assert not torch.allclose(model.critic.qf0[0].weight, q_before)

    model._n_updates = 800
    ag._train_sac_step()  # _n_updates >= 800 -> actor now updates too
    assert not torch.allclose(model.actor.mu.weight, mu_before)


def test_train_on_demos_all_modes_trains_each_agent_and_skips_insufficient(tmp_path: Path) -> None:
    from gymnasium import spaces
    from compute_brain.multi_policy import _SpaceStubEnv, _new_sac
    from compute_brain.remote_gtav_env import VEC_OBS_DIM
    import compute_brain.train_on_demos as td

    sp = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "hist": spaces.Box(-2, 2, (8, 16), np.float32),
        "rwd": spaces.Box(-5, 5, (22,), np.float32),
        "tele": spaces.Box(-5, 5, (160,), np.float32),
    })
    act = spaces.Box(-1, 1, (6,), np.float32)
    base = _new_sac(_SpaceStubEnv(sp, act), "cpu", 64, 16, 2, 10)
    for m in ("driving", "shoot", "fight"):
        base.save(str(tmp_path / f"gtav_sac_{m}_latest.zip"))
    base.save(str(tmp_path / "gtav_sac_unified_latest.zip"))
    base.save(str(tmp_path / "gtav_sac_shoot_latest.old_123.zip"))

    assert td._discover_modes(tmp_path) == ["driving", "shoot", "fight"]
    assert list(td._dim_weights("shoot")) == [1.0, 1.0, 1.0, 1.0, 0.3, 0.3]

    def write_demos(mode: str, n: int, in_veh: float) -> None:
        dd = tmp_path / f"demos_{mode}"
        dd.mkdir()
        vec = np.zeros((n, VEC_OBS_DIM), np.float32)
        vec[:, 4] = in_veh
        np.save(dd / "img.npy", np.zeros((n, 4, 84, 160), np.uint8))
        np.save(dd / "vec.npy", vec)
        np.save(dd / "act.npy", np.full((n, 6), 0.6, np.float32))
        np.save(dd / "hist.npy", np.zeros((n, 8, 16), np.float32))

    write_demos("driving", 180, 1.0)
    write_demos("shoot", 180, 0.0)
    write_demos("fight", 10, 0.0)  # too small -> skipped cleanly when mode="all"

    orig_running = td._running_trainer
    td._running_trainer = lambda: False
    try:
        ns = SimpleNamespace(run=str(tmp_path), mode="all", extra=[], epochs=2, batch=16, lr=5e-4, patience=3,
                             reset_head=False, ent_coef=0.3, keep_wall_slots=False)
        td.run(ns)
    finally:
        td._running_trainer = orig_running

    assert list(tmp_path.glob("gtav_sac_driving_latest.before_bc_*.zip"))
    assert list(tmp_path.glob("gtav_sac_shoot_latest.before_bc_*.zip"))
    assert not list(tmp_path.glob("gtav_sac_fight_latest.before_bc_*.zip"))


def test_long_training_default_timesteps_is_million() -> None:
    import inspect
    import compute_brain.train_rl as tr
    import compute_brain.multi_policy as mp

    assert "1_000_000" in inspect.getsource(tr.main)
    assert "total_timesteps <= 0" in inspect.getsource(mp.train_multi)


def test_stuck_from_back_goes_forward_with_steer_and_above_6kmh_plays_forward() -> None:
    import time
    from compute_brain.coach import DrivingCoach

    sys.path.insert(0, str(ROOT / "game_computer"))
    from game_connector.rl_server import RLBridgeServer

    srv = SimpleNamespace(allow_reverse=False, _veh_slow_since=None, _reverse_until=0.0, _auto_reverse_until=0.0, _unstick_cycle=0, _auto_unstick_steer=None)

    # Above ~5.4 km/h (>1.5 m/s) on an open road: negative throttle plays forward instead of braking/reversing
    open_fast = SimpleNamespace(in_vehicle=True, speed=3.0, on_road=True, stars_flashing=False,
                                to_raw=lambda: {"veh_fwd_speed": 3.0, "clear_front": 25.0, "traffic_ahead_dist": -1.0})
    assert RLBridgeServer._gate_reverse(srv, -0.7, open_fast, update=True) > 0.0

    # Stuck from the back (open front >= 6 m, clear_right > clear_left): auto-unstick moves FORWARD + steers right
    srv._veh_slow_since = time.monotonic() - 2.5
    back_stuck = SimpleNamespace(in_vehicle=True, speed=0.2, on_road=True, stars_flashing=False,
                                 to_raw=lambda: {"veh_fwd_speed": 0.1, "clear_front": 20.0, "clear_left": 2.0, "clear_right": 15.0, "traffic_ahead_dist": -1.0})
    assert RLBridgeServer._gate_reverse(srv, 0.0, back_stuck, update=True) > 0.5
    assert srv._auto_unstick_steer > 0.5

    # Blocked in front (< 6 m): first unstick backs out briefly with wheel cut, second alternates forward
    srv2 = SimpleNamespace(allow_reverse=False, _veh_slow_since=time.monotonic() - 2.5, _reverse_until=0.0, _auto_reverse_until=0.0, _unstick_cycle=0, _auto_unstick_steer=None)
    front_stuck = SimpleNamespace(in_vehicle=True, speed=0.2, on_road=True, stars_flashing=False,
                                  to_raw=lambda: {"veh_fwd_speed": 0.1, "clear_front": 2.0, "clear_left": 18.0, "clear_right": 3.0, "traffic_ahead_dist": -1.0})
    assert RLBridgeServer._gate_reverse(srv2, 0.0, front_stuck, update=True) < -0.5
    assert srv2._auto_unstick_steer < -0.5

    # DrivingCoach: stuck with open front moves forward + turns toward roomier side (never backs into rear wall)
    coach = DrivingCoach(share=1.0, seed=1, clock=lambda: 0.0)
    raw = {"in_vehicle": True, "speed": 0.1, "veh_fwd_speed": 0.1, "on_road": True, "heading_diff": 0.0,
           "clear_front": 22.0, "clear_left": 2.0, "clear_right": 16.0}
    for _ in range(4):
        act = coach._control(raw)
    assert act[1] > 0.5 and act[0] > 0.5



