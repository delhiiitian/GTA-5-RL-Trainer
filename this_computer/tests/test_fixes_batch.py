"""Regression tests for the diagnosis batch: demo duplicates, replay cleaning, aux masking, routing, braking, coach self-check, lane_align gate."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
