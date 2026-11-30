"""Task commands, police/combat rewards, v2 protocol and game-server command handling."""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_GAME_DIR = Path(__file__).resolve().parents[2] / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

from compute_brain.remote_gtav_env import VEC_OBS_DIM, build_vec_obs
from compute_brain.reward_engine import LocalRewardEngine
from compute_brain.tasks import TASKS, TaskManager
from shared.rl_protocol import RLAction, pack_action, unpack_action

CAR = {"in_vehicle": True, "veh_id": 1, "speed": 12.0, "on_road": True, "road_dist": 0.5, "heading_diff": 0.0,
       "engine_health": 1000.0, "body_health": 1000.0, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0}
FOOT = {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_veh_dist": 15.0}


def test_protocol_v2_roundtrip_and_legacy() -> None:
    a = unpack_action(pack_action(RLAction(steering=0.5, fire=1.0, set_wanted=3, task=2,
                                           exit_vehicle=True, no_auto_enter=True)))
    assert (a.fire, a.set_wanted, a.task, a.exit_vehicle, a.no_auto_enter) == (1.0, 3, 2, True, True)
    assert unpack_action(pack_action(RLAction())).set_wanted == -1
    legacy = unpack_action(struct.pack("!fffB", 0.1, 0.2, 0.3, 0))
    assert legacy.fire == -1.0 and legacy.task == 0


def test_task_manager_fixed_file_and_random(tmp_path: Path) -> None:
    assert TaskManager("drive").current == "drive"
    f = tmp_path / "task.json"
    f.write_text('{"task": "evade"}', encoding="utf-8")
    tm = TaskManager("file", task_file=f)
    assert tm.current == "evade"
    f.write_text('{"task": "foot"}', encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert tm.advance(0.1) is True and tm.current == "foot"
    rnd = TaskManager("random", switch_sec=1.0, seed=1)
    seen = {rnd.current}
    for _ in range(200):
        rnd.advance(1.0)
        seen.add(rnd.current)
    assert seen == set(TASKS) - {"foot"}  # the foot-only command is never rolled at random (it forces the player out of cars)
    with pytest.raises(ValueError):
        TaskManager("fly")


def test_vec_obs_has_task_and_police_fields() -> None:
    raw = {"in_vehicle": False, "wanted_level": 2, "stars_flashing": True, "nearest_cop_dist": 20.0,
           "cops_nearby": 3, "has_gun": True, "player_health": 100.0}
    v = build_vec_obs(raw, "balanced", "evade")
    assert v.shape == (VEC_OBS_DIM,)
    assert v[21] == 1.0 and v[22] == 0.0 and v[19] == 0.0  # no wall data: free ahead, no side preference
    assert v[11] == 1.0 and v[16] == 1.0
    assert abs(v[12] - 0.25) < 1e-6 and abs(v[15] - 0.5) < 1e-6


def _eng(task: str, **kw) -> LocalRewardEngine:
    e = LocalRewardEngine(grace_steps=0, step_dt=0.5, terminate_on_foot=False, **kw)
    e.set_task(task)
    return e


def test_drive_task_punishes_foot_and_pedestrian_hits() -> None:
    e_free, e_drive = _eng("free"), _eng("drive")
    for e in (e_free, e_drive):
        e.on_reset(FOOT)
    r_free, *_ = e_free.evaluate(FOOT)
    r_drive, *_ = e_drive.evaluate(FOOT)
    assert r_drive < r_free - 0.25
    e_drive.on_reset({**CAR, "peds_hit": 0, "kills": 0})
    hit = {**CAR, "peds_hit": 1, "kills": 1, "pos_x": 12.0}
    r_hit, *_ = e_drive.evaluate(hit)
    assert r_hit < -20.0


def test_foot_task_has_no_time_pressure_and_hates_cars() -> None:
    e = _eng("foot")
    e.on_reset(FOOT)
    for i in range(1500):  # 12.5 min on foot (walking): the free task would be heavily penalised by now
        r_foot, *_ = e.evaluate({**FOOT, "pos_x": 3.0 * (i + 1)})
    assert r_foot > -0.2
    r_car, *_ = e.evaluate({**CAR, "pos_x": 30.0})
    assert r_car < r_foot - 0.3


def test_cop_dilemma_shoot_vs_flee() -> None:
    wanted = {**FOOT, "wanted_level": 2, "cops_hit": 0, "cops_killed": 0, "nearest_cop_dist": 10.0}

    def run(task: str, obj: str, hit: bool) -> float:
        e = _eng(task, objective=obj)
        e.on_reset(wanted)
        step = {**wanted, "pos_x": 2.0, "cops_hit": 1 if hit else 0, "cops_killed": 1 if hit else 0}
        r, *_ = e.evaluate(step)
        return r

    assert run("free", "rogue", True) > run("free", "rogue", False) + 8.0  # shooting cops pays
    assert run("evade", "balanced", True) < run("evade", "balanced", False)  # but not when ditching them
    assert run("free", "calm", True) < run("free", "calm", False) - 8.0


def test_fleeing_and_health_loss_and_wasted_fire() -> None:
    near = {**FOOT, "wanted_level": 2, "nearest_cop_dist": 10.0, "stars_flashing": False}
    e = _eng("evade")
    e.on_reset(near)
    r_flee, *_ = e.evaluate({**near, "nearest_cop_dist": 12.0, "pos_x": 3.0})
    e2 = _eng("evade")
    e2.on_reset(near)
    r_close, *_ = e2.evaluate({**near, "nearest_cop_dist": 8.0, "pos_x": 3.0})
    assert r_flee > r_close

    e3 = _eng("free")
    e3.on_reset(FOOT)
    r_ok, *_ = e3.evaluate({**FOOT, "pos_x": 2.0})
    e4 = _eng("free")
    e4.on_reset(FOOT)
    r_hurt, *_ = e4.evaluate({**FOOT, "pos_x": 2.0, "player_health": 120.0})
    assert r_hurt < r_ok - 1.0
    e5 = _eng("free")
    e5.on_reset(FOOT)
    r_spam, *_ = e5.evaluate({**FOOT, "pos_x": 2.0, "fire_target_dist": -1.0}, fire=1.0)
    assert r_spam < r_ok


def test_hiding_on_foot_is_not_stalling() -> None:
    e = _eng("evade")
    hide = {**FOOT, "wanted_level": 2, "stars_flashing": True}
    e.on_reset(hide)
    for _ in range(25):
        r, _, _, info = e.evaluate(hide)
    assert info["stuck_steps"] == 0 and r > 0.0


def test_game_server_handles_fire_wanted_exit_and_no_auto_enter() -> None:
    from game_connector.rl_server import RLBridgeServer, TelemetryListener, TelemetryPacket

    sent: list[dict] = []

    class _Cmd:
        def send(self, **kv):
            sent.append(kv)

        def close(self):
            pass

    class _Grab:
        def grab_gray(self):
            return np.zeros((84, 160), np.uint8)

        def close(self):
            pass

    class _Act:
        def __init__(self):
            self.bailed = 0
            self.foot_kwargs = None

        def apply_step(self, *a, **k):
            pass

        def apply_on_foot_step(self, **k):
            self.foot_kwargs = k

        def bail_out_vehicle(self):
            self.bailed += 1

        def release_all(self):
            pass

        def close(self):
            pass

    tel = TelemetryListener(host="127.0.0.1", port=0)
    act = _Act()
    srv = RLBridgeServer(host="127.0.0.1", port=0, step_tick_sec=0.0, grabber=_Grab(), actuator=act,
                         telemetry=tel, commands=_Cmd())
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", tel.bound_port)

    def feed(d: dict) -> None:
        udp.sendto(json.dumps(d).encode(), addr)
        time.sleep(0.05)

    try:
        feed({"in_vehicle": True, "speed": 3.0, "engine_health": 1000.0, "body_health": 1000.0})
        srv._process_request(pack_action(RLAction(exit_vehicle=True, set_wanted=3, task=2)))
        assert act.bailed == 1 and {"wanted": 3} in sent
        feed({"in_vehicle": False, "nearest_veh_dist": 2.0, "cops_nearby": 1, "nearest_cop_dist": 55.0})  # beyond the 40 m no-shoot-police shield
        srv._process_request(pack_action(RLAction(throttle_brake=0.5, fire=1.0, no_auto_enter=True)))
        assert act.foot_kwargs["allow_board"] is False
        assert {"fire": 1} in sent
        srv._process_request(pack_action(RLAction(throttle_brake=0.1)))
        assert act.foot_kwargs["allow_board"] is True
        assert TelemetryPacket().cops_nearby == 0
    finally:
        udp.close()
        srv.stop()
        tel.close()


def test_env_sends_task_commands_exit_and_wanted_injection() -> None:
    from compute_brain.remote_gtav_env import RemoteGTAVEnv
    from shared.rl_protocol import RLObservation

    sent: list[RLAction] = []
    state = {"raw": {**CAR, "wanted_level": 0}}

    def fake_rpc(self, action):
        sent.append(action)
        return RLObservation(frame=np.zeros((84, 160), np.uint8), reward=0.0, terminated=False,
                             truncated=False, info={"raw": dict(state["raw"])})

    old = RemoteGTAVEnv._rpc
    RemoteGTAVEnv._rpc = fake_rpc
    try:
        # foot task while sitting in a car: ask the game to exit once, and disable auto-boarding
        env = RemoteGTAVEnv(task_manager=TaskManager("foot"))
        env.reset()
        env.step(np.array([0, 0.5, -1, -1], np.float32))
        env.step(np.array([0, 0.5, -1, 1.0], np.float32))
        steps = sent[1:]  # sent[0] is the reset RPC
        assert steps[0].exit_vehicle is True and steps[1].exit_vehicle is False
        assert all(a.no_auto_enter and a.task == 2 for a in steps)
        assert steps[1].fire == 1.0

        # evade task with no stars: inject wanted level once, again only after the cooldown
        sent.clear()
        env = RemoteGTAVEnv(task_manager=TaskManager("evade"), evade_reinject_sec=2.0,
                           reward_engine=LocalRewardEngine(step_dt=0.08))
        env.reset()
        env.step(np.zeros(4, np.float32))
        env.step(np.zeros(4, np.float32))
        assert 2 <= sent[1].set_wanted <= 3 and sent[2].set_wanted == -1
        state["raw"]["wanted_level"] = 0  # escaped; after evade_reinject_sec of game time it is re-injected
        for _ in range(40):
            env.step(np.zeros(4, np.float32))
        assert any(a.set_wanted >= 0 for a in sent[3:])
        assert all(a.task == 3 for a in sent[1:])
    finally:
        RemoteGTAVEnv._rpc = old


def test_wall_clearance_in_vec_obs_and_coach_turns_away() -> None:
    import numpy as np
    from compute_brain.coach import DrivingCoach

    raw = {"in_vehicle": True, "clear_front": 3.0, "clear_left": 2.0, "clear_right": 30.0}
    v = build_vec_obs(raw, "balanced", "free")
    assert abs(v[21] - 0.1) < 1e-6 and v[22] > 0.9  # wall 3 m ahead, room on the right
    c = DrivingCoach(share=1.0, seed=1, clock=lambda: 0.0)
    raw.update(speed=8.0, veh_fwd_speed=8.0, on_road=True, heading_diff=0.0, nearest_road_dist=0.0)
    act = c._control(raw)
    assert act[0] > 0.5 and act[1] <= 0.0  # steers to the free side and does not accelerate into the wall
