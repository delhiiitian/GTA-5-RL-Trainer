import numpy as np

from compute_brain.coach import DrivingCoach
from compute_brain.remote_gtav_env import RemoteGTAVEnv

CAR = {"in_vehicle": True, "on_road": True, "speed": 10.0, "veh_fwd_speed": 10.0, "heading_diff": 0.0, "traffic_ahead_dist": -1.0}


class Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


def always_on(clock=None) -> DrivingCoach:
    c = DrivingCoach(1.0 if False else 0.9, seed=1, clock=clock or Clock())
    c._on, c._until = True, 1e9
    return c


def test_coach_drives_forward_steers_with_the_road_and_brakes_for_traffic() -> None:
    c = always_on()
    a = c.act(dict(CAR, heading_diff=30.0), "drive calm")
    assert a is not None and a[0] > 0.5 and a[1] > 0.3          # road bends to the right of the car: steer right, keep going
    assert c.act(dict(CAR, heading_diff=-30.0), "drive calm")[0] < -0.5
    assert abs(c.act(dict(CAR, heading_diff=170.0), "drive calm")[0]) < 0.4   # the other lane direction counts as aligned
    assert c.act(dict(CAR, traffic_ahead_dist=4.0), "drive calm")[1] < 0       # brake for the car in front
    assert always_on().act(dict(CAR, speed=2.0, veh_fwd_speed=2.0), "drive calm")[1] > 0.8   # slow: full throttle


def test_coach_stays_out_of_the_way_on_foot_dead_or_in_other_activities() -> None:
    c = always_on()
    assert c.act(dict(CAR, in_vehicle=False), "drive calm") is None
    assert c.act(dict(CAR, is_dead=True), "drive calm") is None
    assert c.act(CAR, "shoot practice") is None
    assert DrivingCoach(0.0).act(CAR, "drive calm") is None


def test_coach_reverses_when_stuck_and_switches_itself_off_when_it_drives_badly() -> None:
    c = always_on()
    still = dict(CAR, speed=0.0, veh_fwd_speed=0.0)
    out = [c.act(still, "drive calm") for _ in range(8)]
    assert any(a[1] < -0.5 for a in out)
    clock = Clock()
    bad = always_on(clock)
    for _ in range(70):
        bad.act(dict(CAR, on_road=False, speed=1.0, veh_fwd_speed=1.0), "drive calm")
    assert bad.switched_off == 1 and bad.act(CAR, "drive calm") is None
    clock.t = 700.0
    bad._until, bad._on = 1e9, True
    assert bad.act(CAR, "drive calm") is not None


def test_a_coached_step_is_marked_as_a_demonstration_not_as_the_agent() -> None:
    env = RemoteGTAVEnv.__new__(RemoteGTAVEnv)
    env.coach = always_on()
    env._last_raw = dict(CAR)
    env._activity_id = 0

    class Reg:
        def get(self, _i):
            return type("A", (), {"name": "drive calm"})()

    env.registry = Reg()
    seen = {}

    def inner(action):
        seen["a"] = np.asarray(action)
        return "obs", 0.1, False, False, {"raw": CAR}

    env._step_agent = inner
    obs, r, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
    assert info["human"] and info["coach"] and info["human_valid"] and env._coach_now
    assert np.allclose(info["executed_action"], seen["a"]) and seen["a"][1] > 0.3   # the coach's keys were sent, not the agent's zeros


def test_coach_backs_out_with_the_wheel_turned_after_hitting_something() -> None:
    c = always_on()
    c.act(dict(CAR, speed=14.0, veh_fwd_speed=14.0), "drive calm")
    hit = c.act(dict(CAR, speed=1.0, veh_fwd_speed=1.0), "drive calm")   # was rolling at 14 m/s, now 1: it hit something
    assert hit[1] < -0.5 and abs(hit[0]) > 0.5
    for _ in range(5):
        c.act(dict(CAR, speed=-2.0, veh_fwd_speed=-2.0), "drive calm")
    assert c.act(dict(CAR, speed=3.0, veh_fwd_speed=3.0), "drive calm")[1] > 0   # then it drives on


def test_focus_locks_the_activity_and_names_the_agents_that_learn() -> None:
    from shared.focus import resolve

    assert resolve("calm") == ("drive calm", ("driving",)) and resolve("shoot")[1] == ("shoot",) and resolve("my activity") == ("my activity", ())
    env = RemoteGTAVEnv.__new__(RemoteGTAVEnv)
    env.focus_activity, env.focus_modes, env._chosen_activity_id, env._server_activity_id = "", (), 0, 0
    applied = []
    env._apply_activity = applied.append  # type: ignore[method-assign]
    env.registry = type("R", (), {"by_name": lambda self, n: type("A", (), {"id": 7})(), "update_from_payload": lambda self, p: False})()
    env.constraints = type("C", (), {"adopt": lambda self, c: None})()
    env._sync_activity({"activity_id": 3, "focus": "calm"})   # F10 on the Game PC chose calm driving: the activity 3 it also reports is ignored
    assert applied == [7] and env.focus_modes == ("driving",)
    env._chosen_activity_id = 7
    env._sync_activity({"activity_id": 5})
    assert applied == [7]                           # already locked: nothing changes

    env._sync_activity({"activity_id": 5, "focus": ""})        # F10 -> Num0: back to normal
    assert env.focus_activity == "" and env.focus_modes == ()


def test_the_agent_sees_where_the_nearest_vehicle_is_and_whether_it_moves() -> None:
    from compute_brain.remote_gtav_env import build_vec_obs

    v = build_vec_obs({"in_vehicle": False, "nearest_veh_dist": 12.0, "nearest_veh_angle": 90.0, "nearest_veh_speed": 7.5}, "balanced")
    assert v[19] == 0.5 and abs(v[20] - 0.5) < 1e-6          # to the right, half of 15 m/s
    none = build_vec_obs({"in_vehicle": False, "nearest_veh_dist": -1.0, "nearest_veh_angle": 90.0}, "balanced")
    assert none[19] == 0.0 and none[20] == 0.0               # no vehicle: nothing to point at


def test_cnn_transfer_copies_grey_edge_filters_into_a_colour_first_layer(tmp_path) -> None:
    import torch
    from gymnasium import spaces

    from compute_brain.multi_policy import _new_sac, _SpaceStubEnv
    from compute_brain.reward_matrix import REWARD_VEC_DIM
    from compute_brain.train_rl import transfer_cnn_weights
    from shared.telemetry_schema import TELE_DIM

    def space(c, h, w):
        return spaces.Dict({"image": spaces.Box(0, 255, (c, h, w), np.uint8), "vec": spaces.Box(-2, 2, (67,), np.float32),
                            "tele": spaces.Box(-30, 30, (TELE_DIM,), np.float32), "hist": spaces.Box(-5, 5, (8, 16), np.float32),
                            "rwd": spaces.Box(0, 1, (REWARD_VEC_DIM,), np.float32)})

    act = spaces.Box(-1, 1, (6,), np.float32)
    a = _new_sac(_SpaceStubEnv(space(4, 84, 160), act), "cpu", 256, 32, 4, 64, None, "cnn", 1)  # grey x4, small picture
    a.save(str(tmp_path / "src.zip"))
    b = _new_sac(_SpaceStubEnv(space(9, 128, 224), act), "cpu", 256, 32, 6, 64, None, "cnn", 3)  # colour x3, bigger picture
    assert transfer_cnn_weights(tmp_path / "src.zip", b) >= 1
    ca, cb = a.policy.actor.features_extractor.image_net.cnn, b.policy.actor.features_extractor.image_net.cnn
    assert torch.allclose(cb[0].weight[:, 0], ca[0].weight.mean(1) * (4 / 9), atol=1e-6)   # edge filters copied to every colour channel
    assert torch.equal(cb[2].weight, ca[2].weight)                                          # deeper layers copied as they are
