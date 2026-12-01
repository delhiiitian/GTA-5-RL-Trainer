"""Activities (registry, menu, trainer sync), constraints (shield / penalty / filter), holds and the privileged critic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_GAME_DIR = ROOT / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

from game_connector.activity_menu import NUMPAD, ActivityMenu  # noqa: E402
from game_connector.rl_server import TelemetryPacket  # noqa: E402
from shared.activities import ACTIVITY_SLOTS, ActivityRegistry, one_hot, step_fits  # noqa: E402
from shared.constraints import ConstraintSet  # noqa: E402
from shared.rl_protocol import (  # noqa: E402
    HOLD_MAX_SEC,
    RLAction,
    hold_from_output,
    output_from_hold,
    pack_action,
    unpack_action,
)
from shared.telemetry_schema import FIELDS, TELE_DIM, tele_array  # noqa: E402


# ---------------------------------------------------------------- activities
def test_registry_defaults_new_activity_takes_a_free_slot_and_syncs(tmp_path: Path) -> None:
    game = ActivityRegistry(tmp_path / "activities.json")
    assert game.get(0).name.startswith("mix") and game.get(1).requires == "vehicle"
    a = game.add("boat racing", requires="vehicle")
    assert a.id == 10 and a.imitation_only and game.version == 2
    assert game.add("boat racing").id == 10  # same name -> same slot, no duplicate
    # the trainer adopts the Game PC's list (and keeps its own cached copy)
    trainer = ActivityRegistry(tmp_path / "trainer" / "activities.json") if (tmp_path / "trainer").mkdir() is None else None
    assert trainer.update_from_payload(game.to_payload()) is True
    assert trainer.get(10).name == "boat racing"
    assert trainer.update_from_payload(game.to_payload()) is False  # nothing new
    assert ActivityRegistry(tmp_path / "trainer" / "activities.json").get(10).name == "boat racing"  # survives a restart
    assert len(one_hot(10)) == ACTIVITY_SLOTS and one_hot(10)[10] == 1.0


def test_off_activity_steps_are_detected() -> None:
    reg = ActivityRegistry()
    drive, foot = reg.get(1), reg.get(3)
    assert step_fits(drive, True) and not step_fits(drive, False)
    assert step_fits(foot, False) and not step_fits(foot, True)
    assert step_fits(reg.get(7), True) and step_fits(reg.get(7), False)  # evade: any


def test_menu_numpad_selection_and_new_activity(tmp_path: Path) -> None:
    reg = ActivityRegistry(tmp_path / "a.json")
    answers = iter(["parkour", "f", "r", "3, 7", "", "n"])  # name, foot/driving, playstyle, reward templates, start-from profile (Enter = mix), own agent?
    menu = ActivityMenu(reg, overlay=None, choose_window_sec=5.0, prompt_fn=lambda q: next(answers))
    menu.open()
    pressed: set[int] = set()
    menu.poll(lambda vk: vk in pressed)
    pressed.add(NUMPAD["num2"])  # entry 2 of the list
    menu.poll(lambda vk: vk in pressed)
    assert menu.current.name == "drive calm" and not menu.is_open
    # Num0 creates a new activity through the console prompt
    menu.open()
    pressed.clear()
    menu.poll(lambda vk: vk in pressed)
    pressed.add(NUMPAD["num0"])
    menu.poll(lambda vk: vk in pressed)
    for _ in range(100):
        if not menu._prompting:
            break
        import time

        time.sleep(0.02)
    assert reg.by_name("parkour") is not None and menu.current.name == "parkour"
    assert menu.current.objective == "rogue" and menu.current.requires == "foot"
    assert [r["field"] for r in menu.current.rewards] == ["headshot_hits", "shots_fired"] and not menu.current.imitation_only  # templates 3 + 7


# ---------------------------------------------------------------- constraints
def test_shield_blocks_shots_near_police_and_water_is_an_edge_penalty(tmp_path: Path) -> None:
    cs = ConstraintSet(tmp_path / "constraints.json")
    assert cs.blocks_fire({"nearest_cop_dist": 12.0}, "shoot practice")
    assert cs.blocks_fire({"nearest_cop_dist": 80.0}, "shoot practice") is None
    assert cs.blocks_fire({"nearest_cop_dist": -1.0}, "shoot practice") is None
    # water: -1 when a vehicle enters it, nothing while it is in there, +1 when it gets out
    seq = [{"in_water": False, "in_vehicle": True}, {"in_water": True, "in_vehicle": True},
           {"in_water": True, "in_vehicle": True}, {"in_water": False, "in_vehicle": True}]
    assert [cs.penalty(r)[0] for r in seq] == [0.0, -1.0, 0.0, 1.0]
    assert cs.is_filtered({"is_dead": True}) and cs.is_filtered({"x_cutscene": True}) and not cs.is_filtered({"is_dead": False})
    other = ConstraintSet()
    other.adopt(cs.to_payload())
    assert other.blocks_fire({"nearest_cop_dist": 5.0})


# ---------------------------------------------------------------- holds
def test_hold_protocol_and_scale() -> None:
    a = unpack_action(pack_action(RLAction(throttle_brake=0.6, hold_sec=2.5)))
    assert abs(a.hold_sec - 2.5) < 1e-6 and abs(a.throttle_brake - 0.6) < 1e-6
    assert unpack_action(pack_action(RLAction())).hold_sec == 0.0
    assert hold_from_output(-1.0) == pytest.approx(0.1) and hold_from_output(1.0) == pytest.approx(HOLD_MAX_SEC)
    assert hold_from_output(1.0, cap_sec=1.5) == pytest.approx(1.5)  # an activity can cap the hold
    for sec in (0.1, 0.5, 1.0, 3.0):
        assert hold_from_output(output_from_hold(sec)) == pytest.approx(sec, rel=1e-6)


def test_interrupts_end_a_hold_early() -> None:
    from game_connector.rl_server import RLBridgeServer

    srv = object.__new__(RLBridgeServer)
    srv.human = None
    base = TelemetryPacket(in_vehicle=False, player_health=150.0, body_health=1000.0, wanted_level=0, pos_x=0.0, pos_y=0.0,
                           nearest_ped_dist=-1.0, nearest_veh_dist=-1.0, nearest_cop_dist=-1.0)

    def with_(**kw) -> TelemetryPacket:
        d = {**base.__dict__} if hasattr(base, "__dict__") else {}
        return TelemetryPacket(**{**{f: getattr(base, f) for f in base.__dataclass_fields__}, **kw})

    check = lambda cur, el=0.5, trail=None: srv._hold_interrupt(base, cur, el, trail if trail is not None else [], 1.0)
    assert check(base) is None
    assert check(with_(is_dead=True)) == "dead"
    assert check(with_(player_health=130.0)) == "damage"
    assert check(with_(wanted_level=2)) == "wanted_change"
    assert check(with_(in_water=True)) == "water"
    assert check(with_(in_vehicle=True)) == "vehicle_change"
    assert check(with_(nearest_ped_dist=4.0)) == "person_near"
    assert check(with_(nearest_veh_dist=3.0)) == "vehicle_near"
    assert check(with_(nearest_cop_dist=25.0)) == "cop_near"
    import time

    trail = [(time.monotonic() - 1.1, 0.0, 0.0)]
    assert check(with_(pos_x=0.1, pos_y=0.1), el=1.5, trail=trail) == "blocked"


# ---------------------------------------------------------------- privileged critic + schema
def test_tele_array_is_ordered_and_signed_log() -> None:
    assert len(FIELDS) <= TELE_DIM and len(set(FIELDS)) == len(FIELDS)
    v = tele_array({"speed": 12.0, "nearest_ped_dist": -1.0, "in_vehicle": True, "unknown_field": 5})
    assert v.shape == (TELE_DIM,) and v[FIELDS.index("speed")] == pytest.approx(np.log1p(12.0), rel=1e-5)
    assert v[FIELDS.index("nearest_ped_dist")] < 0 and v[FIELDS.index("in_vehicle")] > 0
    assert not tele_array(None).any()


def test_actor_never_sees_the_privileged_array_but_the_critic_does() -> None:
    from gymnasium import spaces

    from compute_brain.multi_policy import _new_sac, _SpaceStubEnv

    obs_space = spaces.Dict({
        "image": spaces.Box(0, 255, (4, 84, 160), np.uint8),
        "vec": spaces.Box(-2, 2, (67,), np.float32),
        "tele": spaces.Box(-30, 30, (TELE_DIM,), np.float32),
    })
    model = _new_sac(_SpaceStubEnv(obs_space, spaces.Box(-1, 1, (6,), np.float32)), "cpu", 50, 8, 4, 10)
    actor_fe = model.actor.features_extractor
    critic_fe = model.critic.features_extractor
    assert actor_fe.role == "actor" and not actor_fe.use_tele and not hasattr(actor_fe, "tele_net")
    assert critic_fe.role == "critic" and critic_fe.use_tele
    obs = {"image": np.zeros((1, 4, 84, 160), np.uint8), "vec": np.zeros((1, 67), np.float32)}  # NO tele: the actor still plays
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == (1, 6)


# ---------------------------------------------------------------- the real server loop: holds, shield, human steps
def _server_with_fakes():
    import json
    import socket
    import time

    from game_connector.rl_server import RLBridgeServer, TelemetryListener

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
            self.foot_calls = 0
            self.car_calls = 0
            self.aim: list[bool] = []

        def apply_step(self, *a, **k):
            self.car_calls += 1

        def apply_on_foot_step(self, **k):
            import time

            self.foot_calls += 1
            time.sleep(k.get("duration_sec", 0.01))  # like the real actuator: one tick takes one tick

        def set_aim(self, on):
            self.aim.append(bool(on))

        def click_fire(self):
            sent.append({"click": 1})

        def bail_out_vehicle(self):
            pass

        def release_all(self):
            pass

        def close(self):
            pass

    tel = TelemetryListener(host="127.0.0.1", port=0)
    act = _Act()
    srv = RLBridgeServer(host="127.0.0.1", port=0, step_tick_sec=0.01, grabber=_Grab(), actuator=act, telemetry=tel, commands=_Cmd())
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def feed(d: dict) -> None:
        udp.sendto(json.dumps(d).encode(), ("127.0.0.1", tel.bound_port))
        time.sleep(0.05)

    return srv, act, feed, sent, tel, udp


def test_server_holds_the_keys_for_the_requested_time_and_an_interrupt_cuts_it_short() -> None:
    import threading
    import time

    from shared.rl_protocol import unpack_observation

    srv, act, feed, sent, tel, udp = _server_with_fakes()
    try:
        foot = {"in_vehicle": False, "player_health": 150.0, "nearest_ped_dist": -1.0, "nearest_veh_dist": -1.0, "pos_x": 0.0, "pos_y": 0.0}
        feed(foot)
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.5, hold_sec=0.25))))
        assert 20 <= act.foot_calls <= 30 and obs.info["hold_ticks"] == act.foot_calls and "interrupt" not in obs.info
        # a person appears 0.1 s into a 2 s hold: the hold ends early and says why
        act.foot_calls = 0
        threading.Timer(0.1, lambda: feed({**foot, "nearest_ped_dist": 4.0})).start()
        t0 = time.monotonic()
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.5, hold_sec=2.0))))
        assert time.monotonic() - t0 < 1.0 and obs.info.get("interrupt") == "person_near" and act.foot_calls < 200
        assert obs.info["activity_id"] == 0 and obs.info["activity_name"] == "mix"  # every reply carries the activity (the full list now and then)
    finally:
        udp.close()
        tel.close()


def test_shield_drops_the_shot_near_police_and_lets_it_through_elsewhere() -> None:
    srv, act, feed, sent, tel, udp = _server_with_fakes()
    try:
        foot = {"in_vehicle": False, "player_health": 150.0, "nearest_veh_dist": -1.0, "pos_x": 0.0, "pos_y": 0.0}
        feed({**foot, "nearest_cop_dist": 20.0})
        srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0)))
        assert {"click": 1} not in sent and not any(act.aim)  # blocked: no aim, no click
        feed({**foot, "nearest_cop_dist": 90.0})
        srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0)))
        assert {"click": 1} in sent and any(act.aim)
    finally:
        udp.close()
        tel.close()


def test_human_decision_is_recorded_as_an_agent_action_with_validity() -> None:
    from shared.rl_protocol import unpack_observation

    srv, act, feed, sent, tel, udp = _server_with_fakes()
    try:
        class _Human:
            active = True

            def start_window(self):
                pass

            def window_signature(self):
                return ("w",)

            def read_action(self, in_vehicle, cam_pitch, elapsed, tick_sec):
                return [0.1, 1.0, 0.0, -1.0, -1.0, 0.0]

        srv.human = _Human()
        srv.demo_max_hold_sec = 0.2
        feed({"in_vehicle": False, "player_health": 150.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_ped_dist": -1.0, "nearest_veh_dist": -1.0})
        obs = unpack_observation(srv._process_request(pack_action(RLAction())))
        assert obs.info["human_control"] and len(obs.info["human_action"]) == 6 and obs.info["human_valid"] is True
        assert 0.15 <= obs.info["hold_sec_done"] < 1.0
        # dead player -> not usable as a demonstration
        feed({"in_vehicle": False, "player_health": 0.0, "is_dead": True, "pos_x": 0.0, "pos_y": 0.0})
        obs = unpack_observation(srv._process_request(pack_action(RLAction())))
        assert obs.info["human_valid"] is False and obs.info["human_reason"]
    finally:
        udp.close()
        tel.close()


# ---------------------------------------------------------------- reverse only when stuck
def test_reverse_is_only_possible_when_the_car_is_stuck() -> None:
    import time

    from game_connector.rl_server import RLBridgeServer

    srv = object.__new__(RLBridgeServer)
    srv.allow_reverse = False
    moving = TelemetryPacket(in_vehicle=True, speed=12.0)
    assert srv._gate_reverse(0.8, moving) == 0.8  # forward is never touched
    assert srv._gate_reverse(-1.0, moving) == -1.0  # S while rolling forward is the BRAKE (it was cancelled before: no braking for traffic)
    stopped = TelemetryPacket(in_vehicle=True, speed=0.2)
    assert srv._gate_reverse(-1.0, stopped) == 0.0  # only just stopped: not "stuck" yet
    srv._veh_slow_since = time.monotonic() - 1.5  # nearly stopped for 1.5 s: stuck / blocked
    assert srv._gate_reverse(-1.0, stopped) == -1.0  # now reversing is allowed ...
    assert srv._gate_reverse(-0.7, moving) == -0.7  # ... and the manoeuvre may finish while it starts moving backwards
    srv._reverse_until = 0.0
    assert srv._gate_reverse(-0.7, moving) == -0.7  # still braking while rolling
    srv._veh_slow_since = None
    assert srv._gate_reverse(-0.7, stopped) == 0.0  # standing: S never starts a reverse by itself
    srv.allow_reverse = True  # the old behaviour is still available (--allow-reverse)
    assert srv._gate_reverse(-1.0, moving) == -1.0
    assert srv._gate_reverse(-1.0, TelemetryPacket(in_vehicle=False)) == -1.0  # not a car: not our business


# ---------------------------------------------------------------- losing the car, and own reward rules
def test_a_driving_activity_that_loses_its_car_looks_for_a_new_one_then_returns() -> None:
    from compute_brain.remote_gtav_env import RemoteGTAVEnv

    env = RemoteGTAVEnv(host="127.0.0.1", port=1)
    env._apply_activity(1)  # drive calm (requires a vehicle)
    env._vehicle_recovery({"in_vehicle": True}, human=False)
    assert env._activity_id == 1
    env._vehicle_recovery({"in_vehicle": False}, human=False)  # the car is gone ...
    env._no_vehicle_since -= 2.0  # ... for a while
    env._vehicle_recovery({"in_vehicle": False}, human=False)
    assert env.registry.get(env._activity_id).name == "find a vehicle" and env._chosen_activity_id == 1
    env._vehicle_recovery({"in_vehicle": True}, human=False)  # got into a new car
    assert env._activity_id == 1 and env.reward_engine.activity_rules == env.registry.get(1).rewards
    env._apply_activity(3)  # "run and explore" needs no vehicle: nothing is overridden
    env._vehicle_recovery({"in_vehicle": False}, human=False)
    env._no_vehicle_since = 0.0
    env._vehicle_recovery({"in_vehicle": False}, human=False)
    assert env._activity_id == 3


def test_find_a_vehicle_ends_as_soon_as_the_human_sits_in_a_car() -> None:
    from compute_brain.remote_gtav_env import RemoteGTAVEnv

    env = RemoteGTAVEnv(host="127.0.0.1", port=1)
    env._apply_activity(1)
    env._vehicle_recovery({"in_vehicle": False}, human=False)
    env._no_vehicle_since -= 2.0
    env._vehicle_recovery({"in_vehicle": False}, human=False)
    assert env.registry.get(env._activity_id).name == "find a vehicle"
    env._vehicle_recovery({"in_vehicle": False}, human=True)    # the human walks: nothing changes
    assert env.registry.get(env._activity_id).name == "find a vehicle"
    env._vehicle_recovery({"in_vehicle": True}, human=True)     # the human gets in: back to drive calm at once
    assert env._activity_id == 1
    env._vehicle_recovery({"in_vehicle": False}, human=True)    # a human who leaves the car is never put into 'find a vehicle'
    env._no_vehicle_since = 0.0
    env._vehicle_recovery({"in_vehicle": False}, human=True)
    assert env._activity_id == 1


def test_a_new_activity_has_its_own_reward_rules_and_they_count_as_units() -> None:
    from compute_brain.reward_engine import LocalRewardEngine
    from shared.reward_templates import rules_from_templates

    reg = ActivityRegistry()
    a = reg.add("headhunt", requires="foot", imitation_only=False, rewards=rules_from_templates(["headshots", "no_damage"]))
    assert [r["field"] for r in a.rewards] == ["headshot_hits", "player_health", "body_health"]
    e = LocalRewardEngine(step_dt=0.5, spec_scoring=True, agent_controls_exit=True, grace_steps=0, terminate_on_foot=False)
    e.set_task("free")
    e.activity_rules = a.rewards
    foot = {"in_vehicle": False, "player_health": 200.0, "nearest_veh_dist": 40.0, "peds_hit": 0, "kills": 0, "hit_events": 0,
            "ped_speed": 4.0, "speed": 4.0, "pos_y": 0.0, "headshot_hits": 0}
    e.on_reset({**foot, "pos_x": 0.0})
    base = e.evaluate({**foot, "pos_x": 2.0})[3]["unit_reward"]
    got = e.evaluate({**foot, "pos_x": 4.0, "headshot_hits": 1})[3]["unit_reward"]  # one head shot
    hurt = e.evaluate({**foot, "pos_x": 6.0, "headshot_hits": 1, "player_health": 150.0})[3]["unit_reward"]  # lost health
    assert got - base > 0.8  # +1 for the head shot, whatever the rule weight
    assert hurt < base  # health lost counts against it


def test_activities_json_edits_are_picked_up_and_the_menu_shows_other(tmp_path: Path) -> None:
    import json

    reg = ActivityRegistry(tmp_path / "a.json")
    reg.save()
    reg.reload_if_changed()
    v0 = reg.version
    data = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    data["activities"][3]["rewards"] = [{"field": "speed", "mode": "level", "weight": 0.2}]
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    assert reg.reload_if_changed() is True and reg.version == v0 + 1 and reg.get(3).rewards[0]["field"] == "speed"
    menu = ActivityMenu(reg, overlay=None)
    menu.open()
    assert "OTHER" in menu.render()  # the entry for a new activity is always listed


def test_server_counts_melee_swings_once_per_animation_and_only_for_melee_weapons() -> None:
    import time

    from shared.rl_protocol import unpack_observation

    srv, act, feed, sent, tel, udp = _server_with_fakes()
    try:
        foot = {"in_vehicle": False, "player_health": 150.0, "nearest_veh_dist": -1.0, "pos_x": 0.0, "pos_y": 0.0, "nearest_cop_dist": -1.0}
        feed({**foot, "weapon_hash": 2725352035})  # bare hands
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0))))
        assert obs.info["raw"]["swings"] == 1
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0))))
        assert obs.info["raw"]["swings"] == 1  # clicking again at once is the same swing
        time.sleep(0.5)
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0))))
        assert obs.info["raw"]["swings"] == 2
        feed({**foot, "weapon_hash": 324215364})  # a gun: pulling the trigger is a SHOT (counted by the script), not a swing
        time.sleep(0.5)
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0))))
        assert obs.info["raw"]["swings"] == 2
    finally:
        udp.close()
        tel.close()


def test_police_may_be_shot_in_rogue_mode_and_in_self_defence_only(tmp_path: Path) -> None:
    import json

    cs = ConstraintSet(tmp_path / "constraints.json")
    cop = {"nearest_cop_dist": 12.0}
    assert cs.blocks_fire(cop, "shoot practice")                                   # normal: shielded
    assert cs.blocks_fire(cop, "drive rogue") is None                              # rogue fights the police
    assert cs.blocks_fire(dict(cop, x_under_attack=True), "shoot practice") is None  # self-defence
    assert cs.blocks_fire(dict(cop, x_under_attack=False), "mix (agent decides)")
    # an OLD constraints.json (no exceptions in the file) is upgraded when it is read / adopted
    old = {"version": 1, "rules": [{"name": "never shoot police", "kind": "block_fire", "when": {"nearest_cop_dist": ["between", 0.0, 40.0]}, "scope": ["*"]}]}
    f = tmp_path / "old.json"
    f.write_text(json.dumps(old), encoding="utf-8")
    c2 = ConstraintSet(f)
    assert c2.blocks_fire(cop, "shoot practice") and c2.blocks_fire(cop, "drive rogue") is None
    c3 = ConstraintSet()
    c3.adopt(old)
    assert c3.blocks_fire(dict(cop, x_under_attack=True), "fight bare hands") is None


def test_f10_opens_the_focus_menu_and_numpad_picks_what_to_train(tmp_path: Path) -> None:
    from game_connector.activity_menu import VK_F10

    reg = ActivityRegistry(tmp_path / "a.json")
    menu = ActivityMenu(reg, overlay=None, choose_window_sec=5.0)
    down: set[int] = set()
    kd = lambda vk: vk in down  # noqa: E731

    def press(vk: int) -> None:
        down.add(vk)
        menu.poll(kd)
        down.discard(vk)
        menu.poll(kd)

    assert menu.focus is None and not menu.focus_open
    press(VK_F10)
    assert menu.focus_open and "calm driving" in menu.render()
    press(NUMPAD["num1"])                                  # Num1 = calm driving
    assert menu.focus == "calm" and not menu.focus_open and menu.current.name == "drive calm"
    assert "FOCUS: training only calm" in menu.render()
    press(VK_F10)
    press(NUMPAD["num3"])
    assert menu.focus == "shoot" and menu.current.name == "shoot practice"
    press(VK_F10)
    press(NUMPAD["num0"])                                  # Num0 = off
    assert menu.focus == "" and "FOCUS" not in menu.render()
    press(VK_F10)
    press(VK_F10)                                          # F10 again closes it without a choice
    assert not menu.focus_open and menu.focus == ""


def test_find_a_vehicle_assist_only_in_that_activity_and_within_reach() -> None:
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "game_computer"))
    from game_connector.rl_server import RLBridgeServer

    def pkt(**kw):
        raw = dict(nearest_veh_dist=20.0, nearest_veh_angle=-30.0, nearest_veh_speed=0.0)
        raw.update(kw)
        return SimpleNamespace(in_vehicle=False, is_dead=False, entering_vehicle=False, to_raw=lambda: raw)

    stub = SimpleNamespace(_act_name=lambda: "find a vehicle")
    assert RLBridgeServer._vehicle_approach(stub, pkt()) == (-30.0, 20.0)
    assert RLBridgeServer._vehicle_approach(stub, pkt(nearest_veh_speed=12.0)) == (-30.0, 20.0)  # a moving vehicle is chased too
    assert RLBridgeServer._vehicle_approach(stub, pkt(nearest_veh_dist=90.0)) is None        # too far
    assert RLBridgeServer._vehicle_approach(SimpleNamespace(_act_name=lambda: "mix"), pkt()) is None


def test_rogue_agent_in_f11_f10_constraints_cop_engage_and_routing(tmp_path: Path) -> None:
    import json
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "game_computer"))
    from compute_brain.multi_policy import pick_agent
    from game_connector.activity_menu import NUM_ADD, VK_F10
    from game_connector.rl_server import RLBridgeServer
    from shared.constraints import ConstraintSet
    from shared.focus import resolve as resolve_focus

    # Slot 9 default & backfill on an old activities.json (routes to shoot so guns train shooting mode)
    reg = ActivityRegistry(tmp_path / "a.json")
    ra = reg.get(9)
    assert ra is not None and ra.name == "rogue agent" and ra.agent == "shoot" and ra.requires == "any" and ra.objective == "rogue"
    legacy_path = tmp_path / "legacy_a.json"
    legacy_path.write_text(json.dumps({"version": 1, "activities": [{"id": 0, "name": "mix (agent decides)"}]}), encoding="utf-8")
    assert ActivityRegistry(legacy_path).get(9).name == "rogue agent"

    # F11 page 2 Num1 picks rogue agent, and F10 Num7 picks rogue_agent focus
    menu = ActivityMenu(reg, overlay=None, choose_window_sec=5.0)
    down: set[int] = set()
    kd = lambda vk: vk in down  # noqa: E731

    def press(vk: int) -> None:
        down.add(vk)
        menu.poll(kd)
        down.discard(vk)
        menu.poll(kd)

    menu.open()
    press(NUM_ADD)
    assert "rogue agent" in menu.render()
    press(NUMPAD["num1"])
    assert menu.current.name == "rogue agent"

    menu.select(0)
    press(VK_F10)
    assert "rogue agent" in menu.render()
    press(NUMPAD["num7"])
    assert menu.focus == "rogue_agent" and menu.current.name == "rogue agent"
    assert resolve_focus("rogue_agent") == ("rogue agent", ("shoot", "driving"))
    assert resolve_focus("rogue agent") == ("rogue agent", ("shoot", "driving"))

    # Constraints allow shooting police in rogue agent (including upgraded rules)
    cop = {"nearest_cop_dist": 12.0, "x_under_attack": False}
    cs = ConstraintSet()
    assert cs.blocks_fire(cop, "rogue agent") is None
    cs_upgraded = ConstraintSet()
    cs_upgraded.adopt({"rules": [{"name": "never shoot police", "kind": "block_fire", "when": {"nearest_cop_dist": ["between", 0.0, 40.0]},
                                 "scope": ["*"], "except_scope": ["drive rogue"], "unless": {"x_under_attack": ["is", True]}}]})
    assert cs_upgraded.blocks_fire(cop, "rogue agent") is None

    # Agent routing trains shooting mode on foot and driving mode in vehicle
    env_stub = SimpleNamespace(registry=reg, _activity_id=9)
    assert pick_agent(env_stub, {"in_vehicle": False}) == "shoot"
    assert pick_agent(env_stub, {"in_vehicle": True}) == "driving"

    # Cop engage turns toward nearby cops on foot even at 0 stars in rogue agent
    srv = SimpleNamespace(_act_name=lambda: "rogue agent", _under_attack=lambda _p: False)
    pkt0 = SimpleNamespace(in_vehicle=False, is_dead=False, to_raw=lambda: {"nearest_cop_dist": 15.0, "wanted_level": 0, "nearest_cop_angle": 42.0})
    assert RLBridgeServer._cop_engage(srv, pkt0) == 42.0


def test_close_melee_only_when_bare_hands_or_pulled_out_of_vehicle() -> None:
    import time
    from shared.rl_protocol import unpack_observation

    srv, act, feed, _sent, tel, udp = _server_with_fakes()
    equipped: list[str] = []
    act.weapon_keys = {"pistol": 1}
    act.equip = lambda slot: equipped.append(slot)
    try:
        srv.menu = ActivityMenu(srv.activities, overlay=None)
        srv.menu.select(9)  # rogue agent
        foot_unarmed = {"in_vehicle": False, "player_health": 150.0, "nearest_veh_dist": -1.0, "pos_x": 0.0, "pos_y": 0.0,
                        "nearest_cop_dist": -1.0, "nearest_ped_dist": 1.8, "attackers": 2, "weapon_hash": 2725352035}
        feed(foot_unarmed)
        srv._last_equip_at = 0.0
        obs = unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.2, fire=1.0))))
        # Even with attackers at 1.8m, NOT pulled out -> equips gun and does NOT randomly punch thin air
        assert equipped == ["pistol"]
        assert obs.info["raw"]["swings"] == 0

        # Pulled out of a vehicle with someone right at 1.8m -> equips unarmed and punches back
        equipped.clear()
        srv._veh_seen_at = time.monotonic() - 1.0
        srv._last_exit_at = 0.0
        srv._last_equip_at = 0.0
        feed({**foot_unarmed, "weapon_hash": 324215364})  # currently holding a gun
        unpack_observation(srv._process_request(pack_action(RLAction(throttle_brake=0.0, fire=1.0))))
        assert equipped == ["unarmed"]
    finally:
        udp.close()
        tel.close()


def test_overlay_windows_are_clickthrough_and_excluded_from_capture() -> None:
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "game_computer"))
    from game_connector.activity_menu import WDA_EXCLUDEFROMCAPTURE, _style_overlay_hwnd

    calls: list[tuple] = []
    u32 = SimpleNamespace(
        GetParent=lambda wid: 4321,
        GetWindowLongW=lambda hwnd, idx: 0x0,
        SetWindowLongW=lambda hwnd, idx, val: calls.append(("style", hwnd, idx, val)),
        SetWindowDisplayAffinity=lambda hwnd, flag: calls.append(("wda", hwnd, flag)),
    )
    assert _style_overlay_hwnd(SimpleNamespace(winfo_id=lambda: 1234), user32=u32) == 4321
    assert ("style", 4321, -20, 0x80000 | 0x20 | 0x8000000 | 0x80) in calls
    assert ("wda", 4321, WDA_EXCLUDEFROMCAPTURE) in calls


