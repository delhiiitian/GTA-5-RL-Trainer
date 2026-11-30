"""Tests for shared protocol framing, key sanitization, novelty engine, and connector API."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

_GAME_DIR = Path(__file__).resolve().parents[2] / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

from compute_brain.fast_driver import FastDrivingAgent
from compute_brain.main import MotionIntent
from compute_brain.memory_novelty import NoveltyEngine
from compute_brain.rl_learner import OnlineRLPolicy
from compute_brain.road_vision import DetectedBox, DrivingPerception, mark_own_player_box
from compute_brain.tts_speaker import NaturalSpeaker, _clean_for_speech, is_similar_speech
from compute_brain.vision_brain import _extract_json
from compute_brain.walk_road_agent import WalkRoadAgent
from shared.protocol import (
    ControlCommand,
    pack_audio,
    pack_frame,
    sanitize_keys,
    unpack_audio,
    unpack_frame,
)


def _make_test_jpeg(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (160, 90), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_frame_and_audio_roundtrip() -> None:
    jpeg = _make_test_jpeg((40, 120, 200))
    packed = pack_frame(1234.5, 1280, 720, jpeg)
    ts, w, h, out_jpeg = unpack_frame(packed)
    assert ts == 1234.5
    assert (w, h) == (1280, 720)
    assert out_jpeg == jpeg

    pcm = b"\x01\x02" * 480
    a_packed = pack_audio(99.25, 48000, 2, pcm)
    a_ts, sr, ch, out_pcm = unpack_audio(a_packed)
    assert a_ts == 99.25
    assert (sr, ch) == (48000, 2)
    assert out_pcm == pcm


def test_key_sanitization_blocks_unsafe_keys() -> None:
    cleaned = sanitize_keys(["W", "alt+f4", "win", "shift", "f", "w", "esc"])
    assert cleaned == ["w", "shift", "f"]

    cmd = ControlCommand(keys_hold=["W", "delete", "ctrl"], keys_tap=["f4", "f"], mouse_dx=120)
    assert cmd.keys_hold == ["w", "ctrl"]
    assert cmd.keys_tap == ["f"]


def _make_textured_jpeg(seed: int) -> bytes:
    img = Image.new("RGB", (320, 180), color=(20, 30, 40))
    draw = ImageDraw.Draw(img)
    for i in range(10):
        x = (seed * 37 + i * 29) % 280
        y = (seed * 19 + i * 23) % 140
        draw.rectangle([x, y, x + 35, y + 35], fill=((seed * 53 + i * 40) % 255, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_activity_objectives_completion_and_failure() -> None:
    engine = NoveltyEngine(window_size=8, max_stall_steps=4)
    assert engine.has_locked_objective is False

    frame_a = _make_textured_jpeg(1)
    frame_b = _make_textured_jpeg(5)

    # First frame locks the scene-grounded objective.
    res1 = engine.record(
        observation="Red car parked on the street ahead.",
        proposed_objective="Walk to the red car and get inside it.",
        objective_status="active",
        outcome_reason="",
        cmd=ControlCommand(seq=1, keys_hold=["w"]),
        speech="I see a red car ahead, walking over to grab it.",
        frame_delta=engine.compute_frame_delta(frame_a),
        location_type="sidewalk",
    )
    assert res1 is None
    assert engine.has_locked_objective is True
    assert "red car" in engine.current_objective.lower()

    # Transitioning into vehicle automatically completes a car-entry objective.
    res2 = engine.record(
        observation="Sitting inside the red car.",
        proposed_objective="Walk to the red car and get inside it.",
        objective_status="active",
        outcome_reason="",
        cmd=ControlCommand(seq=2, keys_tap=["f"]),
        speech="Got in!",
        frame_delta=engine.compute_frame_delta(frame_b),
        location_type="in_vehicle",
    )
    assert res2 == (True, "Walk to the red car and get inside it.", "entered the target vehicle")
    assert engine.has_locked_objective is False

    # Next objective: stop near a truck -> explicit failure if stopped near a regular car.
    engine.record(
        observation="Driving down road.",
        proposed_objective="Drive on the road and stop near a truck.",
        objective_status="active",
        outcome_reason="",
        cmd=ControlCommand(seq=3, keys_hold=["w"]),
        speech="Cruising down the road looking for a truck.",
        frame_delta=12.0,
        location_type="in_vehicle",
    )
    res_fail = engine.record(
        observation="Stopped next to a regular sedan instead of a truck.",
        proposed_objective="Drive on the road and stop near a truck.",
        objective_status="failed",
        outcome_reason="stopped near a regular car instead of a truck",
        cmd=ControlCommand(seq=4, keys_hold=["s"]),
        speech="",
        frame_delta=4.0,
        location_type="in_vehicle",
    )
    assert res_fail == (False, "Drive on the road and stop near a truck.", "stopped near a regular car instead of a truck")
    assert engine.is_repetitive_speech("Cruising down the road looking for a truck.") is True


def test_rl_learner_activity_wins_and_failures(tmp_path: Path) -> None:
    policy_file = tmp_path / "rl_policy.json"
    rl = OnlineRLPolicy(save_path=str(policy_file))

    s1 = rl.observe(_make_textured_jpeg(1), location_type="sidewalk")
    rl.record_action(s1, ControlCommand(seq=1, keys_hold=["w"], mouse_dx=0), location_type="sidewalk")

    s2 = rl.observe(_make_textured_jpeg(9), location_type="road")
    r_good = rl.learn_from_outcome(s2)
    assert r_good > 0.3
    assert rl.q_table[s1.state_key]["walk_forward"] > 0

    # Driving off-road/blocked yields negative step reward.
    wall = _make_test_jpeg((90, 90, 90))
    s_wall1 = rl.observe(wall, location_type="wall_corner")
    rl.record_action(s_wall1, ControlCommand(seq=2, keys_hold=["w"], mouse_dx=0), location_type="wall_corner")
    s_wall2 = rl.observe(wall, location_type="wall_corner")
    r_bad = rl.learn_from_outcome(s_wall2, vlm_reported_blocked=True)
    assert r_bad < -0.5

    # Activity failure backpropagates -2.0 penalty and stores failure lesson.
    lesson = rl.complete_episode(success=False, objective="Stop near a truck", reason="stopped near a regular car")
    assert "FAIL (-2.0)" in lesson
    assert rl.episode_stats["failures"] == 1

    # On-foot sanitizer strips A/D strafe from W + mouse turn.
    sanitized = rl.sanitize_on_foot(ControlCommand(seq=3, keys_hold=["w", "a"], mouse_dx=200), location_type="sidewalk")
    assert sanitized.keys_hold == ["w"]

    rl.save()
    reloaded = OnlineRLPolicy(save_path=str(policy_file))
    assert reloaded.total_steps == rl.total_steps
    assert reloaded.q_table == rl.q_table
    assert reloaded.episode_stats["failures"] == 1


def test_motion_intent_continuous_heartbeat_and_carjack_escape() -> None:
    intent = MotionIntent()
    intent.update_from_decision(ControlCommand(seq=1, keys_hold=["w"], mouse_dx=120), "sidewalk", threat=False)

    hb1 = intent.build_heartbeat(seq=10)
    hb2 = intent.build_heartbeat(seq=11)
    assert hb1.keys_hold == ["w"]
    assert hb2.keys_hold == ["w"]
    assert hb1.mouse_dx == 30
    assert hb2.mouse_dx == 30

    # Tapping F to jack a car triggers door-animation pause then automatic getaway sprint/gas.
    intent.update_from_decision(ControlCommand(seq=2, keys_hold=[], keys_tap=["f"]), "road", threat=False)
    hb_door = intent.build_heartbeat(seq=12)
    assert hb_door.keys_tap == ["f"]
    assert hb_door.keys_hold == []

    # Simulate 1.2s later when driver is seated and angry owner approaches.
    intent.carjack_phase_until -= 1.5
    hb_escape = intent.build_heartbeat(seq=13)
    assert "w" in hb_escape.keys_hold


def test_fast_driving_agent_dodge_and_crash_reverse(tmp_path: Path) -> None:
    agent = FastDrivingAgent(rl_save_path=str(tmp_path / "drive_rl.json"))

    # Clear road ahead -> cruise forward
    clear_p = DrivingPerception(0.0, 0.8, True, None, 0.0, 0.0, 0.0, 0.0, 8.5, "", 12.0, [])
    d1 = agent.step(clear_p, seq=1)
    assert d1.mode == "CRUISE"
    assert "w" in d1.command.keys_hold

    # Obstacle on right of lane -> dodge left
    dodge_p = DrivingPerception(0.0, 0.8, True, None, 0.60, -0.85, 0.0, 0.6, 7.0, "truck", 14.0, [])
    d2 = agent.step(dodge_p, seq=2)
    assert d2.mode == "DODGE"
    assert d2.steer < 0

    # Motion stalls (< 2.2) for > 1.15s -> triggers REVERSE with s + a/d
    stalled_p = DrivingPerception(0.0, 0.5, True, None, 0.2, 0.0, 0.0, 0.4, 0.8, "", 11.0, [])
    agent.step(stalled_p, seq=3)
    agent._stuck_since -= 1.5  # type: ignore[operator]
    d_rev = agent.step(stalled_p, seq=4)
    assert d_rev.mode == "REVERSE"
    assert "s" in d_rev.command.keys_hold
    assert ("a" in d_rev.command.keys_hold) or ("d" in d_rev.command.keys_hold)


def test_walk_road_agent_points_and_offroad_recovery(tmp_path: Path) -> None:
    agent = WalkRoadAgent(rl_save_path=str(tmp_path / "walk_rl.json"))

    # Step 1 & 2 on the road -> +1.0 point reward and sprinting (w + shift)
    on_road = DrivingPerception(0.0, 0.7, True, None, 0.0, 0.0, 0.0, 0.0, 4.5, "", 40.0, [])
    d1 = agent.step(on_road, seq=1)
    assert d1.status == "ON_ROAD"
    assert d1.command.keys_hold == ["w", "shift"]
    d2 = agent.step(on_road, seq=2)
    assert d2.last_reward == 1.0
    assert d2.score == 1.0

    # Stepping off the road (road visible to the left) -> loses -2.0 points and steers left back onto road
    off_road = DrivingPerception(-0.65, 0.4, False, None, 0.0, 0.0, 0.0, 0.0, 4.0, "", 40.0, [])
    d3 = agent.step(off_road, seq=3)
    assert d3.status == "OFF_ROAD"
    assert d3.last_reward == -2.0
    assert d3.score == -1.0
    assert d3.command.mouse_dx < 0

    # Near right edge of road patch (margin_right < 0.12) -> pushes left back toward patch center
    near_right_edge = DrivingPerception(
        0.0, 0.7, True, None, 0.0, 0.0, 0.0, 0.0, 4.5, "", 40.0, [],
        road_left_edge=0.10, road_right_edge=0.56, margin_left=0.40, margin_right=0.06,
    )
    d_edge = agent.step(near_right_edge, seq=31)
    assert d_edge.command.mouse_dx < 0

    # Heading lock: repeated right dodges must stay bounded (never U-turn 180°)
    dodge_right = DrivingPerception(0.0, 0.7, True, None, 0.7, 0.9, 0.6, 0.0, 4.0, "car", 40.0, [])
    for seq in range(4, 25):
        agent.step(dodge_right, seq=seq)
    assert abs(agent.heading_deg) <= 140.0

    # Once road is clear again, heading gently returns toward 0° forward
    before_hdg = abs(agent.heading_deg)
    for seq in range(25, 45):
        agent.step(on_road, seq=seq)
    assert abs(agent.heading_deg) < before_hdg

    # Front blocked + right blocked -> left_open_score > right_open_score -> MUST sidestep LEFT ("a")!
    corner_wall = DrivingPerception(
        -0.4, 0.1, False, None, 0.0, 0.0, 0.0, 0.0, 0.5, "", 40.0, [],
        front_wall_ratio=0.75, left_open_score=0.80, right_open_score=0.05,
    )
    d_bypass = agent.step(corner_wall, seq=46)
    assert d_bypass.status == "BYPASS"
    assert "a" in d_bypass.command.keys_hold
    assert d_bypass.command.mouse_dx < 0

    # Diagonal forward-left bypass sprints clear of the corner without snapping back right
    agent._bypass_turn_until -= 1.0
    d_bypass_run = agent.step(corner_wall, seq=47)
    assert d_bypass_run.status == "BYPASS"
    assert d_bypass_run.command.keys_hold == ["w", "a", "shift"]
    assert d_bypass_run.command.mouse_dx == 0


def test_mark_own_player_keeps_nearby_npc_targetable() -> None:
    own = DetectedBox("person", 0.95, x1=0.45, y1=0.52, x2=0.55, y2=0.88)
    nearby_npc = DetectedBox("person", 0.88, x1=0.44, y1=0.44, x2=0.54, y2=0.72)
    boxes = [own, nearby_npc]
    mark_own_player_box(boxes)
    assert own.is_own_car is True
    assert nearby_npc.is_own_car is False


def test_walk_road_agent_hunts_and_hits_person_5_to_10_times(tmp_path: Path) -> None:
    agent = WalkRoadAgent(rl_save_path=str(tmp_path / "npc_rl.json"))
    agent._rng.random = lambda: 0.1  # guarantee deterministic approach in test

    far_person = DetectedBox("person", 0.85, x1=0.62, y1=0.45, x2=0.68, y2=0.55)
    p_far = DrivingPerception(0.0, 0.7, True, None, 0.0, 0.0, 0.0, 0.0, 4.0, "", 40.0, [far_person])
    d_app = agent.step(p_far, seq=1)
    assert d_app.status == "APPROACH_NPC"
    assert d_app.command.keys_hold == ["w", "shift"]
    assert d_app.command.mouse_dx > 0

    close_person = DetectedBox("person", 0.90, x1=0.44, y1=0.44, x2=0.58, y2=0.76)
    p_close = DrivingPerception(0.0, 0.7, True, None, 0.0, 0.0, 0.0, 0.0, 4.0, "", 40.0, [close_person])
    hits = 0
    for idx in range(2, 25):
        agent._npc_last_hit_at -= 0.4
        d_hit = agent.step(p_close, seq=idx)
        if d_hit.status.startswith("HIT_NPC"):
            assert "shift" not in d_hit.command.keys_hold
            if "r" in d_hit.command.keys_tap or d_hit.command.mouse_click == "left":
                hits += 1
        elif hits >= 5:
            break

    assert 5 <= hits <= 10


def test_json_extraction_and_speech_cleaning() -> None:
    parsed = _extract_json('```json\n{"observation":"road","keys_hold":["w"],"speech":"Nice!"}\n```')
    assert parsed["observation"] == "road"
    assert _clean_for_speech("[laughs] *Whoa!* Look at that car!! 🚗") == "Whoa! Look at that car!!"
    assert is_similar_speech("Let's check out that red car!", ["Let us check out that red car."]) is True
    assert is_similar_speech("Whoa, look at that helicopter!", ["Let us check out that red car."]) is False

    speaker = NaturalSpeaker(backend="none")
    speaker.backend = "pyttsx3"
    speaker._stop_event.set()
    assert speaker.speak("Heading down Vinewood Boulevard now.") is True
    assert speaker.speak("Heading down Vinewood Boulevard now.") is False
    assert speaker.voice == "am_michael"


def test_connector_server_health_and_auth() -> None:
    server_mod = pytest.importorskip("game_connector.server")
    runtime = server_mod.ConnectorRuntime(
        auth_token="secret123",
        fps=10,
        width=640,
        height=360,
        quality=70,
        enable_audio=False,
        window_title="NonExistentWindow",
    )
    app = server_mod.create_app(runtime)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert runtime.check_token("secret123") is True
        assert runtime.check_token("wrong") is False

        with client.websocket_connect("/ws/control?token=secret123") as ws:
            ws.send_text(ControlCommand(seq=7, release_all=True).model_dump_json())
            ack = ws.receive_json()
            assert ack == {"ok": True, "seq": 7}
