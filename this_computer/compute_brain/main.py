"""Parallel multi-loop orchestrator: Video + Audio + 5Hz Reflex Motion + VLM Planner + TTS."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import websockets

from compute_brain.config import Settings
from compute_brain.fast_driver import FastDrivingAgent
from compute_brain.memory_novelty import NoveltyEngine
from compute_brain.rl_learner import OnlineRLPolicy
from compute_brain.road_vision import RoadVision
from compute_brain.stream_hud import StreamHUD
from compute_brain.tts_speaker import NaturalSpeaker, resolve_output_device
from compute_brain.vision_brain import VisionBrain
from compute_brain.walk_road_agent import WalkRoadAgent
from shared.protocol import ControlCommand, unpack_audio, unpack_frame

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("compute_brain")


class SharedFrameBuffer:
    """Holds the newest JPEG frame received from the Game Laptop."""

    def __init__(self) -> None:
        self.jpeg_bytes: Optional[bytes] = None
        self.received_at: float = 0.0
        self.frame_count: int = 0


@dataclass
class MotionIntent:
    """Continuous motion state shared between the VLM planner and the 5Hz reflex driver."""

    keys_hold: list[str] = field(default_factory=list)
    steer_dx_per_tick: int = 0
    pending_taps: list[str] = field(default_factory=list)
    pending_mouse_dx: int = 0
    pending_mouse_dy: int = 0
    pending_click: Optional[str] = None
    location_type: str = "unknown"
    carjack_phase_until: float = 0.0
    carjack_drive_until: float = 0.0
    threat_until: float = 0.0
    last_vlm_update: float = 0.0

    def update_from_decision(
        self,
        cmd: ControlCommand,
        location_type: str,
        threat: bool,
    ) -> None:
        now = time.monotonic()
        self.location_type = location_type
        self.keys_hold = list(cmd.keys_hold)
        self.pending_taps.extend(cmd.keys_tap)
        self.pending_click = cmd.mouse_click

        # Split large camera turns cleanly as one-shot delta; keep gentle steering continuous.
        if abs(cmd.mouse_dx) >= 350:
            self.pending_mouse_dx += cmd.mouse_dx
            self.steer_dx_per_tick = 0
        else:
            self.steer_dx_per_tick = int(round(cmd.mouse_dx * 0.25))

        self.pending_mouse_dy += cmd.mouse_dy
        self.last_vlm_update = now

        # Arm carjack getaway reflex whenever F is tapped to hijack a vehicle.
        if "f" in cmd.keys_tap and location_type != "in_vehicle":
            self.carjack_phase_until = now + 1.1  # door-pull animation
            self.carjack_drive_until = now + 4.0  # immediate gas/sprint escape from angry owner

        if threat:
            self.threat_until = now + 3.5

    def build_heartbeat(self, seq: int) -> ControlCommand:
        """Build a 0.2s continuous heartbeat command so keys never drop while VLM thinks."""
        now = time.monotonic()
        taps = list(self.pending_taps)
        self.pending_taps.clear()

        dx = self.pending_mouse_dx
        self.pending_mouse_dx = 0
        dy = self.pending_mouse_dy
        self.pending_mouse_dy = 0
        click = self.pending_click
        self.pending_click = None

        keys = list(self.keys_hold)
        if now < self.carjack_phase_until:
            keys = []
        elif now < self.carjack_drive_until:
            keys = ["w"] if self.location_type == "in_vehicle" else ["w", "shift"]
        elif now < self.threat_until:
            keys = ["w"] if self.location_type == "in_vehicle" else ["w", "shift"]
        elif dx == 0 and self.steer_dx_per_tick != 0:
            dx = self.steer_dx_per_tick

        return ControlCommand(
            seq=seq,
            keys_hold=keys,
            keys_tap=taps,
            mouse_dx=max(-1450, min(1450, dx)),
            mouse_dy=max(-450, min(450, dy)),
            mouse_click=click,  # type: ignore[arg-type]
            duration_sec=0.6,
        )


async def video_receiver_task(
    settings: Settings,
    frame_buf: SharedFrameBuffer,
    hud: StreamHUD,
    stop_event: asyncio.Event,
) -> None:
    """Connect to Game Laptop /ws/video and update the OBS preview window."""
    url = f"ws://{settings.game_host}:{settings.game_port}/ws/video?token={settings.auth_token}"
    fps_counter = 0
    fps_window_start = time.monotonic()
    measured_fps = 0.0

    while not stop_event.is_set():
        try:
            async with websockets.connect(url, max_size=4 * 1024 * 1024, ping_interval=5) as ws:
                logger.info("Connected to video stream: %s:%d", settings.game_host, settings.game_port)
                while not stop_event.is_set():
                    payload = await ws.recv()
                    if not isinstance(payload, (bytes, bytearray)):
                        continue
                    ts, _w, _h, jpeg = unpack_frame(bytes(payload))
                    frame_buf.jpeg_bytes = jpeg
                    frame_buf.received_at = time.monotonic()
                    frame_buf.frame_count += 1

                    fps_counter += 1
                    elapsed = frame_buf.received_at - fps_window_start
                    if elapsed >= 1.0:
                        measured_fps = fps_counter / elapsed
                        fps_counter = 0
                        fps_window_start = frame_buf.received_at

                    latency_ms = max(0.0, (time.time() - ts) * 1000.0)
                    hud.update_frame(jpeg, latency_ms=latency_ms, fps=measured_fps)
        except Exception as exc:
            logger.warning("Video stream disconnected (%s); retrying in 2s...", exc)
            await asyncio.sleep(2.0)


async def audio_receiver_task(settings: Settings, stop_event: asyncio.Event) -> None:
    """Stream GTA 5 game audio from the Game Laptop onto this laptop."""
    if not settings.game_audio_enabled:
        return
    import sounddevice as sd

    url = f"ws://{settings.game_host}:{settings.game_port}/ws/audio?token={settings.auth_token}"
    device_idx = resolve_output_device(settings.game_audio_device)

    while not stop_event.is_set():
        stream = None
        current_cfg: Optional[tuple[int, int]] = None
        try:
            async with websockets.connect(url, max_size=1024 * 1024) as ws:
                logger.info("Connected to Game Laptop audio stream")
                while not stop_event.is_set():
                    payload = await ws.recv()
                    if not isinstance(payload, (bytes, bytearray)):
                        continue
                    _ts, sr, ch, pcm = unpack_audio(bytes(payload))
                    if current_cfg != (sr, ch):
                        if stream is not None:
                            stream.stop()
                            stream.close()
                        stream = sd.OutputStream(samplerate=sr, channels=ch, dtype="int16", device=device_idx)
                        stream.start()
                        current_cfg = (sr, ch)
                    arr = np.frombuffer(pcm, dtype=np.int16).reshape(-1, ch)
                    await asyncio.to_thread(stream.write, arr)
        except Exception as exc:
            logger.info("Game audio stream unavailable (%s); retrying in 5s...", exc)
            await asyncio.sleep(5.0)
        finally:
            if stream is not None:
                stream.stop()
                stream.close()


async def reflex_control_task(
    settings: Settings,
    hud: StreamHUD,
    intent: MotionIntent,
    stop_event: asyncio.Event,
) -> None:
    """5Hz continuous input loop: keeps walking/driving/escaping smooth while VLM thinks."""
    url = f"ws://{settings.game_host}:{settings.game_port}/ws/control?token={settings.auth_token}"
    seq = 0

    while not stop_event.is_set():
        try:
            async with websockets.connect(url, ping_interval=5) as ws:
                logger.info("Connected 5Hz reflex control channel: %s:%d", settings.game_host, settings.game_port)
                while not stop_event.is_set():
                    seq += 1
                    if hud.state.paused:
                        await ws.send(ControlCommand(seq=seq, release_all=True).model_dump_json())
                        await ws.recv()
                        await asyncio.sleep(0.2)
                        continue

                    cmd = intent.build_heartbeat(seq)
                    await ws.send(cmd.model_dump_json())
                    await ws.recv()
                    await asyncio.sleep(0.20)
        except Exception as exc:
            logger.warning("Control channel disconnected (%s); retrying in 2s...", exc)
            await asyncio.sleep(2.0)


async def vlm_planner_task(
    settings: Settings,
    frame_buf: SharedFrameBuffer,
    hud: StreamHUD,
    novelty: NoveltyEngine,
    rl_policy: OnlineRLPolicy,
    brain: VisionBrain,
    speaker: NaturalSpeaker,
    intent: MotionIntent,
    stop_event: asyncio.Event,
) -> None:
    """Asynchronous VLM + RL planner updating MotionIntent continuously in parallel."""
    seq = 0
    while not stop_event.is_set():
        if hud.state.paused or frame_buf.jpeg_bytes is None:
            await asyncio.sleep(0.15)
            continue

        t0 = time.monotonic()
        jpeg = frame_buf.jpeg_bytes
        delta = novelty.compute_frame_delta(jpeg)
        v_state = rl_policy.observe(jpeg, location_type=novelty.last_location_type)
        reward = rl_policy.learn_from_outcome(v_state)
        seq += 1

        decision = await brain.decide(jpeg, novelty, rl_policy, v_state, seq)
        if decision is not None:
            episode_result = novelty.record(
                observation=decision.observation,
                proposed_objective=decision.objective,
                objective_status=decision.objective_status,
                outcome_reason=decision.outcome_reason,
                cmd=decision.command,
                speech=decision.speech,
                frame_delta=delta,
                blocked=decision.blocked,
                location_type=decision.location_type,
                physically_blocked=v_state.physically_blocked,
            )
            rl_policy.record_action(v_state, decision.command, location_type=decision.location_type)
            intent.update_from_decision(decision.command, decision.location_type, decision.threat)

            line_to_say = decision.speech
            if episode_result is not None:
                success, finished_obj, reason = episode_result
                ep_summary = rl_policy.complete_episode(success, finished_obj, reason)
                logger.info("RL Activity outcome: %s", ep_summary)
                if success:
                    line_to_say = f"Nice, nailed it—{reason}! Checking what to do next."
                else:
                    line_to_say = f"Ah, failed that objective: {reason}. Learning from it and switching plan."
            elif decision.threat:
                line_to_say = line_to_say or "Whoa, owner is coming after us—flooring it!"

            spoke = speaker.speak(line_to_say) if line_to_say else False
            hud.update_ai(
                novelty.current_objective,
                f"[{decision.location_type}|{decision.player_facing}] {decision.observation} (r={reward:+.2f})",
                line_to_say if spoke else "",
                intent.keys_hold,
            )
        else:
            act_name, cmd = rl_policy.select_rl_action(v_state, seq)
            rl_policy.record_action(v_state, cmd, location_type=novelty.last_location_type)
            intent.update_from_decision(cmd, novelty.last_location_type, threat=False)
            hud.update_ai(novelty.current_objective, f"RL fallback [{act_name}]", "", intent.keys_hold)

        elapsed = time.monotonic() - t0
        await asyncio.sleep(max(0.05, settings.decision_interval_sec - elapsed))


async def hud_render_task(
    hud: StreamHUD,
    novelty: NoveltyEngine,
    speaker: NaturalSpeaker,
    stop_event: asyncio.Event,
) -> None:
    """Keep the OBS preview window responsive at ~30 FPS."""
    hud.start()
    try:
        while not stop_event.is_set():
            actions = hud.pump_events()
            if actions["quit"]:
                stop_event.set()
                break
            if actions["toggle_pause"]:
                hud.state.paused = not hud.state.paused
                logger.info("AI control %s", "PAUSED" if hud.state.paused else "RESUMED")
            if actions["new_idea"]:
                novelty.force_new_objective()
                hud.update_ai(
                    novelty.current_objective,
                    "Picking new visible objective...",
                    "Alright, switching to a new objective based on what's in front of us!",
                    [],
                )
                speaker.speak("Alright, switching to a new objective based on what's in front of us!")
            if actions["toggle_mute"]:
                speaker.muted = not speaker.muted
                hud.state.muted = speaker.muted
            hud.render()
            await asyncio.sleep(1.0 / 30.0)
    finally:
        hud.close()


async def walk_road_loop(
    settings: Settings,
    frame_buf: SharedFrameBuffer,
    hud: StreamHUD,
    speaker: NaturalSpeaker,
    stop_event: asyncio.Event,
) -> None:
    """~12Hz On-Foot Road-Runner: SegFormer road mask + YOLO dodge + point-based RL."""
    vision = RoadVision(
        model_path=settings.yolo_model_path,
        seg_model_path=settings.seg_model_path,
        input_size=320,
    )
    agent = WalkRoadAgent()
    url = f"ws://{settings.game_host}:{settings.game_port}/ws/control?token={settings.auth_token}"
    seq = 0
    dt = 1.0 / 12.0

    try:
        while not stop_event.is_set():
            try:
                async with websockets.connect(url, ping_interval=5) as ws:
                    logger.info("WalkRoad connected to control channel: %s:%d", settings.game_host, settings.game_port)
                    while not stop_event.is_set():
                        t0 = time.monotonic()
                        seq += 1
                        if hud.state.paused or frame_buf.jpeg_bytes is None:
                            await ws.send(ControlCommand(seq=seq, release_all=True).model_dump_json())
                            await ws.recv()
                            await asyncio.sleep(0.15)
                            continue

                        perception = await asyncio.to_thread(vision.analyze, frame_buf.jpeg_bytes, True)
                        if perception is None:
                            await asyncio.sleep(dt)
                            continue

                        dec = agent.step(perception, seq)
                        if dec.event_speech:
                            speaker.speak(dec.event_speech)

                        hud_boxes = [
                            (b.label, b.conf, b.x1, b.y1, b.x2, b.y2, b.is_own_car)
                            for b in perception.boxes
                        ]
                        hud.update_ai(
                            f"[{dec.status}] Score: {dec.score:+.0f} (r={dec.last_reward:+.1f}) | Hdg: {dec.heading_deg:+.0f}° | {perception.inference_ms:.0f}ms",
                            dec.status,
                            dec.event_speech,
                            dec.command.keys_hold,
                            boxes=hud_boxes,
                            road_offset=perception.road_offset,
                            road_mask=perception.road_mask,
                            wall_mask=perception.wall_mask,
                            road_path_points=perception.road_path_points,
                            road_left_edge=perception.road_left_edge,
                            road_right_edge=perception.road_right_edge,
                            feet_on_road=perception.feet_on_road,
                        )
                        await ws.send(dec.command.model_dump_json())
                        await ws.recv()

                        elapsed = time.monotonic() - t0
                        await asyncio.sleep(max(0.01, dt - elapsed))
            except Exception as exc:
                logger.warning("WalkRoad control disconnected (%s); retrying in 2s...", exc)
                await asyncio.sleep(2.0)
    finally:
        agent.save()


async def fast_drive_loop(
    settings: Settings,
    frame_buf: SharedFrameBuffer,
    hud: StreamHUD,
    speaker: NaturalSpeaker,
    stop_event: asyncio.Event,
) -> None:
    """15Hz real-time YOLO11n + road lane + obstacle dodge + crash-reverse driver."""
    vision = RoadVision(model_path=settings.yolo_model_path, input_size=320)
    driver = FastDrivingAgent()
    url = f"ws://{settings.game_host}:{settings.game_port}/ws/control?token={settings.auth_token}"
    seq = 0
    dt = 1.0 / 15.0

    try:
        while not stop_event.is_set():
            try:
                async with websockets.connect(url, ping_interval=5) as ws:
                    logger.info("FastDrive connected to control channel: %s:%d", settings.game_host, settings.game_port)
                    while not stop_event.is_set():
                        t0 = time.monotonic()
                        seq += 1
                        if hud.state.paused or frame_buf.jpeg_bytes is None:
                            await ws.send(ControlCommand(seq=seq, release_all=True).model_dump_json())
                            await ws.recv()
                            await asyncio.sleep(0.15)
                            continue

                        perception = await asyncio.to_thread(vision.analyze, frame_buf.jpeg_bytes)
                        if perception is None:
                            await asyncio.sleep(dt)
                            continue

                        dec = driver.step(perception, seq, dt=dt)
                        if dec.event_speech:
                            speaker.speak(dec.event_speech)

                        hud_boxes = [
                            (b.label, b.conf, b.x1, b.y1, b.x2, b.y2, b.is_own_car)
                            for b in perception.boxes
                        ]
                        hud.update_ai(
                            f"Drive [{dec.mode}] | steer={dec.steer:+.2f} | {perception.inference_ms:.0f}ms | motion={perception.motion_score:.1f}",
                            dec.mode,
                            dec.event_speech,
                            dec.command.keys_hold,
                            boxes=hud_boxes,
                            road_offset=perception.road_offset,
                        )
                        await ws.send(dec.command.model_dump_json())
                        await ws.recv()

                        elapsed = time.monotonic() - t0
                        await asyncio.sleep(max(0.01, dt - elapsed))
            except Exception as exc:
                logger.warning("FastDrive control disconnected (%s); retrying in 2s...", exc)
                await asyncio.sleep(2.0)
    finally:
        driver.save()


async def run() -> None:
    settings = Settings()
    frame_buf = SharedFrameBuffer()
    hud = StreamHUD(width=settings.hud_width, height=settings.hud_height, show_hud=settings.show_hud)
    novelty = NoveltyEngine(window_size=settings.anti_repeat_window)
    speaker = NaturalSpeaker(
        backend=settings.tts_backend,
        model_path=settings.kokoro_model_path,
        voices_path=settings.kokoro_voices_path,
        voice=settings.tts_voice,
        speed=settings.tts_speed,
        output_device=settings.tts_output_device,
    )
    stop_event = asyncio.Event()

    tasks = [
        asyncio.create_task(video_receiver_task(settings, frame_buf, hud, stop_event)),
        asyncio.create_task(audio_receiver_task(settings, stop_event)),
        asyncio.create_task(hud_render_task(hud, novelty, speaker, stop_event)),
    ]

    rl_policy: Optional[OnlineRLPolicy] = None
    brain: Optional[VisionBrain] = None
    if settings.agent_mode == "walk_road":
        tasks.append(asyncio.create_task(walk_road_loop(settings, frame_buf, hud, speaker, stop_event)))
    elif settings.agent_mode == "drive":
        tasks.append(asyncio.create_task(fast_drive_loop(settings, frame_buf, hud, speaker, stop_event)))
    else:
        intent = MotionIntent()
        rl_policy = OnlineRLPolicy()
        brain = VisionBrain(
            ollama_url=settings.ollama_url,
            model=settings.vision_model,
            persona=settings.stream_persona,
            vision_max_width=settings.vision_max_width,
            num_ctx=settings.ollama_num_ctx,
            temperature=settings.temperature,
            mouse_sensitivity_mult=settings.mouse_sensitivity_mult,
        )
        tasks.append(asyncio.create_task(reflex_control_task(settings, hud, intent, stop_event)))
        tasks.append(
            asyncio.create_task(
                vlm_planner_task(settings, frame_buf, hud, novelty, rl_policy, brain, speaker, intent, stop_event)
            )
        )

    try:
        await asyncio.gather(*tasks)
    finally:
        stop_event.set()
        if rl_policy is not None:
            rl_policy.save()
        speaker.close()
        if brain is not None:
            await brain.close()


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
