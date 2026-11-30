"""Activity-based objective tracker and episodic memory (no arbitrary time cutoffs)."""

from __future__ import annotations

import io
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from compute_brain.tts_speaker import is_similar_speech
from shared.protocol import ControlCommand

INITIAL_OBJECTIVE_PROMPT = "Inspect the current view and choose one concrete, visible objective right here."


@dataclass
class EpisodicEntry:
    """Single step stored in rolling short-term memory."""

    timestamp: float
    objective: str
    observation: str
    action_sig: str
    speech: str
    frame_delta: float
    blocked: bool = False
    location_type: str = "unknown"


class NoveltyEngine:
    """Tracks the active scene-grounded objective until it completes or fails."""

    def __init__(self, window_size: int = 12, max_stall_steps: int = 8) -> None:
        self.history: deque[EpisodicEntry] = deque(maxlen=window_size)
        self.recent_objectives: deque[str] = deque(maxlen=6)
        self.recent_speeches: deque[str] = deque(maxlen=10)
        self.max_stall_steps = max_stall_steps

        self.current_objective: str = INITIAL_OBJECTIVE_PROMPT
        self.has_locked_objective: bool = False
        self.objective_steps: int = 0
        self.objective_started_at: float = time.monotonic()
        self.last_location_type: str = "unknown"
        self._thumb_history: deque[np.ndarray] = deque(maxlen=4)
        self._stall_streak: int = 0

    @staticmethod
    def _center_crop_thumb(jpeg_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
        w, h = img.size
        crop = img.crop((int(w * 0.16), int(h * 0.14), int(w * 0.84), int(h * 0.80)))
        thumb = crop.resize((32, 18), Image.Resampling.BILINEAR)
        return np.asarray(thumb, dtype=np.float32)

    def compute_frame_delta(self, jpeg_bytes: bytes) -> float:
        arr = self._center_crop_thumb(jpeg_bytes)
        if not self._thumb_history:
            self._thumb_history.append(arr)
            return 25.0
        prev_delta = float(np.mean(np.abs(arr - self._thumb_history[-1])))
        anchor_delta = float(np.mean(np.abs(arr - self._thumb_history[0])))
        self._thumb_history.append(arr)
        return min(prev_delta, anchor_delta) if len(self._thumb_history) >= 3 else prev_delta

    @staticmethod
    def action_signature(cmd: ControlCommand) -> str:
        keys = "+".join(sorted(cmd.keys_hold)) if cmd.keys_hold else "idle"
        taps = "+".join(cmd.keys_tap) if cmd.keys_tap else ""
        turn = "turnL" if cmd.mouse_dx < -100 else ("turnR" if cmd.mouse_dx > 100 else "straight")
        return f"{keys}|{taps}|{turn}"

    def force_new_objective(self) -> None:
        """Clear the locked objective so the VLM picks a fresh visible activity on the next frame."""
        if self.has_locked_objective and self.current_objective != INITIAL_OBJECTIVE_PROMPT:
            self.recent_objectives.append(self.current_objective)
        self.current_objective = INITIAL_OBJECTIVE_PROMPT
        self.has_locked_objective = False
        self.objective_steps = 0
        self.objective_started_at = time.monotonic()
        self._stall_streak = 0

    def record(
        self,
        observation: str,
        proposed_objective: str,
        objective_status: str,
        outcome_reason: str,
        cmd: ControlCommand,
        speech: str,
        frame_delta: float,
        blocked: bool = False,
        location_type: str = "unknown",
        physically_blocked: bool = False,
    ) -> Optional[tuple[bool, str, str]]:
        """Update active activity objective; returns (success, objective, reason) on completion or failure."""
        prev_loc = self.last_location_type
        self.last_location_type = location_type

        if not self.has_locked_objective and proposed_objective.strip():
            self.current_objective = proposed_objective.strip()
            self.has_locked_objective = True
            self.objective_steps = 0
            self.objective_started_at = time.monotonic()

        self.objective_steps += 1
        sig = self.action_signature(cmd)
        self.history.append(
            EpisodicEntry(
                timestamp=time.monotonic(),
                objective=self.current_objective,
                observation=observation,
                action_sig=sig,
                speech=speech,
                frame_delta=frame_delta,
                blocked=blocked,
                location_type=location_type,
            )
        )
        if speech:
            self.recent_speeches.append(speech)

        # Track genuine physical stall (only when trying to move yet going nowhere).
        trying_to_move = bool(cmd.keys_hold) and "s" not in cmd.keys_hold
        if (trying_to_move and frame_delta < 4.5) or blocked or physically_blocked:
            self._stall_streak += 1
        else:
            self._stall_streak = 0

        # Auto-detect undeniable car-entry completion if objective was getting into a vehicle.
        obj_l = self.current_objective.lower()
        entered_car = prev_loc != "in_vehicle" and location_type == "in_vehicle"
        if entered_car and any(k in obj_l for k in ("car", "vehicle", "truck", "get in", "enter")):
            finished = self.current_objective
            self.force_new_objective()
            return (True, finished, "entered the target vehicle")

        if objective_status == "completed" and self.has_locked_objective:
            finished = self.current_objective
            self.force_new_objective()
            return (True, finished, outcome_reason or "objective completed")

        if objective_status == "failed" and self.has_locked_objective:
            failed = self.current_objective
            self.force_new_objective()
            return (False, failed, outcome_reason or "failed activity condition")

        if self._stall_streak >= self.max_stall_steps and self.has_locked_objective:
            failed = self.current_objective
            self.force_new_objective()
            return (False, failed, f"stalled without progress for {self.max_stall_steps} steps in {location_type}")

        return None

    def is_repetitive_speech(self, candidate: str) -> bool:
        return is_similar_speech(candidate, self.recent_speeches, threshold=0.58)

    def build_prompt_context(self) -> dict[str, object]:
        action_counts = Counter(e.action_sig for e in self.history)
        overused = [sig for sig, count in action_counts.items() if count >= 4]
        recent_lines = [
            f"- [{e.location_type}] Saw: {e.observation} | Did: {e.action_sig} (delta={e.frame_delta:.1f})"
            for e in list(self.history)[-5:]
        ]
        return {
            "has_locked_objective": self.has_locked_objective,
            "current_objective": self.current_objective,
            "objective_steps": self.objective_steps,
            "objective_age_sec": round(time.monotonic() - self.objective_started_at, 1),
            "recent_objectives": list(self.recent_objectives)[-4:],
            "recent_memory": "\n".join(recent_lines) if recent_lines else "Just started.",
            "avoid_repeating_actions": overused,
            "recent_spoken_lines": list(self.recent_speeches)[-5:],
            "stall_warning": self._stall_streak >= 2,
        }
