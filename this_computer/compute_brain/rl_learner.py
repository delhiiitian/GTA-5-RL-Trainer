"""Activity-based Reinforcement Learning: learns from objective completions & failures."""

from __future__ import annotations

import io
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from shared.protocol import ControlCommand

RL_ACTIONS: dict[str, dict[str, object]] = {
    "walk_forward": {"keys_hold": ["w"], "keys_tap": [], "mouse_dx": 0, "duration": 1.2},
    "sprint_forward": {"keys_hold": ["w", "shift"], "keys_tap": [], "mouse_dx": 0, "duration": 1.2},
    "veer_left": {"keys_hold": ["w"], "keys_tap": [], "mouse_dx": -160, "duration": 1.1},
    "veer_right": {"keys_hold": ["w"], "keys_tap": [], "mouse_dx": 160, "duration": 1.1},
    "turn_left_60": {"keys_hold": [], "keys_tap": [], "mouse_dx": -450, "duration": 0.7},
    "turn_right_60": {"keys_hold": [], "keys_tap": [], "mouse_dx": 450, "duration": 0.7},
    "drive_forward": {"keys_hold": ["w"], "keys_tap": [], "mouse_dx": 0, "duration": 1.2},
    "drive_brake": {"keys_hold": ["s"], "keys_tap": [], "mouse_dx": 0, "duration": 0.8},
    "enter_exit_car": {"keys_hold": [], "keys_tap": ["f"], "mouse_dx": 0, "duration": 1.0},
}


@dataclass
class VisualState:
    """Visual motion & blockage summary for the current frame."""

    state_key: str
    frame_delta: float
    anchor_delta: float
    physically_blocked: bool


class OnlineRLPolicy:
    """Activity-outcome Q-learner that trains on objective wins (+3.0) and failures (-2.0)."""

    def __init__(
        self,
        save_path: str = "memory/rl_policy.json",
        alpha: float = 0.35,
        gamma: float = 0.88,
        ucb_c: float = 0.75,
    ) -> None:
        self.save_path = Path(save_path)
        self.alpha = alpha
        self.gamma = gamma
        self.ucb_c = ucb_c
        self.q_table: dict[str, dict[str, float]] = {}
        self.visits: dict[str, dict[str, int]] = {}
        self.episode_stats: dict[str, int] = {"wins": 0, "failures": 0}
        self.learned_lessons: deque[str] = deque(maxlen=8)
        self.total_steps: int = 0

        self._recent_thumbs: deque[np.ndarray] = deque(maxlen=4)
        self._episode_trajectory: list[tuple[str, str]] = []
        self._recent_step_lessons: deque[str] = deque(maxlen=4)
        self._last_state: Optional[VisualState] = None
        self._last_action_name: Optional[str] = None
        self._last_reward: float = 0.0
        self._rng = random.Random()
        self._load()

    def _load(self) -> None:
        if not self.save_path.exists():
            return
        try:
            data = json.loads(self.save_path.read_text(encoding="utf-8"))
            self.q_table = data.get("q_table", {})
            self.visits = data.get("visits", {})
            self.total_steps = int(data.get("total_steps", 0))
            self.episode_stats = data.get("episode_stats", {"wins": 0, "failures": 0})
            for item in data.get("learned_lessons", [])[-8:]:
                self.learned_lessons.append(str(item))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "total_steps": self.total_steps,
                "episode_stats": self.episode_stats,
                "learned_lessons": list(self.learned_lessons),
                "q_table": self.q_table,
                "visits": self.visits,
            }
            self.save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def observe(self, jpeg_bytes: bytes, location_type: str = "unknown") -> VisualState:
        """Compute center-frame displacement to detect genuine movement vs physical collision."""
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
        w, h = img.size
        band = img.crop((int(w * 0.16), int(h * 0.20), int(w * 0.84), int(h * 0.78)))
        thumb = np.asarray(band.resize((24, 14), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)

        if not self._recent_thumbs:
            frame_delta = 25.0
            anchor_delta = 25.0
        else:
            frame_delta = float(np.mean(np.abs(thumb - self._recent_thumbs[-1])))
            anchor_delta = float(np.mean(np.abs(thumb - self._recent_thumbs[0])))

        self._recent_thumbs.append(thumb)
        tried_forward = self._last_action_name in ("walk_forward", "sprint_forward", "veer_left", "veer_right", "drive_forward")
        phys_blocked = tried_forward and frame_delta < 4.5 and (len(self._recent_thumbs) < 3 or anchor_delta < 5.0)

        motion_tag = "blocked" if phys_blocked else ("moving" if frame_delta >= 5.5 else "steady")
        state_key = f"{location_type}|{motion_tag}"
        return VisualState(
            state_key=state_key,
            frame_delta=frame_delta,
            anchor_delta=anchor_delta,
            physically_blocked=phys_blocked,
        )

    @staticmethod
    def categorize_command(cmd: ControlCommand, location_type: str = "unknown") -> str:
        if "f" in cmd.keys_tap:
            return "enter_exit_car"
        if location_type == "in_vehicle":
            if "s" in cmd.keys_hold or "space" in cmd.keys_hold:
                return "drive_brake"
            return "drive_forward"
        if "w" in cmd.keys_hold:
            if cmd.mouse_dx < -80:
                return "veer_left"
            if cmd.mouse_dx > 80:
                return "veer_right"
            if "shift" in cmd.keys_hold:
                return "sprint_forward"
            return "walk_forward"
        if cmd.mouse_dx < -80:
            return "turn_left_60"
        if cmd.mouse_dx > 80:
            return "turn_right_60"
        return "walk_forward"

    def _update_q(self, state_key: str, action_name: str, reward: float) -> None:
        q_row = self.q_table.setdefault(state_key, {})
        v_row = self.visits.setdefault(state_key, {})
        old_q = q_row.get(action_name, 0.0)
        q_row[action_name] = round(old_q + self.alpha * (reward - old_q), 4)
        v_row[action_name] = v_row.get(action_name, 0) + 1

    def learn_from_outcome(self, new_state: VisualState, vlm_reported_blocked: bool = False) -> float:
        """Assign immediate step reward based on deliberate movement vs blockage."""
        if self._last_state is None or self._last_action_name is None:
            return 0.0

        prev = self._last_state
        act = self._last_action_name

        if vlm_reported_blocked or new_state.physically_blocked:
            reward = -0.65
        elif act in ("turn_left_60", "turn_right_60"):
            reward = 0.35 if new_state.frame_delta >= 7.0 else -0.25
        elif act in ("enter_exit_car", "drive_brake"):
            reward = 0.1
        elif new_state.frame_delta >= 6.0:
            reward = 0.45
        else:
            reward = -0.15

        self._update_q(prev.state_key, act, reward)
        self.total_steps += 1
        self._last_reward = round(reward, 3)

        lesson = f"[{prev.state_key}] {act} -> r={reward:+.2f} (delta={new_state.frame_delta:.1f})"
        self._recent_step_lessons.append(lesson)
        if self.total_steps % 5 == 0:
            self.save()
        return self._last_reward

    def complete_episode(self, success: bool, objective: str, reason: str = "") -> str:
        """Backpropagate terminal activity reward (+3.0 win / -2.0 failure) across the episode."""
        terminal_return = 3.0 if success else -2.0
        discount = 1.0
        for s_key, act_name in reversed(self._episode_trajectory[-20:]):
            self._update_q(s_key, act_name, terminal_return * discount)
            discount *= self.gamma
        self._episode_trajectory.clear()

        if success:
            self.episode_stats["wins"] = self.episode_stats.get("wins", 0) + 1
            summary = f"WIN (+3.0): '{objective[:48]}' ({reason})"
        else:
            self.episode_stats["failures"] = self.episode_stats.get("failures", 0) + 1
            summary = f"FAIL (-2.0): '{objective[:44]}' -> {reason}"
        self.learned_lessons.append(summary)
        self.save()
        return summary

    def record_action(self, state: VisualState, cmd: ControlCommand, location_type: str = "unknown") -> None:
        act_name = self.categorize_command(cmd, location_type=location_type)
        self._last_state = state
        self._last_action_name = act_name
        self._episode_trajectory.append((state.state_key, act_name))

    def select_rl_action(self, state: VisualState, seq: int) -> tuple[str, ControlCommand]:
        """Fallback UCB1 step used only when Ollama VLM fails to respond."""
        q_row = self.q_table.get(state.state_key, {})
        v_row = self.visits.get(state.state_key, {})
        total_v = sum(v_row.values()) + 1

        if state.state_key.startswith("in_vehicle"):
            candidates = ["drive_forward", "drive_brake"]
        elif state.physically_blocked:
            candidates = ["turn_left_60", "turn_right_60"]
        else:
            candidates = ["walk_forward", "veer_left", "veer_right", "turn_left_60", "turn_right_60"]

        best_act = candidates[0]
        best_score = -1e9
        for act in candidates:
            n = v_row.get(act, 0)
            q = q_row.get(act, 0.0)
            bonus = self.ucb_c * math.sqrt(math.log(total_v + 1) / (n + 0.5))
            score = q + bonus + self._rng.uniform(0.0, 0.05)
            if score > best_score:
                best_score = score
                best_act = act

        spec = RL_ACTIONS[best_act]
        cmd = ControlCommand(
            seq=seq,
            keys_hold=list(spec["keys_hold"]),  # type: ignore[arg-type]
            keys_tap=list(spec["keys_tap"]),  # type: ignore[arg-type]
            mouse_dx=int(spec["mouse_dx"]),  # type: ignore[arg-type]
            mouse_dy=0,
            duration_sec=float(spec["duration"]),  # type: ignore[arg-type]
        )
        return best_act, cmd

    @staticmethod
    def sanitize_on_foot(cmd: ControlCommand, location_type: str) -> ControlCommand:
        """Prevent accidental A/D strafe circling when walking forward with mouse steering."""
        if location_type != "in_vehicle" and "w" in cmd.keys_hold and abs(cmd.mouse_dx) > 80:
            cleaned = [k for k in cmd.keys_hold if k not in ("a", "d")]
            return cmd.model_copy(update={"keys_hold": cleaned})
        return cmd

    def build_rl_context(self, state: VisualState) -> str:
        q_row = self.q_table.get(state.state_key, {})
        ranked = sorted(q_row.items(), key=lambda kv: kv[1], reverse=True)
        good = [f"{k} ({v:+.2f})" for k, v in ranked if v > 0.1][:3]
        bad = [f"{k} ({v:+.2f})" for k, v in ranked if v < -0.15][:3]
        ep_notes = "\n".join(list(self.learned_lessons)[-4:]) if self.learned_lessons else "No completed/failed activities yet."

        return (
            f"RL State=[{state.state_key}] | MotionDelta={state.frame_delta:.1f} | "
            f"Blocked={state.physically_blocked} | LastStepReward={self._last_reward:+.2f} | "
            f"Record=Wins:{self.episode_stats.get('wins',0)} / Fails:{self.episode_stats.get('failures',0)}\n"
            f"Learned Q-values here: Good={good or ['none yet']} | Bad={bad or ['none yet']}\n"
            f"Past Activity Outcomes (learn from wins & failures!):\n{ep_notes}"
        )
