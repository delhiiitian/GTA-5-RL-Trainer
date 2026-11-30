"""Fast 15Hz GTA 5 road-following, obstacle-dodging, and crash-reverse controller with Online RL."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from compute_brain.road_vision import DrivingPerception
from shared.protocol import ControlCommand


@dataclass
class DriverDecision:
    """Output of one 15Hz driving control tick."""

    mode: str  # CRUISE | DODGE | BRAKE | REVERSE
    steer: float  # -1.0 (left) .. +1.0 (right)
    command: ControlCommand
    event_speech: str = ""


class FastDrivingAgent:
    """Proportional PWM keyboard steering + obstacle dodge + automatic crash-reverse RL."""

    def __init__(self, rl_save_path: str = "memory/drive_rl.json") -> None:
        self.rl_path = Path(rl_save_path)
        self.reverse_q: dict[str, float] = {"reverse_left": 0.0, "reverse_right": 0.0}
        self.stats: dict[str, int] = {"dodges": 0, "crashes_recovered": 0}

        self._steer_ema: float = 0.0
        self._pwm_phase: float = 0.0
        self._mode: str = "CRUISE"
        self._reverse_until: float = 0.0
        self._reverse_action: str = "reverse_left"
        self._stuck_since: Optional[float] = None
        self._last_speech_at: float = 0.0
        self._last_mode_spoken: str = ""
        self._rng = random.Random()
        self._load()

    def _load(self) -> None:
        if not self.rl_path.exists():
            return
        try:
            data = json.loads(self.rl_path.read_text(encoding="utf-8"))
            self.reverse_q.update(data.get("reverse_q", {}))
            self.stats.update(data.get("stats", {}))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.rl_path.parent.mkdir(parents=True, exist_ok=True)
            self.rl_path.write_text(
                json.dumps({"reverse_q": self.reverse_q, "stats": self.stats}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _pick_reverse_dir(self, left_hazard: float, right_hazard: float) -> str:
        # Prefer reversing toward the less-blocked side, weighted by learned crash-recovery Q-values.
        q_l = self.reverse_q.get("reverse_left", 0.0) - left_hazard * 0.5
        q_r = self.reverse_q.get("reverse_right", 0.0) - right_hazard * 0.5
        if abs(q_l - q_r) < 0.08:
            return self._rng.choice(["reverse_left", "reverse_right"])
        return "reverse_left" if q_l >= q_r else "reverse_right"

    def _maybe_speak(self, mode: str, closest_label: str) -> str:
        now = time.monotonic()
        if (now - self._last_speech_at) < 8.5:
            return ""
        if mode == "REVERSE" and self._last_mode_spoken != "REVERSE":
            self._last_speech_at = now
            self._last_mode_spoken = "REVERSE"
            return self._rng.choice(
                [
                    "Whoa, clipped something—throwing it in reverse to back out cleanly.",
                    "Blocked up front, backing up to swing around this.",
                ]
            )
        if mode == "DODGE" and closest_label and self._last_mode_spoken != f"DODGE:{closest_label}":
            self._last_speech_at = now
            self._last_mode_spoken = f"DODGE:{closest_label}"
            return f"Spotted a {closest_label} ahead, steering around it!"
        if mode == "CRUISE" and self._last_mode_spoken == "":
            self._last_speech_at = now
            self._last_mode_spoken = "CRUISE"
            return "Alright, on the road now—keeping in the lane and watching for traffic."
        return ""

    def step(self, p: DrivingPerception, seq: int, dt: float = 0.066) -> DriverDecision:
        """Compute smooth continuous steering, braking, and crash-reverse commands."""
        now = time.monotonic()

        # 1. Active crash-reverse recovery phase
        if now < self._reverse_until:
            steer_key = "a" if self._reverse_action == "reverse_left" else "d"
            cmd = ControlCommand(seq=seq, keys_hold=["s", steer_key], duration_sec=0.35)
            return DriverDecision(mode="REVERSE", steer=-0.8 if steer_key == "a" else 0.8, command=cmd)

        if self._mode == "REVERSE":
            # Evaluate whether reversing freed us (reward RL reverse choice).
            reward = 0.8 if p.motion_score >= 4.0 else -0.6
            old_q = self.reverse_q.get(self._reverse_action, 0.0)
            self.reverse_q[self._reverse_action] = round(old_q + 0.35 * (reward - old_q), 4)
            self.stats["crashes_recovered"] = self.stats.get("crashes_recovered", 0) + 1
            self.save()
            self._mode = "CRUISE"
            self._stuck_since = None

        # 2. Detect collision/stall while trying to drive forward
        if p.motion_score < 2.2:
            if self._stuck_since is None:
                self._stuck_since = now
            elif (now - self._stuck_since) >= 1.15:
                self._mode = "REVERSE"
                self._reverse_action = self._pick_reverse_dir(p.left_hazard, p.right_hazard)
                self._reverse_until = now + 1.25
                self._stuck_since = None
                steer_key = "a" if self._reverse_action == "reverse_left" else "d"
                cmd = ControlCommand(seq=seq, keys_hold=["s", steer_key], duration_sec=0.4)
                return DriverDecision(
                    mode="REVERSE",
                    steer=-0.8 if steer_key == "a" else 0.8,
                    command=cmd,
                    event_speech=self._maybe_speak("REVERSE", ""),
                )
        else:
            self._stuck_since = None

        # 3. Combine road lane tracking + real-time YOLO obstacle dodge
        road_term = p.road_offset * (0.75 if p.road_confidence > 0.25 else 0.25)
        raw_steer = road_term + p.dodge_bias * 0.95
        raw_steer = max(-1.0, min(1.0, raw_steer))
        self._steer_ema = 0.60 * self._steer_ema + 0.40 * raw_steer

        # 4. Choose throttle & mode
        keys: list[str]
        if p.front_danger >= 0.82:
            mode = "BRAKE"
            keys = ["s"]
        elif p.front_danger >= 0.42:
            mode = "DODGE"
            if self._mode != "DODGE":
                self.stats["dodges"] = self.stats.get("dodges", 0) + 1
            keys = ["w"] if p.front_danger < 0.65 else []
        else:
            mode = "CRUISE"
            keys = ["w"]
        self._mode = mode

        # 5. PWM duty-cycle keyboard steering so gentle corrections don't spin the car
        self._pwm_phase = (self._pwm_phase + dt * 4.2) % 1.0  # ~4.2 Hz PWM cycle
        steer_mag = abs(self._steer_ema)
        if steer_mag >= 0.14 and self._pwm_phase < min(0.92, steer_mag * 1.05):
            keys.append("a" if self._steer_ema < 0 else "d")

        speech = self._maybe_speak(mode, p.closest_label)
        cmd = ControlCommand(seq=seq, keys_hold=keys, duration_sec=0.35)
        return DriverDecision(mode=mode, steer=self._steer_ema, command=cmd, event_speech=speech)
