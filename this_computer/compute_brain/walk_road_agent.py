"""On-foot Road-Runner RL Agent: sprints with Shift, clears corners laterally, keeps forward heading."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from compute_brain.road_vision import DrivingPerception
from shared.protocol import ControlCommand

# ~600 px ≈ 90 deg, ~1200 px ≈ 180 deg. Keep +/-95 deg cone for normal navigation so we never U-turn 180°.
MAX_YAW_OFFSET_PX = 900
PX_PER_DEG = 1200.0 / 180.0

WALK_ACTIONS: dict[str, dict[str, object]] = {
    "run_straight": {"keys_hold": ["w", "shift"], "keys_tap": [], "mouse_dx": 0},
    "steer_left_gentle": {"keys_hold": ["w", "shift"], "keys_tap": [], "mouse_dx": -55},
    "steer_right_gentle": {"keys_hold": ["w", "shift"], "keys_tap": [], "mouse_dx": 55},
    "steer_left_med": {"keys_hold": ["w", "shift"], "keys_tap": [], "mouse_dx": -145},
    "steer_right_med": {"keys_hold": ["w", "shift"], "keys_tap": [], "mouse_dx": 145},
    "sidestep_left": {"keys_hold": ["a", "shift"], "keys_tap": [], "mouse_dx": -120},
    "sidestep_right": {"keys_hold": ["d", "shift"], "keys_tap": [], "mouse_dx": 120},
    "jump_curb": {"keys_hold": ["w", "shift"], "keys_tap": ["space"], "mouse_dx": 0},
}


@dataclass
class WalkDecision:
    """Output of one ~12Hz on-foot road-runner step."""

    status: str  # ON_ROAD | OFF_ROAD | DODGE | JUMP | BYPASS | SEEK_ROAD
    score: float
    last_reward: float
    heading_deg: float
    command: ControlCommand
    event_speech: str = ""


class WalkRoadAgent:
    """Heading-locked RL runner: earns points on road, sidesteps corners toward open space."""

    def __init__(self, rl_save_path: str = "memory/walk_road_rl.json") -> None:
        self.rl_path = Path(rl_save_path)
        self.q_table: dict[str, dict[str, float]] = {}
        self.visits: dict[str, dict[str, int]] = {}
        self.score: float = 0.0
        self.total_steps: int = 0
        self.on_road_steps: int = 0
        self.off_road_steps: int = 0

        self._last_state: Optional[str] = None
        self._last_action: Optional[str] = None
        self._last_reward: float = 0.0
        self._last_dx: int = 0
        self._steer_ema: float = 0.0
        self._yaw_px: float = 0.0
        self._stuck_since: Optional[float] = None
        self._off_road_streak: int = 0
        self._tried_jump_at: float = 0.0
        self._bypass_until: float = 0.0
        self._bypass_turn_until: float = 0.0
        self._bypass_dir: int = -1
        self._seek_dir: int = -1
        self._last_speech_at: float = 0.0
        self._last_spoken_tag: str = ""
        self._npc_mode: str = ""  # "" | "APPROACH" | "HIT"
        self._npc_target_hits: int = 0
        self._npc_hits_done: int = 0
        self._npc_last_hit_at: float = 0.0
        self._npc_started_at: float = 0.0
        self._npc_last_seen_at: float = 0.0
        self._npc_cooldown_until: float = 0.0
        self._rng = random.Random()
        self._load()

    def _load(self) -> None:
        if not self.rl_path.exists():
            return
        try:
            data = json.loads(self.rl_path.read_text(encoding="utf-8"))
            self.q_table = data.get("q_table", {})
            self.visits = data.get("visits", {})
            self.total_steps = int(data.get("total_steps", 0))
            self.on_road_steps = int(data.get("on_road_steps", 0))
            self.off_road_steps = int(data.get("off_road_steps", 0))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.rl_path.parent.mkdir(parents=True, exist_ok=True)
            self.rl_path.write_text(
                json.dumps(
                    {
                        "score": round(self.score, 1),
                        "total_steps": self.total_steps,
                        "on_road_steps": self.on_road_steps,
                        "off_road_steps": self.off_road_steps,
                        "q_table": self.q_table,
                        "visits": self.visits,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    @property
    def heading_deg(self) -> float:
        return round(self._yaw_px / PX_PER_DEG, 1)

    def _clamp_dx_to_heading(self, desired_dx: int) -> int:
        if desired_dx == 0:
            return 0
        next_yaw = self._yaw_px + desired_dx
        if next_yaw > MAX_YAW_OFFSET_PX:
            return max(0, int(round(MAX_YAW_OFFSET_PX - self._yaw_px)))
        if next_yaw < -MAX_YAW_OFFSET_PX:
            return min(0, int(round(-MAX_YAW_OFFSET_PX - self._yaw_px)))
        return desired_dx

    def _heading_return_dx(self, strength: float = 0.16) -> int:
        if abs(self._yaw_px) < 40:
            return 0
        return int(round(-self._yaw_px * strength))

    @staticmethod
    def _state_key(p: DrivingPerception) -> str:
        loc = "ON_ROAD" if p.feet_on_road else "OFF_ROAD"
        if p.road_confidence < 0.06:
            r_dir = "NO_ROAD"
        elif p.road_offset < -0.18:
            r_dir = "ROAD_L"
        elif p.road_offset > 0.18:
            r_dir = "ROAD_R"
        else:
            r_dir = "ROAD_C"
        haz = "CAR_FRONT" if p.front_danger >= 0.48 else "CLEAR"
        return f"{loc}|{r_dir}|{haz}"

    def _compute_reward(self, p: DrivingPerception) -> float:
        if p.feet_on_road:
            self.on_road_steps += 1
            return 1.0 if p.motion_score >= 1.6 else -0.5
        self.off_road_steps += 1
        return -2.0

    def _update_q(self, state_key: str, action_name: str, reward: float) -> None:
        q_row = self.q_table.setdefault(state_key, {})
        v_row = self.visits.setdefault(state_key, {})
        old_q = q_row.get(action_name, 0.0)
        q_row[action_name] = round(old_q + 0.30 * (reward - old_q), 4)
        v_row[action_name] = v_row.get(action_name, 0) + 1
        self.total_steps += 1
        self.score = round(self.score + reward, 1)
        if self.total_steps % 10 == 0:
            self.save()

    def _pick_open_bypass_dir(self, p: DrivingPerception) -> int:
        """Choose the open side (avoiding walls on right/left) using SegFormer wall/walkable scores."""
        if abs(p.left_open_score - p.right_open_score) >= 0.08:
            return -1 if p.left_open_score > p.right_open_score else 1
        if p.road_confidence >= 0.08 and abs(p.road_offset) > 0.12:
            return -1 if p.road_offset < 0 else 1
        return -self._bypass_dir

    def _start_bypass(self, p: DrivingPerception, now: float) -> None:
        self._bypass_dir = self._pick_open_bypass_dir(p)
        self._bypass_turn_until = now + 0.45
        self._bypass_until = now + 2.1
        self._off_road_streak = 0
        self._stuck_since = None

    @staticmethod
    def _find_target_person(p: DrivingPerception):
        """Return the closest/largest detected pedestrian (excluding our own player)."""
        people = [b for b in p.boxes if (not b.is_own_car) and b.label == "person" and b.conf >= 0.35 and b.height >= 0.07]
        if not people:
            return None
        return max(people, key=lambda b: b.height * b.width)

    def _handle_npc_engagement(self, p: DrivingPerception, now: float) -> Optional[tuple[str, ControlCommand, str]]:
        """Engage any nearby detected person, face toward them, and hit 5-10 times with 'r' or left click."""
        target = self._find_target_person(p)

        if self._npc_mode == "":
            if target is None or now < self._npc_cooldown_until or p.front_danger >= 0.75:
                return None
            # Engage immediately when a person is nearby (height >= 0.14 or y2 >= 0.62), or 50% chance when spotted farther.
            nearby = target.height >= 0.14 or target.y2 >= 0.62
            if not nearby and self._rng.random() > 0.50:
                self._npc_cooldown_until = now + 2.0
                return None
            self._npc_mode = "APPROACH"
            self._npc_target_hits = self._rng.randint(5, 10)
            self._npc_hits_done = 0
            self._npc_started_at = now
            self._npc_last_seen_at = now

        if target is not None:
            self._npc_last_seen_at = now

        if (
            self._npc_hits_done >= self._npc_target_hits
            or (now - self._npc_last_seen_at) > 2.2
            or (now - self._npc_started_at) > 12.0
        ):
            self._npc_mode = ""
            self._npc_cooldown_until = now + 6.0
            return None

        if target is None:
            return "walk_straight", ControlCommand(seq=0, keys_hold=["w"], mouse_dx=0, duration_sec=0.35), "APPROACH_NPC"

        # Rotate camera continuously toward the person's center so character faces them directly.
        dx = max(-260, min(260, int(round((target.x_center - 0.50) * 320))))
        facing_them = abs(target.x_center - 0.50) <= 0.24
        close_enough = target.height >= 0.16 or target.y2 >= 0.65

        if self._npc_mode == "APPROACH":
            if close_enough and facing_them:
                self._npc_mode = "HIT"
            else:
                return "run_straight", ControlCommand(seq=0, keys_hold=["w", "shift"], mouse_dx=dx, duration_sec=0.35), "APPROACH_NPC"

        # HIT phase: stay facing them (no shift so melee punches register reliably!), walk forward if slightly far.
        keys_tap: list[str] = []
        mouse_click: Optional[str] = None
        if facing_them and (now - self._npc_last_hit_at) >= 0.26:
            self._npc_last_hit_at = now
            self._npc_hits_done += 1
            if self._rng.random() < 0.5:
                keys_tap = ["r"]
            else:
                mouse_click = "left"

        hold = ["w"] if not close_enough else []
        cmd = ControlCommand(
            seq=0,
            keys_hold=hold,
            keys_tap=keys_tap,
            mouse_dx=dx,
            mouse_click=mouse_click,  # type: ignore[arg-type]
            duration_sec=0.35,
        )
        return "hit_npc", cmd, f"HIT_NPC {self._npc_hits_done}/{self._npc_target_hits}"

    def _select_guided_action(self, state_key: str, p: DrivingPerception, now: float) -> tuple[str, ControlCommand, str]:
        """Run with Shift, engage nearby people randomly (5-10 hits), and bypass walls."""
        npc_step = self._handle_npc_engagement(p, now)
        if npc_step is not None:
            return npc_step

        if p.feet_on_road:
            self._off_road_streak = 0
        else:
            self._off_road_streak += 1

        # 0. Active lateral corner-bypass maneuver (never blocked by yaw clamp!)
        if now < self._bypass_until:
            strafe_key = "a" if self._bypass_dir < 0 else "d"
            act = "sidestep_left" if self._bypass_dir < 0 else "sidestep_right"
            if p.feet_on_road and p.front_wall_ratio < 0.20 and p.motion_score >= 2.2 and now > self._bypass_turn_until + 0.3:
                self._bypass_until = 0.0
            elif now < self._bypass_turn_until:
                # Sidestep laterally + rotate camera toward the open side to clear the wall
                return act, ControlCommand(seq=0, keys_hold=[strafe_key, "shift"], mouse_dx=150 * self._bypass_dir, duration_sec=0.35), "BYPASS"
            else:
                # Run diagonally forward-open (W + A/D + Shift) to move completely clear of the corner
                return act, ControlCommand(seq=0, keys_hold=["w", strafe_key, "shift"], mouse_dx=0, duration_sec=0.35), "BYPASS"

        # 1. Detect front wall / corner lock (SegFormer wall ratio, low motion, or prolonged off-road)
        low_motion = p.motion_score < 2.0 and abs(self._last_dx) < 100
        if low_motion:
            if self._stuck_since is None:
                self._stuck_since = now
        elif p.motion_score >= 3.0 and abs(self._last_dx) < 80:
            self._stuck_since = None

        wall_blocked = p.front_wall_ratio >= 0.48 and not p.feet_on_road
        stuck_on_wall = wall_blocked or (self._stuck_since is not None and (now - self._stuck_since) >= 0.65)
        if stuck_on_wall:
            if (not wall_blocked) and (now - self._tried_jump_at) >= 3.0:
                self._tried_jump_at = now
                self._stuck_since = now
                self._off_road_streak = max(0, self._off_road_streak - 6)
                return "jump_curb", ControlCommand(seq=0, keys_hold=["w", "shift"], keys_tap=["space"], duration_sec=0.35), "JUMP"
            self._start_bypass(p, now)
            strafe_key = "a" if self._bypass_dir < 0 else "d"
            act = "sidestep_left" if self._bypass_dir < 0 else "sidestep_right"
            return act, ControlCommand(seq=0, keys_hold=[strafe_key, "shift"], mouse_dx=150 * self._bypass_dir, duration_sec=0.35), "BYPASS"

        # 2. If road momentarily drops out of view, sidestep & turn toward whichever side is more open
        if not p.feet_on_road and p.road_confidence < 0.06:
            seek_dir = self._pick_open_bypass_dir(p)
            strafe_key = "a" if seek_dir < 0 else "d"
            dx = self._clamp_dx_to_heading(170 * seek_dir)
            act = "sidestep_left" if seek_dir < 0 else "sidestep_right"
            return act, ControlCommand(seq=0, keys_hold=["w", strafe_key, "shift"], mouse_dx=dx, duration_sec=0.35), "SEEK_ROAD"

        # 3. Incoming car/obstacle dodge: turn sideways while sprinting forward
        if p.front_danger >= 0.50:
            raw_dx = int(round(p.dodge_bias * 135))
            dx = self._clamp_dx_to_heading(raw_dx)
            act = "steer_left_med" if dx < 0 else "steer_right_med"
            keys = ["w", "shift"] if p.front_danger < 0.72 else ["w"]
            return act, ControlCommand(seq=0, keys_hold=keys, mouse_dx=dx, duration_sec=0.35), "DODGE"

        # 4. Off-road recovery: pull steadily toward road
        if not p.feet_on_road:
            self._steer_ema = 0.5 * self._steer_ema + 0.5 * max(-1.0, min(1.0, p.road_offset * 1.4))
            raw_dx = int(round(self._steer_ema * 145))
            dx = self._clamp_dx_to_heading(raw_dx)
            act = "steer_left_med" if dx < -60 else ("steer_right_med" if dx > 60 else "run_straight")
            return act, ControlCommand(seq=0, keys_hold=["w", "shift"], mouse_dx=dx, duration_sec=0.35), "OFF_ROAD"

        # 5. On-road patch-centering: keep player (x=0.50) squarely inside [road_left_edge, road_right_edge]
        self._steer_ema = 0.60 * self._steer_ema + 0.40 * p.road_offset
        edge_push = 0
        if p.margin_left < 0.12 and p.margin_right > p.margin_left + 0.06:
            # Too close to left edge of road patch -> push gently right toward center
            edge_push = 75
        elif p.margin_right < 0.12 and p.margin_left > p.margin_right + 0.06:
            # Too close to right edge of road patch -> push gently left toward center
            edge_push = -75

        road_dx = int(round(self._steer_ema * 95)) + edge_push
        return_dx = self._heading_return_dx(0.14)
        # Only pull toward 0° heading if player is safely away from patch edges
        centered_safe = p.margin_left >= 0.14 and p.margin_right >= 0.14
        blended_dx = road_dx + (int(round(return_dx * (1.0 - min(0.8, abs(p.road_offset))))) if centered_safe else 0)
        dx = self._clamp_dx_to_heading(blended_dx)

        if abs(dx) < 12:
            dx = 0
            act = "run_straight"
        elif dx < -70:
            act = "steer_left_med"
        elif dx > 70:
            act = "steer_right_med"
        elif dx < 0:
            act = "steer_left_gentle"
        else:
            act = "steer_right_gentle"

        q_row = self.q_table.get(state_key, {})
        v_row = self.visits.get(state_key, {})
        if act == "run_straight" and sum(v_row.values()) < 8:
            best_q_act = max(
                ("run_straight", "steer_left_gentle", "steer_right_gentle"),
                key=lambda a: q_row.get(a, 0.0) + 0.3 / math.sqrt(v_row.get(a, 0) + 1),
            )
            if best_q_act != act:
                act = best_q_act
                dx = self._clamp_dx_to_heading(int(WALK_ACTIONS[act]["mouse_dx"]))  # type: ignore[arg-type]

        return act, ControlCommand(seq=0, keys_hold=["w", "shift"], mouse_dx=dx, duration_sec=0.35), "ON_ROAD"

    def _maybe_speak(self, status: str, p: DrivingPerception) -> str:
        now = time.monotonic()
        if (now - self._last_speech_at) < 9.0:
            return ""
        if status == "APPROACH_NPC" and self._last_spoken_tag != "APPROACH_NPC":
            self._last_speech_at = now
            self._last_spoken_tag = "APPROACH_NPC"
            return "Spot someone up ahead—running over to start a fight!"
        if status.startswith("HIT_NPC") and self._last_spoken_tag != "HIT_NPC":
            self._last_speech_at = now
            self._last_spoken_tag = "HIT_NPC"
            return f"Throwing hands right now, going for {self._npc_target_hits} hits!"
        if status == "BYPASS" and self._last_spoken_tag != "BYPASS":
            self._last_speech_at = now
            self._last_spoken_tag = "BYPASS"
            side = "left" if self._bypass_dir < 0 else "right"
            return f"Corner blocked ahead—sidestepping {side} into the open space, then back to our forward direction."
        if status == "OFF_ROAD" and self._last_spoken_tag != "OFF_ROAD":
            self._last_speech_at = now
            self._last_spoken_tag = "OFF_ROAD"
            return "Drifted off the asphalt and lost points—pulling back onto the road!"
        if status == "DODGE" and p.closest_label and self._last_spoken_tag != "DODGE":
            self._last_speech_at = now
            self._last_spoken_tag = "DODGE"
            return f"Watch out, {p.closest_label} ahead—sidestepping while keeping our forward heading!"
        if status == "JUMP" and self._last_spoken_tag != "JUMP":
            self._last_speech_at = now
            self._last_spoken_tag = "JUMP"
            return "Ledge ahead—jumping straight over it!"
        if status == "ON_ROAD" and self._last_spoken_tag in ("", "OFF_ROAD", "BYPASS", "SEEK_ROAD"):
            self._last_speech_at = now
            self._last_spoken_tag = "ON_ROAD"
            return "Back on the road—sprinting straight ahead and stacking points!"
        return ""

    def step(self, p: DrivingPerception, seq: int) -> WalkDecision:
        """Observe reward, update Q-table, enforce forward heading & lateral corner bypasses."""
        now = time.monotonic()
        state_key = self._state_key(p)

        if self._last_state is not None and self._last_action is not None and self._last_action != "hit_npc":
            r = self._compute_reward(p)
            self._last_reward = r
            self._update_q(self._last_state, self._last_action, r)

        act_name, cmd, status = self._select_guided_action(state_key, p, now)
        if not status.startswith(("APPROACH_NPC", "HIT_NPC")):
            self._yaw_px += cmd.mouse_dx
        self._last_dx = cmd.mouse_dx
        cmd = cmd.model_copy(update={"seq": seq})
        self._last_state = state_key
        self._last_action = act_name
        speech = self._maybe_speak(status, p)

        return WalkDecision(
            status=status,
            score=self.score,
            last_reward=self._last_reward,
            heading_deg=self.heading_deg,
            command=cmd,
            event_speech=speech,
        )
