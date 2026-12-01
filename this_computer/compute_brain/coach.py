"""A scripted DRIVING COACH that demonstrates while the agent trains (like a driving instructor with a second pedal).

For a share of the driving time (default 30 %, in blocks of ~25 s) the coach, not the policy, presses the keys. Those decisions are stored exactly like
your own F11 demonstrations (replay buffer + imitation loss), and they are marked human=1 in telemetry_log.csv so the learning reports never count them
as the agent's own play. The coach only uses telemetry (road direction, road distance, speed, traffic ahead): it drives forward along the road at a
sensible speed, steers back onto the road, brakes for traffic and reverses out when it is stuck.

A coach that drives badly would teach bad habits, so it watches itself: if, over its last 60 decisions, it stayed off the road most of the time or
hardly moved, it switches itself off for 10 minutes and says so. (The sign of the steering was read from your own demonstrations: steer right when
heading_diff is positive.)
"""

from __future__ import annotations

import random
import time
from collections import deque
from typing import Any, Optional

import numpy as np

from shared.rl_protocol import output_from_hold

TARGET_MS = 16.0  # 58 km/h
BLOCK_SEC = 25.0
SELF_CHECK_WINDOW = 40
OFF_SWITCH_SEC = 600.0
HOLD_OUT = float(output_from_hold(0.4))


def _f(raw: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = raw.get(key)
        return default if v is None else float(v)
    except (TypeError, ValueError):
        return default


class DrivingCoach:
    def __init__(self, share: float = 0.3, seed: Optional[int] = None, clock=time.monotonic) -> None:
        self.share = max(0.0, min(0.9, float(share)))
        self.rng = random.Random(seed)
        self.clock = clock
        self._until = 0.0          # end of the current block
        self._on = False           # is the coach driving in this block?
        self._off_until = 0.0      # self-check switch-off
        self._recent: deque = deque(maxlen=SELF_CHECK_WINDOW)
        self._still = 0
        self._reverse_left = 0
        self._recover_throttle = 0.8
        self._recover_cycle = 0
        self._last_steer = 0.0
        self._prev_speed = 0.0
        self.decisions = 0
        self.switched_off = 0

    # ------------------------------------------------------------------ scheduling
    def _block_active(self) -> bool:
        now = self.clock()
        if now >= self._until:
            self._on = self.rng.random() < self.share
            self._until = now + BLOCK_SEC * (self.rng.uniform(0.6, 1.4) if self._on else self.rng.uniform(0.6, 1.4) * (1.0 - self.share) / max(self.share, 0.05))
        return self._on and now >= self._off_until

    def _eligible(self, raw: Optional[dict[str, Any]], activity: str) -> bool:
        if not raw or self.share <= 0.0 or not bool(raw.get("in_vehicle", False)):
            return False
        if raw.get("is_dead") or raw.get("is_busted") or raw.get("in_boat") or raw.get("is_aircraft") or raw.get("in_water"):
            return False
        a = (activity or "").lower()
        return a.startswith("drive") or a.startswith("mix") or "evade" in a or a.startswith("find")

    # ------------------------------------------------------------------ the driving
    def _control(self, raw: dict[str, Any]) -> np.ndarray:
        speed = _f(raw, "veh_fwd_speed", _f(raw, "speed"))
        on_road = bool(raw.get("on_road", True))
        hd = _f(raw, "heading_diff")
        if abs(hd) > 90.0:
            hd -= 180.0 * (1.0 if hd > 0 else -1.0)  # driving the other way along the road is as good as the lane direction
        steer = hd / 35.0
        if not on_road:
            ra = _f(raw, "nearest_road_angle")
            if _f(raw, "nearest_road_dist", -1.0) >= 0.0:
                steer = ra / 40.0  # off the road: head for it
        steer = float(np.clip(steer, -1.0, 1.0))
        cf = _f(raw, "clear_front", 30.0)
        if raw.get("clear_front") is not None and cf < 14.0 and speed > 1.0:
            side = _f(raw, "clear_right", 30.0) - _f(raw, "clear_left", 30.0)  # a wall ahead: turn to the side with more room
            steer = float(np.clip(steer + (0.9 if side >= 0 else -0.9) * (1.0 - cf / 14.0), -1.0, 1.0))
        throttle = 0.9 if speed < TARGET_MS - 3.0 else (0.45 if speed < TARGET_MS else 0.1)
        ahead = _f(raw, "traffic_ahead_dist", -1.0)
        if 0.0 <= ahead < 6.0 and speed > 2.0:
            throttle = -0.7
        elif 0.0 <= ahead < 14.0:
            throttle = min(throttle, 0.2)
        if raw.get("clear_front") is not None and cf < 8.0 + 0.8 * speed:
            throttle = min(throttle, 0.1 if cf > 5.0 else -0.5)  # braking distance
        if abs(steer) > 0.7 and speed > 11.0:
            throttle = min(throttle, 0.15)  # tight turn: slow down
        # stuck: move FORWARD with left/right wheel cut when clear ahead (stuck from back/side), reverse briefly only when front is blocked
        self._still = self._still + 1 if abs(speed) < 0.8 else 0
        blocked = self._prev_speed > 7.0 and speed < 0.4 * self._prev_speed  # it was rolling and suddenly is not: it hit something
        self._prev_speed = speed
        if self._reverse_left <= 0 and (self._still >= 4 or blocked):
            self._reverse_left, self._still = 4, 0
            room = _f(raw, "clear_right", 30.0) - _f(raw, "clear_left", 30.0)
            turn = 0.85 if room > 1.5 else (-0.85 if room < -1.5 else (-0.85 if abs(steer) <= 0.2 and self._recover_cycle % 2 else (0.85 if abs(steer) <= 0.2 else (-steer if cf < 6.0 else steer))))
            self._last_steer = float(np.clip(turn, -1.0, 1.0))
            front_open = raw.get("clear_front") is not None and cf >= 6.0
            self._recover_throttle = 0.8 if (front_open or speed < -0.2 or self._recover_cycle % 2 == 1) else -0.8
            self._recover_cycle += 1
        if self._reverse_left > 0:
            self._reverse_left -= 1
            return np.array([self._last_steer, self._recover_throttle, -1.0, -1.0, -1.0, HOLD_OUT], dtype=np.float32)
        return np.array([steer, throttle, -1.0, -1.0, -1.0, HOLD_OUT], dtype=np.float32)

    def act(self, raw: Optional[dict[str, Any]], activity: str = "") -> Optional[np.ndarray]:
        """The coach's action for this decision, or None (the agent plays)."""
        if not self._eligible(raw, activity) or not self._block_active():
            if not self._eligible(raw, activity):
                self._recent.clear()  # not driving: the next block starts a new check
            return None
        assert raw is not None
        self.decisions += 1
        self._recent.append((1.0 if raw.get("on_road") else 0.0, _f(raw, "speed") * 3.6))
        if len(self._recent) == SELF_CHECK_WINDOW:
            on_share = sum(r[0] for r in self._recent) / len(self._recent)
            mean_kmh = sum(r[1] for r in self._recent) / len(self._recent)
            if on_share < 0.25 or mean_kmh < 5.0:
                self._off_until = self.clock() + OFF_SWITCH_SEC
                self.switched_off += 1
                self._recent.clear()
                print(f"[COACH] switched itself off for {OFF_SWITCH_SEC / 60:.0f} min: it drove badly (on road {on_share:.0%}, {mean_kmh:.0f} km/h). "
                      "Its steering sign may not fit this vehicle / camera.", flush=True)
                return None
        return self._control(raw)
