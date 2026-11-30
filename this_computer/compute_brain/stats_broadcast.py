"""Live training statistics for the Game PC's on-screen HUD (and your video).

The trainer computes the reward, so it knows the score, the penalties, the deaths ... The Game PC shows them over the game. They travel as small
UDP datagrams (fire and forget: a lost one is simply replaced by the next, and nothing here can ever slow or stop the training).
"""

from __future__ import annotations

import json
import socket
import time
from collections import deque
from typing import Any, Optional

STATS_PORT = 5559


class SessionStats:
    """Everything the HUD shows, accumulated over the session."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.decisions = 0
        self.total = 0.0
        self.positive = 0.0
        self.negative = 0.0
        self.deaths = 0
        self.dead_s = 0.0
        self.crashes = 0
        self.kills = 0
        self.hits = 0
        self.on_target = 0.0
        self.attempts = 0.0
        self.distance_m = 0.0
        self.max_kmh = 0.0
        self.best_decision = 0.0
        self.worst_decision = 0.0
        self._was_dead = False
        self._base: dict[str, float] = {}
        self._window: deque[tuple[float, float]] = deque(maxlen=400)  # (dt, reward) of the last decisions

    def _delta(self, raw: dict[str, Any], key: str) -> int:
        try:
            v = float(raw.get(key))
        except (TypeError, ValueError):
            return 0
        base = self._base.setdefault(key, v)
        if v < base:  # the game restarted its counters
            self._base[key] = base = v
        return int(v - base)

    def update(self, raw: dict[str, Any], reward: float, dt: float, parts: dict[str, float], events: dict[str, float]) -> None:
        self.decisions += 1
        self.total += reward
        self.best_decision = max(self.best_decision, reward)
        self.worst_decision = min(self.worst_decision, reward)
        for v in parts.values():
            if v > 0:
                self.positive += v
            else:
                self.negative += v
        self._window.append((max(dt, 1e-3), reward))
        dead = bool(raw.get("is_dead")) or bool(raw.get("x_cutscene")) or bool(raw.get("x_faded_out"))
        if dead:
            self.dead_s += dt
        if bool(raw.get("is_dead")) and not self._was_dead:
            self.deaths += 1
        self._was_dead = bool(raw.get("is_dead"))
        if "crash" in parts:
            self.crashes += 1
        self.kills = self._delta(raw, "kills")
        self.hits = self._delta(raw, "hit_events")
        self.on_target += events.get("shots_on_target", 0.0) + events.get("swings_on_target", 0.0)
        self.attempts += (events.get("shots_on_target", 0.0) + events.get("swings_on_target", 0.0)
                          + events.get("shots_missed", 0.0) + events.get("swings_missed", 0.0))
        speed = float(raw.get("speed") or 0.0) if raw.get("in_vehicle", True) else float(raw.get("ped_speed") or 0.0)
        self.distance_m += max(0.0, speed) * dt
        if raw.get("in_vehicle", True):
            self.max_kmh = max(self.max_kmh, speed * 3.6)

    def reward_per_second(self) -> float:
        secs = sum(d for d, _ in self._window)
        return sum(r for _, r in self._window) / secs if secs > 0 else 0.0

    def payload(self) -> dict[str, Any]:
        return {
            "runtime_s": round(time.time() - self.t0), "decisions": self.decisions, "score": round(self.total, 2),
            "rps": round(self.reward_per_second(), 3), "positive": round(self.positive, 1), "negative": round(self.negative, 1),
            "deaths": self.deaths, "dead_s": round(self.dead_s), "crashes": self.crashes, "kills": self.kills, "hits": self.hits,
            "accuracy": round(100.0 * self.on_target / self.attempts) if self.attempts >= 1 else None,
            "distance_km": round(self.distance_m / 1000.0, 2), "max_kmh": round(self.max_kmh),
            "best": round(self.best_decision, 2), "worst": round(self.worst_decision, 2),
        }


class StatsBroadcaster:
    """UDP sender to the Game PC's HUD. `maybe_send` is cheap: it only sends every `interval` seconds."""

    def __init__(self, port: int = STATS_PORT, interval: float = 0.5) -> None:
        self.port = int(port)
        self.interval = float(interval)
        self._last = 0.0
        self._sock: Optional[socket.socket] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def maybe_send(self, host: Optional[str], payload: dict[str, Any], force: bool = False) -> bool:
        now = time.monotonic()
        if self._sock is None or not host or (not force and now - self._last < self.interval):
            return False
        self._last = now
        try:
            self._sock.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), (host, self.port))
            return True
        except (OSError, ValueError):
            return False  # the HUD is optional: never disturb the training

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
