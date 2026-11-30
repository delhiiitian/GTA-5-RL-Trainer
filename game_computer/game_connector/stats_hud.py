"""Live training HUD on the Game PC: score, rewards, penalties, deaths, dead time, accuracy ... shown over the game (and printed in the console).

The trainer streams the numbers (UDP port 5559). `StatsListener` keeps the latest packet; `format_hud` turns it into the lines the overlay shows
(each line is (text, style): style 'head', 'good', 'bad', 'dim' or 'text'); the overlay window itself lives in activity_menu.ActivityOverlay.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from typing import Any, Optional

logger = logging.getLogger("rl_server.hud")
STATS_PORT = 5559


class StatsListener:
    def __init__(self, port: int = STATS_PORT, host: str = "0.0.0.0") -> None:
        self.latest: dict[str, Any] = {}
        self.port = int(port)
        self.updated_at = 0.0
        self._stop = threading.Event()
        self._sock: Optional[socket.socket] = None
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind((host, int(port)))
            self._sock.settimeout(0.5)
            self.port = self._sock.getsockname()[1]
            threading.Thread(target=self._run, daemon=True, name="stats-listener").start()
        except OSError as exc:
            logger.warning("Stats HUD port %s unavailable (%s): the HUD is off", port, exc)
            self._sock = None

    @property
    def ok(self) -> bool:
        return self._sock is not None

    def _run(self) -> None:
        while not self._stop.is_set() and self._sock is not None:
            try:
                data, _ = self._sock.recvfrom(8192)
                obj = json.loads(data.decode("utf-8"))
                if isinstance(obj, dict):
                    self.latest = obj
                    self.updated_at = time.monotonic()
            except socket.timeout:
                continue
            except (OSError, ValueError):
                if self._stop.is_set():
                    break

    def age(self) -> float:
        return time.monotonic() - self.updated_at if self.updated_at else 1e9

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def _hms(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600:d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def _signed(v: Any, nd: int = 2) -> str:
    try:
        return f"{float(v):+,.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def format_hud(s: dict[str, Any], age: float = 0.0) -> list[tuple[str, str]]:
    """The HUD text. Green = reward, red = penalty."""
    if not s:
        return [("AI TRAINING - waiting for the trainer ...", "dim")]
    live = age < 5.0
    who = str(s.get("mode", "AGENT"))
    lines: list[tuple[str, str]] = [
        (f"{'●' if live else '○'} AI TRAINING {'LIVE' if live else 'PAUSED'}   [{who}]", "head"),
        (f"Activity  {s.get('activity', '-')}   ({s.get('profile', '-')})", "text"),
    ]
    score = float(s.get("score", 0.0))
    rps = float(s.get("rps", 0.0))
    lines.append((f"SCORE  {_signed(score, 1)}      reward/s  {_signed(rps)}", "good" if rps >= 0 else "bad"))
    last = float(s.get("reward", 0.0))
    lines.append((f"last decision  {_signed(last)}", "good" if last >= 0 else "bad"))
    for name, val in (s.get("top") or [])[:5]:
        lines.append((f"   {name:<20s} {_signed(val)}", "good" if float(val) >= 0 else "bad"))
    lines.append((f"rewards {_signed(s.get('positive', 0), 1)}    penalties {_signed(s.get('negative', 0), 1)}", "text"))
    lines.append((f"deaths {s.get('deaths', 0)}   dead time {_hms(s.get('dead_s', 0))}   crashes {s.get('crashes', 0)}", "bad" if s.get("deaths") else "text"))
    acc = s.get("accuracy")
    lines.append((f"kills {s.get('kills', 0)}   hits {s.get('hits', 0)}   accuracy {'-' if acc is None else str(acc) + '%'}", "text"))
    lines.append((f"speed {s.get('kmh', 0):.0f} km/h   max {s.get('max_kmh', 0)}   distance {s.get('distance_km', 0)} km", "text"))
    lines.append((f"stars {s.get('stars', 0)}   zone {s.get('zone', '-')}   hold {s.get('hold', 0):.1f}s {s.get('interrupt', '') or ''}".rstrip(), "text"))
    if s.get("camp_s", 0) > 20:
        lines.append((f"same area for {_hms(s.get('camp_s', 0))}: penalty growing", "bad"))
    if s.get("dry_s", 0) > 20:
        lines.append((f"no success for {_hms(s.get('dry_s', 0))}: penalty growing", "bad"))
    lines.append((f"learning: steps {s.get('steps', 0):,}  updates {s.get('updates', 0):,}  episodes {s.get('episodes', 0)}", "dim"))
    if s.get("actor_loss") is not None:
        lines.append((f"actor loss {s.get('actor_loss')}   critic loss {s.get('critic_loss')}   mean episode {s.get('ep_rew_mean')}", "dim"))
    lines.append((f"runtime {_hms(s.get('runtime_s', 0))}   decisions {s.get('decisions', 0):,}   agent '{s.get('agent', '-')}'", "dim"))
    return lines


def console_line(s: dict[str, Any]) -> str:
    top = " ".join(f"{n}{_signed(v)}" for n, v in (s.get("top") or [])[:4])
    acc = s.get("accuracy")
    return (f"[STATS] {s.get('mode', 'AGENT')} {s.get('activity', '-')} | score {_signed(s.get('score', 0), 1)} | reward/s {_signed(s.get('rps', 0))} | "
            f"deaths {s.get('deaths', 0)} (dead {_hms(s.get('dead_s', 0))}) | kills {s.get('kills', 0)} acc {'-' if acc is None else str(acc) + '%'} | "
            f"steps {s.get('steps', 0):,} | {top}")
