"""Human-readable score of the agent: total points, current / best episode, kills, escapes, play time.

Points are the UNSCALED rewards (the learner sees them multiplied by --reward-scale, e.g. 0.1, so the
training logs look 10x smaller). The board is written every ~2 s to
    models/rl_checkpoints/scoreboard.txt   (open it, or add it as an OBS text source)
    models/rl_checkpoints/scoreboard.json  (totals survive restarts)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional


def _fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


class ScoreBoard:
    def __init__(
        self,
        json_path: Optional[Path | str] = None,
        txt_path: Optional[Path | str] = None,
        write_every_sec: float = 2.0,
        resume: bool = True,
    ) -> None:
        self.json_path = Path(json_path) if json_path is not None else None
        self.txt_path = Path(txt_path) if txt_path is not None else None
        self.write_every_sec = max(0.1, float(write_every_sec))
        self._last_write = 0.0
        self.total_points = 0.0
        self.episode_points = 0.0
        self.last_episode_points = 0.0
        self.best_episode_points = float("-inf")
        self.best_episode_task = ""
        self.episodes = 0
        self.steps = 0
        self.play_sec = 0.0
        self.kills = 0
        self.cops_killed = 0
        self.escapes = 0
        self.unique_vehs = 0
        self.hits_landed = 0
        self.damage_dealt = 0.0
        self.health_lost = 0.0
        self.points_by_task: dict[str, float] = {}
        self.points_by_mode: dict[str, float] = {"driving": 0.0, "on_foot": 0.0}
        self.task = "free"
        self._ep_steps = 0
        self._ep_task = "free"
        self._kills_seen: Optional[int] = None
        self._cops_seen: Optional[int] = None
        self._hits_seen: Optional[int] = None
        self._dmg_seen: Optional[float] = None
        if resume:
            self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if self.json_path is None or not self.json_path.exists():
            return
        try:
            d = json.loads(self.json_path.read_text(encoding="utf-8"))
            self.total_points = float(d.get("total_points", 0.0))
            self.last_episode_points = float(d.get("last_episode_points", 0.0))
            best = d.get("best_episode_points")
            self.best_episode_points = float(best) if best is not None else float("-inf")
            self.best_episode_task = str(d.get("best_episode_task", ""))
            self.episodes = int(d.get("episodes", 0))
            self.steps = int(d.get("steps", 0))
            self.play_sec = float(d.get("play_sec", 0.0))
            self.kills = int(d.get("kills", 0))
            self.cops_killed = int(d.get("cops_killed", 0))
            self.escapes = int(d.get("escapes", 0))
            self.hits_landed = int(d.get("hits_landed", 0))
            self.damage_dealt = float(d.get("damage_dealt", 0.0))
            self.health_lost = float(d.get("health_lost", 0.0))
            self.points_by_task = {k: float(v) for k, v in d.get("points_by_task", {}).items()}
            self.points_by_mode.update({k: float(v) for k, v in d.get("points_by_mode", {}).items()})
        except (OSError, ValueError, TypeError):
            pass

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_points": round(self.total_points, 2),
            "episode_points": round(self.episode_points, 2),
            "last_episode_points": round(self.last_episode_points, 2),
            "best_episode_points": None if self.best_episode_points == float("-inf") else round(self.best_episode_points, 2),
            "best_episode_task": self.best_episode_task,
            "episodes": self.episodes,
            "steps": self.steps,
            "play_sec": round(self.play_sec, 1),
            "task": self.task,
            "kills": self.kills,
            "cops_killed": self.cops_killed,
            "escapes": self.escapes,
            "unique_vehs": self.unique_vehs,
            "hits_landed": self.hits_landed,
            "damage_dealt": round(self.damage_dealt, 1),
            "health_lost": round(self.health_lost, 1),
            "points_by_task": {k: round(v, 1) for k, v in self.points_by_task.items()},
            "points_by_mode": {k: round(v, 1) for k, v in self.points_by_mode.items()},
        }

    def render_text(self) -> str:
        best = "n/a" if self.best_episode_points == float("-inf") else f"{self.best_episode_points:+.1f} [{self.best_episode_task}]"
        by_task = "  ".join(f"{k} {v:+.0f}" for k, v in sorted(self.points_by_task.items())) or "-"
        return (
            "=== GTA V AI SCOREBOARD ===\n"
            f"Total points   : {self.total_points:+,.1f}\n"
            f"This episode   : {self.episode_points:+,.1f}   (task: {self.task})\n"
            f"Last episode   : {self.last_episode_points:+,.1f}\n"
            f"Best episode   : {best}\n"
            f"Episodes {self.episodes}   Steps {self.steps:,}   Play time {_fmt_time(self.play_sec)}\n"
            f"Kills {self.kills}   Cops killed {self.cops_killed}   Police escapes {self.escapes}   Cars used {self.unique_vehs}\n"
            f"Hits landed {self.hits_landed}   Damage dealt {self.damage_dealt:.0f}   Health lost {self.health_lost:.0f}\n"
            f"By task : {by_task}\n"
            f"By mode : driving {self.points_by_mode.get('driving', 0.0):+.0f}   on foot {self.points_by_mode.get('on_foot', 0.0):+.0f}\n"
        )

    def write(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_write < self.write_every_sec:
            return
        self._last_write = now
        try:
            if self.json_path is not None:
                self.json_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.json_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
                tmp.replace(self.json_path)
            if self.txt_path is not None:
                self.txt_path.parent.mkdir(parents=True, exist_ok=True)
                self.txt_path.write_text(self.render_text(), encoding="utf-8")
        except OSError:
            pass  # a locked file (OBS / editor reading it) must never stop training

    # ------------------------------------------------------------------ updates
    def on_step(self, reward_raw: float, info: dict[str, Any], dt: float = 0.0) -> None:
        r = float(reward_raw)
        self.total_points += r
        self.episode_points += r
        self.steps += 1
        self._ep_steps += 1
        self.play_sec += max(0.0, float(dt))
        task = str(info.get("task") or self.task)
        self.task = task
        self._ep_task = task
        self.points_by_task[task] = self.points_by_task.get(task, 0.0) + r
        mode = "driving" if info.get("in_vehicle", True) else "on_foot"
        self.points_by_mode[mode] = self.points_by_mode.get(mode, 0.0) + r
        if info.get("escaped_police"):
            self.escapes += 1
        # kills / cop kills are cumulative counters in the engine / game: add only the increase we observe
        k = int(info.get("kills") or 0)
        ck = int(info.get("cops_killed") or 0)
        if self._kills_seen is not None and k > self._kills_seen:
            self.kills += k - self._kills_seen
        if self._cops_seen is not None and ck > self._cops_seen:
            self.cops_killed += ck - self._cops_seen
        self._kills_seen, self._cops_seen = k, ck
        self.unique_vehs = max(self.unique_vehs, int(info.get("unique_vehs") or 0))
        self.health_lost += float(info.get("health_lost") or 0.0)
        he = info.get("hit_events")
        dd = info.get("damage_dealt")
        if he is not None:
            he = int(he)
            if self._hits_seen is not None and he > self._hits_seen:
                self.hits_landed += he - self._hits_seen
            self._hits_seen = he
        if dd is not None:
            dd = float(dd)
            if self._dmg_seen is not None and dd > self._dmg_seen:
                self.damage_dealt += dd - self._dmg_seen
            self._dmg_seen = dd
        self.write()

    def end_episode(self) -> None:
        if self._ep_steps == 0:
            return
        self.episodes += 1
        self.last_episode_points = self.episode_points
        if self.episode_points > self.best_episode_points:
            self.best_episode_points = self.episode_points
            self.best_episode_task = self._ep_task
        self.episode_points = 0.0
        self._ep_steps = 0
        self.write(force=True)
