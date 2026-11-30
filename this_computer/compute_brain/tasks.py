"""Task commands: tell the trained agent WHAT to do (goal-conditioned control).

Tasks
-----
free   - play like a human: drive, roam, fight, shoot police or run/hide - the agent chooses.
drive  - take a car and drive on the road without hitting any vehicle or pedestrian.
foot   - stay on foot: explore, fight / shoot NPCs (and police). Never boards vehicles.
evade  - police stars are on: ditch the police (flee, hide, steal a car). No points for fighting.

During training the task is randomised (per episode and again every `switch_sec` of game time) and the
active task is fed to the policy as a one-hot, so ONE trained model learns to obey all of them.
At play time pass `--task drive` (fixed) or `--task file` and edit `task.json` live: {"task": "evade"}.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from shared.rl_protocol import TASK_DRIVE, TASK_EVADE, TASK_FOOT, TASK_FREE

TASKS: tuple[str, ...] = ("free", "drive", "foot", "evade")
TASK_IDS = {"free": TASK_FREE, "drive": TASK_DRIVE, "foot": TASK_FOOT, "evade": TASK_EVADE}
DEFAULT_WEIGHTS = {"free": 0.55, "drive": 0.25, "foot": 0.0, "evade": 0.20}  # foot is no longer rotated in: nothing forces the agent out of a car


def task_one_hot_index(task: str) -> int:
    return TASKS.index(task) if task in TASKS else 0


class TaskManager:
    """Chooses / hot-reloads the active task.

    mode: "random" (training), a fixed task name, or "file" (live-editable json).
    """

    def __init__(
        self,
        mode: str = "free",
        switch_sec: float = 240.0,
        task_file: Optional[Path | str] = None,
        weights: Optional[dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if mode not in ("random", "file") and mode not in TASKS:
            raise ValueError(f"Unknown task mode {mode!r}; use random, file or one of {TASKS}")
        self.mode = mode
        self.switch_sec = max(1.0, float(switch_sec))
        self.task_file = Path(task_file) if task_file is not None else None
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._rng = random.Random(seed)
        self._since_switch = 0.0
        self._file_mtime: Optional[float] = None
        self._forced: Optional[str] = None  # an activity chosen by the human pins the task until released
        self.current: str = mode if mode in TASKS else "free"
        if mode == "random":
            self.current = self._pick()
        elif mode == "file":
            self._read_file()

    def force(self, task: str) -> bool:
        """Pin the task (an activity chosen on the Game PC). Returns True if the active task changed."""
        task = task if task in TASKS else "free"
        changed = task != self.current
        self._forced, self.current = task, task
        return changed

    def release(self) -> bool:
        """Back to the normal mode (random / file / fixed). Returns True if the active task changed."""
        if self._forced is None:
            return False
        self._forced = None
        before = self.current
        if self.mode == "random":
            self.current = self._pick()
        elif self.mode == "file":
            self._file_mtime = None
            self._read_file()
        elif self.mode in TASKS:
            self.current = self.mode
        return self.current != before

    @property
    def task_id(self) -> int:
        return TASK_IDS[self.current]

    def _pick(self) -> str:
        names = list(TASKS)
        return self._rng.choices(names, weights=[self.weights.get(n, 0.0) for n in names], k=1)[0]

    def _read_file(self) -> bool:
        if self.task_file is None or not self.task_file.exists():
            return False
        try:
            mtime = self.task_file.stat().st_mtime
            if mtime == self._file_mtime:
                return False
            self._file_mtime = mtime
            raw = self.task_file.read_text(encoding="utf-8").strip()
            cand = raw.lower()
            if raw.startswith("{"):
                cand = str(json.loads(raw).get("task", "")).strip().lower()
            if cand in TASKS and cand != self.current:
                self.current = cand
                return True
        except Exception:
            pass
        return False

    def on_episode_start(self) -> bool:
        """Call at env.reset(). Returns True if the task changed."""
        self._since_switch = 0.0
        if self._forced is not None:
            return False
        if self.mode == "random":
            new = self._pick()
            changed = new != self.current
            self.current = new
            return changed
        if self.mode == "file":
            return self._read_file()
        return False

    def advance(self, dt_sec: float) -> bool:
        """Call every step with elapsed game seconds. Returns True if the task changed."""
        if self._forced is not None:
            return False
        if self.mode == "file":
            return self._read_file()
        if self.mode != "random":
            return False
        self._since_switch += max(0.0, dt_sec)
        if self._since_switch >= self.switch_sec:
            self._since_switch = 0.0
            new = self._pick()
            changed = new != self.current
            self.current = new
            return changed
        return False
