"""Activity registry: WHAT the human (or the agent) is currently doing, shared by the Game PC and the trainer.

The Game PC holds the master copy (`activities.json`); every reply to the trainer carries the active activity id and
the registry version, and the trainer keeps a cached copy, so both sides always agree on the list and on the slot of
each activity. Slot numbers are what the policy sees (a one-hot over ACTIVITY_SLOTS inputs), so a NEW activity never
changes the observation size: it just takes a free slot. Slot 0 is reserved: "mix" = no fixed activity (random training).
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

ACTIVITY_SLOTS = 32
TASKS = ("free", "drive", "foot", "evade")
OBJECTIVES = ("balanced", "calm", "rogue")
REQUIRES = ("any", "vehicle", "foot")


@dataclass
class Activity:
    id: int
    name: str
    task: str = "free"  # reward / command set the trainer applies (free, drive, foot, evade)
    objective: str = "balanced"  # calm (hurting people is bad) | balanced | rogue (hurting people pays)
    requires: str = "any"  # vehicle: steps on foot do not count; foot: steps in a car do not count
    max_hold_sec: float = 4.0  # longest the agent may keep one action pressed in this activity
    imitation_only: bool = False  # True: only copy the human (no reward profile defined yet)
    description: str = ""
    rewards: list = field(default_factory=list)  # reward RULES of this activity (see reward_templates.py), added to the normal rewards
    profile: str = ""  # the column of the reward matrix this activity uses (default: its own name); see reward_matrix.py
    profile_from: str = ""  # a NEW profile starts as a copy of this existing one (the trainer creates the column)
    agent: str = "auto"  # "auto": the driving / on-foot agent by situation; a name (e.g. "shoot"): its OWN agent, replay buffer and demos

    def clean(self) -> "Activity":
        self.task = self.task if self.task in TASKS else "free"
        self.objective = self.objective if self.objective in OBJECTIVES else "balanced"
        self.requires = self.requires if self.requires in REQUIRES else "any"
        import re as _re

        self.profile = _re.sub(r"[^a-z0-9_]+", "_", str(self.profile or "").strip().lower()).strip("_")
        self.profile_from = _re.sub(r"[^a-z0-9_]+", "_", str(self.profile_from or "").strip().lower()).strip("_")
        if not self.profile:
            self.profile = DEFAULT_PROFILES.get(self.name, _re.sub(r"[^a-z0-9_]+", "_", self.name.strip().lower()).strip("_") or "mix")
        import re

        a = re.sub(r"[^a-z0-9_]", "", str(self.agent or "auto").lower().replace(" ", "_"))
        self.agent = a if a and a not in ("driving", "on_foot", "unified") else "auto"
        self.max_hold_sec = max(0.1, min(10.0, float(self.max_hold_sec)))
        return self


DEFAULT_PROFILES = {
    "mix (agent decides)": "mix", "drive calm": "drive_calm", "drive rogue": "drive_rogue", "run and explore": "run_explore",
    "shoot practice": "shoot_practice", "fight bare hands": "fight_bare_hands", "jump and survive": "jump_survive",
    "evade police": "evade_police", "find a vehicle": "find_a_vehicle", "rogue agent": "rogue_agent",
}


DEFAULT_ACTIVITIES: tuple[Activity, ...] = (
    Activity(0, "mix (agent decides)", "free", "balanced", "any", 4.0, False, "no fixed activity: random tasks while training"),
    Activity(1, "drive calm", "drive", "calm", "vehicle", 1.5, False, "drive on the road, hurt nobody"),
    Activity(2, "drive rogue", "free", "rogue", "vehicle", 1.5, False, "drive and run people over / hit things"),
    Activity(3, "run and explore", "free", "balanced", "foot", 4.0, False, "sprint, look around, find vehicles and people"),
    Activity(4, "shoot practice", "free", "rogue", "foot", 1.5, False, "aim with the crosshair, hit people (body parts score)", agent="shoot"),
    Activity(5, "fight bare hands", "free", "rogue", "foot", 1.5, False, "melee only", agent="fight"),
    Activity(6, "jump and survive", "free", "calm", "foot", 3.0, False, "vault obstacles, do not die"),
    Activity(7, "evade police", "evade", "balanced", "any", 2.0, False, "lose the police stars"),
    Activity(8, "find a vehicle", "free", "calm", "foot", 4.0, False, "on foot after a wreck / respawn: get into a new car"),
    Activity(9, "rogue agent", "free", "rogue", "any", 1.5, False, "escalate police stars and fight police with guns for points (foot or car; trains shoot)", agent="shoot"),
)


class ActivityRegistry:
    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path is not None else None
        self._mtime = 0.0
        self._lock = threading.Lock()
        self.version = 1
        self.items: dict[int, Activity] = {a.id: Activity(**asdict(a)).clean() for a in DEFAULT_ACTIVITIES}
        self.load()

    # ------------------------------------------------------------------ io
    def load(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items: dict[int, Activity] = {}
            for d in data.get("activities", []):
                a = Activity(**{k: v for k, v in d.items() if k in Activity.__dataclass_fields__}).clean()
                if 0 <= a.id < ACTIVITY_SLOTS:
                    items[a.id] = a
            if items:
                for d in DEFAULT_ACTIVITIES:
                    if d.id not in items and not any(x.name.lower() == d.name.lower() for x in items.values()):
                        items[d.id] = Activity(**asdict(d)).clean()
                self.items = items
                self.version = int(data.get("version", 1))
                try:
                    self._mtime = self.path.stat().st_mtime
                except OSError:
                    pass
                return True
        except Exception:
            return False
        return False

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        payload = {"version": self.version, "slots": ACTIVITY_SLOTS, "activities": [asdict(a) for a in self.sorted()]}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def reload_if_changed(self) -> bool:
        """Game PC: pick up hand edits of activities.json (new rules, caps ...) while the server runs. Bumps the version so the trainer syncs."""
        if self.path is None or not self.path.exists():
            return False
        try:
            m = self.path.stat().st_mtime
        except OSError:
            return False
        if m == self._mtime:
            return False
        before = {k: asdict(v) for k, v in self.items.items()}
        if self.load() and {k: asdict(v) for k, v in self.items.items()} != before:
            self.version += 1
            self.save()
            try:
                self._mtime = self.path.stat().st_mtime
            except OSError:
                pass
            return True
        self._mtime = m
        return False

    # ------------------------------------------------------------------ queries
    def sorted(self) -> list[Activity]:
        return [self.items[k] for k in sorted(self.items)]

    def get(self, activity_id: int) -> Optional[Activity]:
        return self.items.get(int(activity_id))

    def by_name(self, name: str) -> Optional[Activity]:
        n = name.strip().lower()
        for a in self.items.values():
            if a.name.lower() == n:
                return a
        return None

    def to_payload(self) -> dict[str, Any]:
        return {"version": self.version, "activities": [asdict(a) for a in self.sorted()]}

    # ------------------------------------------------------------------ changes
    def add(self, name: str, task: str = "free", objective: str = "balanced", requires: str = "any",
            max_hold_sec: float = 4.0, imitation_only: bool = True, description: str = "", agent: str = "auto",
            rewards: Optional[list] = None, profile_from: str = "") -> Activity:
        """Create a new activity in the first free slot (1..ACTIVITY_SLOTS-1). Imitation-only until a reward profile is set."""
        with self._lock:
            existing = self.by_name(name)
            if existing is not None:
                return existing
            for slot in range(1, ACTIVITY_SLOTS):
                if slot not in self.items:
                    a = Activity(slot, name.strip() or f"activity {slot}", task, objective, requires, max_hold_sec,
                                 imitation_only, description or f"created {time.strftime('%Y-%m-%d')}", list(rewards or []), "", profile_from, agent).clean()
                    self.items[slot] = a
                    self.version += 1
                    self.save()
                    return a
            raise ValueError(f"all {ACTIVITY_SLOTS} activity slots are used")

    def update_from_payload(self, payload: dict[str, Any]) -> bool:
        """Trainer side: adopt the Game PC's list when its version is newer. Returns True if something changed."""
        try:
            ver = int(payload.get("version", 0))
            items: dict[int, Activity] = {}
            for d in payload.get("activities", []):
                a = Activity(**{k: v for k, v in d.items() if k in Activity.__dataclass_fields__}).clean()
                if 0 <= a.id < ACTIVITY_SLOTS:
                    items[a.id] = a
            if not items:
                return False
            if ver == self.version and {k: asdict(v) for k, v in items.items()} == {k: asdict(v) for k, v in self.items.items()}:
                return False  # nothing new (compared by content, so a hand-edited list with an unchanged version still syncs)
            self.items, self.version = items, ver
            self.save()
            return True
        except Exception:
            return False


def one_hot(activity_id: int) -> list[float]:
    v = [0.0] * ACTIVITY_SLOTS
    if 0 <= int(activity_id) < ACTIVITY_SLOTS:
        v[int(activity_id)] = 1.0
    return v


def step_fits(activity: Optional[Activity], in_vehicle: bool) -> bool:
    """Does this step belong to the chosen activity? (driving activity but the player is on foot -> not usable data)"""
    if activity is None or activity.requires == "any":
        return True
    return in_vehicle if activity.requires == "vehicle" else (not in_vehicle)
