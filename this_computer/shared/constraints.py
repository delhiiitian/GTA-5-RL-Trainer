"""Constraints: things the agent must NEVER do or must recover from. Independent of activities.

Each rule has a condition on the telemetry (a dict of conditions that must all hold), a scope (activity names, or "*")
and an enforcement kind:
    block_fire   SHIELD on the Game PC: the fire/aim output is dropped while the condition holds (it can never happen)
    penalty      a unit reward (+-1) on the trainer: weight < 0 when the condition becomes true ("rise"),
                 weight > 0 when it stops being true ("fall"; used for recoveries such as leaving water)
    filter       steps where it holds are never recorded as human demonstrations
Rules live in constraints.json (Game PC master copy, synced to the trainer) and are re-read when the file changes.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_RULES: list[dict[str, Any]] = [
    {
        "name": "never shoot police",
        "kind": "block_fire",
        "when": {"nearest_cop_dist": ["between", 0.0, 40.0]},
        "scope": ["*"],
        "except_scope": ["drive rogue", "rogue agent"],
        "unless": {"x_under_attack": ["is", True]},
        "note": "the shot is dropped while a police officer is within 40 m - EXCEPT in rogue mode, and in self-defence (the player was hurt in the last 4 s / is attacked)",
    },
    {
        "name": "water: do not drive in, do climb out",
        "kind": "penalty",
        "when": {"in_water": ["is", True], "in_vehicle": ["is", True]},
        "rise": -1.0,
        "fall": 1.0,
        "scope": ["*"],
        "note": "-1 when a vehicle enters water, +1 when it gets out; nothing while in the water, so it is never discouraged from escaping",
    },
    {
        "name": "no demonstration while dead or arrested",
        "kind": "filter",
        "when": {"is_dead": ["is", True]},
        "scope": ["*"],
        "note": "dead / arrested / cut-scene steps are not recorded as demonstrations",
    },
    {
        "name": "no demonstration while arrested",
        "kind": "filter",
        "when": {"is_busted": ["is", True]},
        "scope": ["*"],
    },
    {
        "name": "no demonstration during cut-scenes or fades",
        "kind": "filter",
        "when": {"x_cutscene": ["is", True]},
        "scope": ["*"],
    },
    {
        "name": "no demonstration while the screen is faded out",
        "kind": "filter",
        "when": {"x_faded_out": ["is", True]},
        "scope": ["*"],
    },
]


def _upgrade(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An older constraints.json (written before rogue mode / self-defence existed) gets the rogue-mode and self-defence exceptions in memory."""
    out = []
    for r in rules:
        if r.get("name") == "never shoot police":
            r = dict(r)
            if "except_scope" not in r and "unless" not in r:
                r["except_scope"] = ["drive rogue", "rogue agent"]
                r["unless"] = {"x_under_attack": ["is", True]}
            elif isinstance(r.get("except_scope"), list) and "drive rogue" in r["except_scope"] and "rogue agent" not in r["except_scope"]:
                r["except_scope"] = [*r["except_scope"], "rogue agent"]
        out.append(r)
    return out


def _cond_ok(raw: dict[str, Any], field_name: str, cond: list[Any]) -> bool:
    val = raw.get(field_name)
    if val is None:
        return False
    op = cond[0]
    try:
        if op == "is":
            return bool(val) == bool(cond[1])
        v = float(val)
        if op == "between":
            return float(cond[1]) <= v <= float(cond[2])
        if op == "gt":
            return v > float(cond[1])
        if op == "lt":
            return v < float(cond[1])
        if op == "eq":
            return v == float(cond[1])
    except (TypeError, ValueError):
        return False
    return False


@dataclass
class ConstraintSet:
    path: Optional[Path] = None
    rules: list[dict[str, Any]] = field(default_factory=lambda: [dict(r) for r in DEFAULT_RULES])
    _mtime: float = 0.0
    _last: dict[str, bool] = field(default_factory=dict)
    version: int = 1

    def __post_init__(self) -> None:
        if self.path is not None and not self.path.exists():
            try:
                self.path.write_text(json.dumps({"version": 1, "rules": self.rules}, indent=2), encoding="utf-8")
            except OSError:
                pass
        self.reload(force=True)

    def reload(self, force: bool = False) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            m = self.path.stat().st_mtime
            if m == self._mtime and not force:
                return
            self._mtime = m
            data = json.loads(self.path.read_text(encoding="utf-8"))
            rules = [r for r in data.get("rules", []) if isinstance(r, dict) and r.get("when")]
            if rules:
                self.rules = _upgrade(rules)
                self.version = int(data.get("version", self.version))
        except Exception:
            pass

    def to_payload(self) -> dict[str, Any]:
        return {"version": self.version, "rules": self.rules}

    def adopt(self, payload: dict[str, Any]) -> None:
        """Trainer side: use the Game PC's list."""
        rules = [r for r in payload.get("rules", []) if isinstance(r, dict) and r.get("when")]
        if rules:
            self.rules = _upgrade(rules)
            self.version = int(payload.get("version", self.version))

    @staticmethod
    def _in_scope(rule: dict[str, Any], activity_name: str) -> bool:
        scope = rule.get("scope", ["*"])
        return "*" in scope or activity_name in scope

    def holds(self, rule: dict[str, Any], raw: dict[str, Any]) -> bool:
        return all(_cond_ok(raw, k, v) for k, v in rule.get("when", {}).items())

    def blocks_fire(self, raw: Optional[dict[str, Any]], activity_name: str = "") -> Optional[str]:
        """Name of the shield rule that forbids shooting right now, or None."""
        if not raw:
            return None
        for r in self.rules:
            if r.get("kind") == "block_fire" and self._in_scope(r, activity_name) and self.holds(r, raw):
                if activity_name in (r.get("except_scope") or []):
                    continue  # this activity may break the rule (rogue mode fights the police)
                if any(_cond_ok(raw, k, v) for k, v in (r.get("unless") or {}).items()):
                    continue  # self-defence
                return str(r.get("name", "shield"))
        return None

    def is_filtered(self, raw: Optional[dict[str, Any]], activity_name: str = "") -> Optional[str]:
        if not raw:
            return None
        for r in self.rules:
            if r.get("kind") == "filter" and self._in_scope(r, activity_name) and self.holds(r, raw):
                return str(r.get("name", "filter"))
        return None

    def penalty(self, raw: Optional[dict[str, Any]], activity_name: str = "") -> tuple[float, list[str]]:
        """Unit reward from edge-triggered penalty rules (rise = condition just became true, fall = just stopped)."""
        if not raw:
            return 0.0, []
        total, names = 0.0, []
        for r in self.rules:
            if r.get("kind") != "penalty" or not self._in_scope(r, activity_name):
                continue
            key = str(r.get("name"))
            now = self.holds(r, raw)
            before = self._last.get(key, False)
            if now and not before:
                total += float(r.get("rise", -1.0))
                names.append(f"{key} (+)")
            elif before and not now:
                total += float(r.get("fall", 0.0))
                names.append(f"{key} (-)")
            self._last[key] = now
        return total, names

    def reset_edges(self) -> None:
        self._last.clear()
