"""Reward building blocks for activities you create yourself (menu entry "0 = other").

An activity carries its own list of reward RULES (`"rewards": [...]` in activities.json, synced to the trainer). A rule watches ANY
telemetry field (the list in TELEMETRY.md, or `x_...` values you add with telemetry_extra.txt):

    {"field": "hit_events", "mode": "delta", "weight": 1.0}

    mode   delta      rewards every INCREASE of the field          (hits, kills, shots, jumps ...)
           neg_delta  rewards every DECREASE of the field          (use a negative weight to punish a loss, e.g. health)
           level      rewards the value itself, every second       (speed ...)
           flag       rewards while the field is true, every second
    weight sign and size; in the default +-1 reward mode only the SIGN counts: one event (or one second for level / flag) = +1 or -1
    optional  "tasks", "objectives", "max_per_step"

The normal rewards (staying alive, moving, damage, ...) always apply as well; the activity rules are ADDED to them.
Pick templates when you create the activity, then fine-tune the rules by editing activities.json (it is re-read while the server runs).
"""

from __future__ import annotations

from typing import Any

TEMPLATES: dict[str, dict[str, Any]] = {
    "hit_people": {"label": "hit people (every damaging hit)", "rules": [{"field": "hit_events", "mode": "delta", "weight": 1.0}]},
    "kill_people": {"label": "kill people", "rules": [{"field": "kills", "mode": "delta", "weight": 1.0}]},
    "headshots": {"label": "head shots", "rules": [{"field": "headshot_hits", "mode": "delta", "weight": 1.0}]},
    "keep_moving": {"label": "keep moving / go fast", "rules": [{"field": "speed", "mode": "level", "weight": 0.1}]},
    "no_damage": {"label": "do not get hurt", "rules": [{"field": "player_health", "mode": "neg_delta", "weight": -0.1},
                                                          {"field": "body_health", "mode": "neg_delta", "weight": -0.01}]},
    "jump_often": {"label": "jump (every jump)", "rules": [{"field": "is_jumping", "mode": "delta", "weight": 1.0}]},
    "shoot": {"label": "fire the weapon", "rules": [{"field": "shots_fired", "mode": "delta", "weight": 0.2}]},
    "stay_airborne": {"label": "stay in the air (aircraft / jumps)", "rules": [{"field": "veh_height_above_ground", "mode": "level", "weight": 0.05}]},
    "spare_police": {"label": "do not hurt police", "rules": [{"field": "cops_hit", "mode": "delta", "weight": -1.0}]},
    "reach_water_edge": {"label": "get out of water", "rules": [{"field": "in_water", "mode": "neg_delta", "weight": 1.0}]},
}


def template_names() -> list[str]:
    return list(TEMPLATES)


def rules_from_templates(names: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in names:
        t = TEMPLATES.get(n)
        if t:
            out.extend(dict(r) for r in t["rules"])
    return out
