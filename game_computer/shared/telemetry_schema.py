"""Ordered telemetry schema: the in-game script's numbers as ONE fixed array, plus the list that names every slot.

`FIELDS` is append-only: a field keeps its index forever, so recordings and checkpoints stay valid when new fields are added.
`tele_array(raw)` turns the telemetry dict into a float32 vector of TELE_DIM slots (signed-log compressed so that metres, hit
points and counters all land in a similar range). It is used as PRIVILEGED input for the critic (and as aux information);
the playing actor does not need it, so a model trained with it still works without any game data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = 1
TELE_DIM = 160  # >= len(FIELDS); spare slots are zeros and are filled by future fields without changing the observation size

FIELDS: tuple[str, ...] = (
    "in_vehicle",
    "speed",
    "road_dist",
    "on_road",
    "heading_diff",
    "crashed",
    "body_health",
    "engine_health",
    "is_driveable",
    "player_health",
    "is_dead",
    "wanted_level",
    "stars_flashing",
    "pos_x",
    "pos_y",
    "veh_id",
    "nearest_road_dist",
    "nearest_road_angle",
    "nearest_veh_id",
    "nearest_veh_dist",
    "nearest_veh_angle",
    "nearest_ped_dist",
    "nearest_ped_angle",
    "threat_combat",
    "in_water",
    "is_swimming",
    "in_boat",
    "entering_vehicle",
    "cam_player_angle",
    "cam_pitch",
    "peds_hit",
    "kills",
    "vehs_hit",
    "player_armor",
    "player_max_health",
    "ped_speed",
    "pos_z",
    "player_heading",
    "height_above_ground",
    "is_ragdoll",
    "is_falling",
    "is_jumping",
    "is_sprinting",
    "is_running",
    "is_in_cover",
    "is_free_aiming",
    "is_reloading",
    "on_fire",
    "is_armed",
    "is_busted",
    "in_police_vehicle",
    "weapon_hash",
    "weapon_ammo",
    "shots_fired",
    "headshot_kills",
    "headshot_hits",
    "hits_head",
    "hits_neck",
    "hits_torso",
    "hits_arms",
    "hits_legs",
    "hits_other",
    "last_hit_bone",
    "last_hit_region",
    "wanted_center_dist",
    "veh_class",
    "veh_model",
    "in_heli",
    "in_plane",
    "veh_roll",
    "veh_pitch",
    "veh_upside_down",
    "veh_on_all_wheels",
    "veh_stuck_on_roof",
    "veh_in_air",
    "veh_on_fire",
    "veh_siren_on",
    "veh_height_above_ground",
    "veh_lat_speed",
    "veh_fwd_speed",
    "is_aircraft",
    "script_errors",
    "script_recoveries",
    "script_uptime_sec",
    "script_tick_ms",
    "peds_nearby",
    "attackers",
    "ped_ahead_dist",
    "vehs_nearby",
    "police_vehs_nearby",
    "traffic_nearest_dist",
    "traffic_ahead_dist",
    "hour",
    "damage_dealt",
    "hit_events",
    "dead_seen",
    "cops_hit",
    "cops_killed",
    "cops_nearby",
    "nearest_cop_dist",
    "nearest_cop_angle",
    "has_gun",
    "fire_target_dist",
    "is_shooting",
    "veh_hit_events",
    "veh_damage_dealt",
    "swings",
)

INDEX = {name: i for i, name in enumerate(FIELDS)}


def tele_array(raw: Optional[dict[str, Any]]) -> np.ndarray:
    v = np.zeros(TELE_DIM, dtype=np.float32)
    if not raw:
        return v
    for name, i in INDEX.items():
        val = raw.get(name)
        if val is None:
            continue
        try:
            x = float(val)
        except (TypeError, ValueError):
            continue
        if x != x or x in (math.inf, -math.inf):
            continue
        v[i] = math.copysign(math.log1p(abs(x)), x)  # signed log: -1 distances stay small, 1000 health stays < 7
    return v


def write_schema(path: Path | str) -> None:
    """Save the slot names next to the checkpoints so any recording can be read back by name."""
    Path(path).write_text(json.dumps({"version": SCHEMA_VERSION, "dim": TELE_DIM, "fields": list(FIELDS)}, indent=1), encoding="utf-8")
