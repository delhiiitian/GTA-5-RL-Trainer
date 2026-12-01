"""THE REWARD MATRIX: every ScriptHookV value (and every derived quantity) is a ROW, every activity is a COLUMN, a cell is a weight.

    reward of a decision  =  sum over rows of  weight[row, column of the active activity]  x  value of the row

A cell is a signed number: + rewards, - punishes, 0 / blank = off. The column of an activity is its "profile"
(calm driving: the driving rows are on, everything else off; rogue driving: speed and hurting people are on, the road is ignored; ...).
Column `ALL` applies to every activity (death, fire, losing health, police stars, water ...): an activity cell that is filled in
(including 0) OVERRIDES it for that activity, a blank activity cell inherits it.

How a row turns the game's value into a number (all in the CSV, editable per row):
    kind  level      rate: weight x f(value) x seconds        (speed, distance to the road, health ...)
          flag       rate: weight x seconds while the field is true     (on fire, in water, sprinting)
          flag_off   rate: weight x seconds while the field is false    (vehicle not driveable)
          up / down  event: weight x f(increase / decrease)             (hits, kills, health lost, crash damage)
          edge_up / edge_down   event: weight x 1 when it becomes true / false   (crash, jump, death, arrested)
          duration   rate: weight x min(seconds the condition has lasted / norm, cap) x seconds  -> it GROWS the longer it lasts
                     (swimming, police stars, standing still, a long run)
          event      event: weight x the number the engine reports (new district, police escaped, boarded a vehicle)
          info       not a reward (ids, coordinates, camera): listed so that every value of the telemetry array is in the table
    transform f   lin v/norm | kmh v*3.6/norm (m/s -> km/h per norm, e.g. norm 100: 35 km/h = 0.35) | negkmh | inv 1 - v/norm (closer = more,
                  -1 'nothing there' = 0) | cosabs |cos(angle)| (1 = along the road, either direction) | abs |v|/norm | pos | neg
    cap   largest value of f (so a rate can never explode)
    ctx   veh: only counted while in a vehicle | foot: only on foot | any

Example from the design talk: speed_kmh weight +0.5, norm 100  ->  35 km/h gives 0.5 x 0.35 = +0.175 per second; 70 km/h gives +0.35.

The matrix lives in a CSV (models/rl_checkpoints/reward_matrix.csv, open it in Excel / any editor, save, it is re-read while training runs).
New rows (for any field, e.g. an `x_...` value added with telemetry_extra.txt) and new activity columns can be added by hand.
`python -m compute_brain.reward_matrix --export-md REWARD_MATRIX.md` writes the human-readable table.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# ============================================================================================================== catalogue
CTXS = ("any", "veh", "foot")
MELEE_HASHES = frozenset({
    0xA2719263, 0x99B507EA, 0x958A4A8F, 0x84BD7BFD, 0x4E875F73, 0x440E4788, 0x678B81B1, 0xDD5DF8D9, 0xF9DCBF2D, 0xD8DF3C3C,
    0x8BB05FD7, 0x92A27487, 0xF9E6AA4B, 0xDFE37640, 0x94117305, 0x19044EE0, 0xCD274149,
})  # bare hands + melee weapons (same list as the Game PC server)
LOCOMOTION_ROWS = ("ped_speed", "is_sprinting", "run_streak", "speed_kmh", "fast_kmh", "new_zone")  # paid for moving, not for fighting
# The reward split into named GROUPS, so the agent can see WHICH kind of thing paid and which cost (not only the sum).
# The vector has 2 numbers per group: [paid ..., cost ...] (both >= 0), squashed with tanh so a big event cannot swamp the rest.
REWARD_GROUPS: dict[str, tuple[str, ...]] = {
    "driving_speed": ("speed_kmh", "forward_kmh", "fast_kmh", "clean_drive", "veh_time", "slow_time", "reverse_kmh", "reversing", "reverse_free", "stuck_time", "veh_drift", "circling_time"),
    "road": ("road_centre", "on_road", "off_road", "lane_align", "offroad_time", "nearest_road_close", "tailgating", "traffic_close", "ped_ahead"),
    "vehicle_harm": ("crash", "crash_chain", "vehicle_damage", "engine_damage", "vehicle_health", "is_driveable", "not_driveable", "veh_on_fire", "veh_upside_down", "veh_stuck_on_roof", "veh_roll", "veh_pitch"),
    "stunts": ("veh_in_air", "stunt_air", "stunt_landed", "veh_on_all_wheels", "veh_height"),
    "on_foot": ("boarded_fast", "ped_speed", "is_sprinting", "is_running", "jump", "is_falling", "is_in_cover", "run_streak", "idle_time", "foot_time", "entering_vehicle", "nearest_veh_close", "height_above_ground"),
    "gun_hits": ("shots_on_target", "hit_events", "peds_hit", "kills", "damage_dealt", "headshot_hits", "headshot_kills", "hits_head", "hits_neck", "hits_torso", "hits_arms", "hits_legs", "hits_other", "dead_seen", "no_hit_time", "veh_hit_events", "veh_damage_dealt", "vehs_hit"),
    "gun_misses": ("shots_missed", "shots_no_target", "shots_fired", "is_shooting", "is_reloading", "gun_drawn", "is_free_aiming", "is_armed", "has_gun", "aim_target_close"),
    "melee": ("swings", "swings_missed", "swings_on_target"),
    "health_death": ("health_level", "health_loss", "armor_level", "armor_loss", "on_fire", "ragdoll", "dead", "busted", "threat", "attackers", "in_water", "is_swimming", "swim_time"),
    "police": ("wanted_stars", "stars_gained", "wanted_time", "stars_flashing", "cops_hit", "cops_killed", "cops_nearby", "cop_close", "cop_far_from_search", "police_vehs_nearby", "escaped_police", "in_police_vehicle"),
}
GROUP_NAMES: tuple[str, ...] = tuple(REWARD_GROUPS) + ("other",)
REWARD_VEC_DIM = 2 * len(GROUP_NAMES)
_GROUP_OF = {k: g for g, keys in REWARD_GROUPS.items() for k in keys}


def reward_vector(parts: dict[str, float], scale: float = 4.0):
    """parts (row -> contribution of this decision) -> float32 vector [paid_g0, cost_g0, paid_g1, cost_g1 ...] in 0..1."""
    import numpy as np

    out = np.zeros(REWARD_VEC_DIM, dtype=np.float32)
    for k, c in parts.items():
        gi = GROUP_NAMES.index(_GROUP_OF.get(k, "other"))
        out[2 * gi + (0 if c > 0 else 1)] += abs(float(c))
    return np.tanh(out * float(scale)).astype(np.float32)


KINDS = ("level", "flag", "flag_off", "up", "down", "edge_up", "edge_down", "duration", "event", "info")
TRANSFORMS = ("lin", "kmh", "kmh_over35", "negkmh", "inv", "cosabs", "abs", "pos", "neg")


@dataclass(frozen=True)
class Row:
    key: str
    field: str
    ctx: str
    kind: str
    tf: str
    norm: float
    cap: float
    desc: str


def R(key: str, field: str, ctx: str, kind: str, tf: str = "lin", norm: float = 1.0, cap: float = 1.0, desc: str = "") -> Row:
    return Row(key, field, ctx, kind, tf, float(norm), float(cap), desc)


ROWS: tuple[Row, ...] = (
    # ------------------------------------------------------------------ driving (vehicle)
    R("speed_kmh", "speed_fwd", "veh", "level", "kmh", 100, 2.0, "FORWARD speed of the vehicle, km/h divided by 100 (35 km/h = 0.35); reversing makes it negative"),
    R("reverse_kmh", "veh_fwd_speed", "veh", "level", "negkmh", 100, 1.0, "driving backwards, km/h / 100"),
    R("forward_kmh", "veh_fwd_speed", "veh", "level", "kmh", 100, 2.0, "forward speed along the car (same as speed unless sliding)"),
    R("road_centre", "road_dist", "veh", "level", "inv", 6, 1.0, "1 on the road centre, 0 at 6 m away (lower distance = more)"),
    R("on_road", "on_road", "veh", "flag", desc="the car is on a road"),
    R("off_road", "offroad", "veh", "flag", desc="the car is off the road: the game's on_road flag is false (distance to the lane centre is NOT used: wide roads are more than 5 m from it)"),
    R("lane_align", "heading_diff", "veh", "level", "cosabs", 1, 1.0, "driving along the road (either lane direction) = 1, across = 0"),
    R("crash", "crashed", "veh", "edge_up", desc="every crash / collision of the vehicle"),
    R("vehicle_damage", "body_health", "veh", "down", "lin", 1000, 2.0, "body damage taken, fraction of 1000"),
    R("engine_damage", "engine_health", "veh", "down", "lin", 1000, 2.0, "engine damage taken, fraction of 1000"),
    R("vehicle_health", "body_health", "veh", "level", "lin", 1000, 1.0, "how healthy the vehicle is (0..1)"),
    R("is_driveable", "is_driveable", "veh", "flag", desc="vehicle can still be driven"),
    R("not_driveable", "is_driveable", "veh", "flag_off", desc="vehicle is wrecked / cannot be driven"),
    R("veh_on_fire", "veh_on_fire", "veh", "flag", desc="the vehicle burns"),
    R("veh_upside_down", "veh_upside_down", "veh", "flag", desc="vehicle on its roof"),
    R("veh_stuck_on_roof", "veh_stuck_on_roof", "veh", "flag", desc="vehicle stuck on its roof"),
    R("veh_in_air", "veh_in_air", "veh", "flag", desc="vehicle airborne (jump)"),
    R("stunt_air", "stunt", "veh", "duration", "lin", 2, 3.0, "STUNT: all wheels in the air, well above the ground, with speed (>= 25 km/h): pays per second and more the longer the jump lasts"),
    R("stunt_landed", "stunt_landed", "veh", "event", cap=4.0, desc="a clean landing (upright, no crash) after a jump of at least 0.8 s: value = seconds in the air"),
    R("veh_on_all_wheels", "veh_on_all_wheels", "veh", "flag", desc="all four wheels on the ground"),
    R("veh_roll", "veh_roll", "veh", "level", "abs", 90, 1.0, "tilt sideways (degrees / 90)"),
    R("veh_pitch", "veh_pitch", "veh", "level", "abs", 90, 1.0, "tilt nose up/down (degrees / 90)"),
    R("veh_drift", "veh_lat_speed", "veh", "level", "abs", 10, 2.0, "sliding sideways (m/s / 10)"),
    R("veh_height", "veh_height_above_ground", "veh", "level", "lin", 50, 2.0, "height above ground (aircraft / jumps), m / 50"),
    R("veh_siren", "veh_siren_on", "veh", "flag", desc="siren is on"),
    R("tailgating", "traffic_ahead_dist", "veh", "level", "inv", 20, 1.0, "closeness to the traffic ahead (1 touching, 0 at 20 m)"),
    R("traffic_close", "traffic_nearest_dist", "veh", "level", "inv", 15, 1.0, "closeness to the nearest vehicle"),
    R("ped_ahead", "ped_ahead_dist", "veh", "level", "inv", 15, 1.0, "closeness to a pedestrian ahead"),
    R("in_boat", "in_boat", "veh", "flag", desc="driving a boat"),
    R("in_heli", "in_heli", "veh", "flag", desc="flying a helicopter"),
    R("in_plane", "in_plane", "veh", "flag", desc="flying a plane"),
    R("is_aircraft", "is_aircraft", "veh", "flag", desc="in any aircraft"),
    R("in_police_vehicle", "in_police_vehicle", "any", "flag", desc="driving a police vehicle"),
    R("stuck_time", "stuck", "veh", "duration", "lin", 5, 3.0, "how long the car has been stuck (nearly stopped, not queueing): grows"),
    R("offroad_time", "offroad", "veh", "duration", "lin", 10, 3.0, "how long it has been off the road: grows"),
    R("reversing", "reversing", "veh", "flag", desc="reversing (any reason)"),
    R("reverse_free", "reverse_free", "veh", "flag", desc="reversing although the car was NOT stuck (reversing is only for getting out of being stuck / blocked)"),
    R("crash_chain", "crash_chain", "veh", "event", cap=6.0, desc="a vehicle impact SOON after the previous one: value = (1 - minutes since the previous impact) x impacts in the last minute, so crashes close together cost more and more; a gap of 1 minute or more costs nothing extra"),
    R("clean_drive", "clean_drive_over", "veh", "level", "lin", 1, 3.0, "driving without any impact: 0 for the first minute, then it grows linearly (2 min = 1, 4 min = 3) per second; a crash or leaving the vehicle resets it"),
    R("fast_kmh", "speed_fwd", "veh", "level", "kmh_over35", 65, 2.0, "forward speed ABOVE 35 km/h, linear (100 km/h = 1.0): driving fast pays more and more"),
    R("slow_time", "slow_long", "veh", "duration", "lin", 30, 4.0, "driving slower than 35 km/h (but moving, not queueing) for more than 10 s: grows the longer it lasts (30 s beyond the first 10 = x1)"),
    R("veh_time", "veh", "veh", "duration", "lin", 300, 2.0, "how long it has stayed in the vehicle (staying in is good in driving activities)"),
    # ------------------------------------------------------------------ on foot
    R("ped_speed", "ped_speed", "foot", "level", "lin", 8, 1.5, "walking / running speed, m/s / 8 (sprint is ~7)"),
    R("is_sprinting", "is_sprinting", "foot", "flag", desc="sprinting"),
    R("is_running", "is_running", "foot", "flag", desc="running"),
    R("jump", "is_jumping", "foot", "edge_up", desc="every jump"),
    R("is_falling", "is_falling", "foot", "flag", desc="falling"),
    R("is_in_cover", "is_in_cover", "foot", "flag", desc="behind cover"),
    R("height_above_ground", "height_above_ground", "foot", "level", "lin", 50, 2.0, "height above ground on foot"),
    R("run_streak", "run", "foot", "duration", "lin", 30, 2.0, "how long it has been moving without stopping: grows (long runs pay)"),
    R("idle_time", "idle", "foot", "duration", "lin", 5, 3.0, "how long it has been standing still ON FOOT (a car that stands still is stuck_time): grows"),
    R("foot_time", "foot", "foot", "duration", "lin", 300, 3.0, "how long it has been on foot: grows (5 min = 1.0)"),
    R("no_hit_time", "no_hit", "foot", "duration", "lin", 30, 2.0, "how long since it last hurt someone: grows"),
    R("entering_vehicle", "entering_vehicle", "any", "flag", desc="in the animation of getting into a vehicle"),
    R("nearest_veh_close", "nearest_veh_dist", "foot", "down", "lin", 10, 2.0, "ON FOOT only: metres gained towards the nearest vehicle (10 m closer = 1). Standing next to a car pays nothing; never counted while driving"),
    R("nearest_ped_close", "nearest_ped_dist", "any", "level", "inv", 30, 1.0, "closeness to the nearest person"),
    R("nearest_road_close", "nearest_road_dist", "any", "level", "inv", 50, 1.0, "closeness to the nearest road"),
    # ------------------------------------------------------------------ body / state (any)
    R("health_level", "player_health", "any", "level", "lin", 200, 1.0, "how much health is left (0..1)"),
    R("health_loss", "player_health", "any", "down", "lin", 200, 2.0, "health lost (fraction of 200)"),
    R("armor_level", "player_armor", "any", "level", "lin", 100, 1.0, "armour left"),
    R("armor_loss", "player_armor", "any", "down", "lin", 100, 2.0, "armour lost"),
    R("on_fire", "on_fire", "any", "flag", desc="the player burns"),
    R("ragdoll", "is_ragdoll", "any", "flag", desc="knocked down / tumbling"),
    R("dead", "is_dead", "any", "edge_up", desc="the player died"),
    R("busted", "is_busted", "any", "edge_up", desc="arrested"),
    R("threat", "threat_combat", "any", "flag", desc="in combat with a threat"),
    R("in_water", "in_water", "any", "flag", desc="in the water (the vehicle or the player)"),
    R("is_swimming", "is_swimming", "any", "flag", desc="swimming"),
    R("swim_time", "swim", "any", "duration", "lin", 10, 3.0, "how long it has been in water: grows (the longer the worse)"),
    # ------------------------------------------------------------------ combat
    R("hit_events", "hit_events", "any", "up", "lin", 1, 5.0, "every damaging hit on someone"),
    R("peds_hit", "peds_hit", "any", "up", "lin", 1, 5.0, "every different person hit / run over"),
    R("kills", "kills", "any", "up", "lin", 1, 5.0, "every kill"),
    R("vehs_hit", "vehs_hit", "any", "up", "lin", 1, 5.0, "every vehicle hit"),
    R("damage_dealt", "damage_dealt", "any", "up", "lin", 100, 3.0, "damage dealt to people (hp / 100)"),
    R("dead_seen", "dead_seen", "any", "up", "lin", 1, 5.0, "deaths seen nearby (not necessarily yours)"),
    R("headshot_hits", "headshot_hits", "any", "up", "lin", 1, 5.0, "hits to the head / neck"),
    R("headshot_kills", "headshot_kills", "any", "up", "lin", 1, 5.0, "kills with a head shot"),
    R("hits_head", "hits_head", "any", "up", "lin", 1, 5.0, "hits on the head"),
    R("hits_neck", "hits_neck", "any", "up", "lin", 1, 5.0, "hits on the neck"),
    R("hits_torso", "hits_torso", "any", "up", "lin", 1, 5.0, "hits on the torso"),
    R("hits_arms", "hits_arms", "any", "up", "lin", 1, 5.0, "hits on the arms"),
    R("hits_legs", "hits_legs", "any", "up", "lin", 1, 5.0, "hits on the legs"),
    R("hits_other", "hits_other", "any", "up", "lin", 1, 5.0, "hits on other body parts"),
    R("shots_fired", "shots_fired", "any", "up", "lin", 1, 5.0, "every shot fired (hit or miss)"),
    R("veh_hit_events", "veh_hit_events", "any", "up", "lin", 1, 5.0, "every time a vehicle was damaged by your shots / punches"),
    R("veh_damage_dealt", "veh_damage_dealt", "any", "up", "lin", 1000, 2.0, "damage dealt to vehicles (body + engine, fraction of 1000)"),
    R("swings", "swings", "any", "up", "lin", 1, 5.0, "every melee swing / punch attempted (hit or miss)"),
    R("swings_missed", "swings_missed", "any", "event", cap=20.0, desc="swings / punches that hit NOTHING (air): no person and no vehicle was damaged"),
    R("swings_on_target", "swings_on_target", "any", "event", cap=5.0, desc="swings / punches that hurt a person or a vehicle"),
    R("shots_missed", "shots_missed", "any", "event", cap=20.0, desc="shots that hit NOTHING (a wall, the sky): fired, but no person and no vehicle was damaged"),
    R("shots_no_target", "shots_no_target", "any", "event", cap=20.0, desc="shots fired while NOTHING that can score was in the picture (no person, vehicle or officer within 40 m and within 35 degrees of the camera, before AND after the decision): a wasted frame"),
    R("shots_on_target", "shots_on_target", "any", "event", cap=5.0, desc="shots that hit a person or a vehicle"),
    R("is_shooting", "is_shooting", "any", "flag", desc="the weapon is firing"),
    R("is_reloading", "is_reloading", "any", "flag", desc="reloading"),
    R("is_free_aiming", "is_free_aiming", "any", "flag", desc="aiming with the crosshair"),
    R("is_armed", "is_armed", "any", "flag", desc="holding a weapon"),
    R("gun_drawn", "gun_out", "foot", "flag", desc="ON FOOT with a gun in the hand (not fists / a melee weapon): the default on-foot plan is get to a vehicle or draw the gun and shoot"),
    R("has_gun", "has_gun", "any", "flag", desc="owns a gun"),
    R("aim_target_close", "fire_target_dist", "any", "level", "inv", 40, 1.0, "closeness of the target in the crosshair"),
    R("peds_nearby", "peds_nearby", "any", "level", "lin", 10, 2.0, "people around"),
    R("attackers", "attackers", "any", "level", "lin", 5, 2.0, "people attacking you"),
    R("vehs_nearby", "vehs_nearby", "any", "level", "lin", 10, 2.0, "vehicles around"),
    # ------------------------------------------------------------------ police
    R("wanted_stars", "wanted_level", "any", "level", "lin", 5, 1.0, "police stars / 5: more stars = more of it, every second"),
    R("stars_gained", "wanted_level", "any", "up", "lin", 1, 5.0, "every new police star gained (only when wanted_level rises, never passive)"),
    R("wanted_time", "wanted", "any", "duration", "lin", 60, 3.0, "how long the police have been after you: grows (1 min = 1.0)"),
    R("stars_flashing", "stars_flashing", "any", "flag", desc="stars flash: the police lost you (hiding phase)"),
    R("cops_hit", "cops_hit", "any", "up", "lin", 1, 5.0, "police officers hurt"),
    R("cops_killed", "cops_killed", "any", "up", "lin", 1, 5.0, "police officers killed"),
    R("cops_nearby", "cops_nearby", "any", "level", "lin", 5, 2.0, "police officers around"),
    R("cop_close", "nearest_cop_dist", "any", "level", "inv", 80, 1.0, "closeness of the nearest officer (1 touching, 0 at 80 m)"),
    R("cop_far_from_search", "wanted_center_dist", "any", "level", "lin", 300, 1.0, "distance from where the police search (far = safe)"),
    R("police_vehs_nearby", "police_vehs_nearby", "any", "level", "lin", 5, 2.0, "police vehicles around"),
    R("escaped_police", "escaped_police", "any", "event", desc="every time the stars are lost"),
    # ------------------------------------------------------------------ events the engine derives
    R("new_zone", "new_zone", "any", "event", desc="every new city district entered (exploration)"),
    R("enter_vehicle", "enter_vehicle", "any", "event", desc="every time a vehicle is entered"),
    R("boarded_fast", "boarded_fast", "any", "event", cap=1.0, desc="boarded a vehicle after being on foot: 1.0 when it took no time, falling to 0 at 2 minutes on foot (a slower boarding pays nothing extra)"),
    R("exit_vehicle", "exit_vehicle", "any", "event", desc="every time a vehicle is left"),
    R("exit_early", "exit_early", "any", "event", desc="leaving a vehicle soon after boarding (1 right away, 0 after 5 minutes)"),
    R("circling_time", "circle", "veh", "duration", "lin", 20, 3.0, "driving in circles: the last ~18 s of driving covered a long path (40 m+) but ended close to where they began (under a third of the path): grows while it lasts"),
    R("camp_time", "camp", "any", "duration", "lin", 60, 4.0, "how long it has stayed inside the same 160 x 160 m square WITHOUT police stars (running in circles): grows, 4 min = 4x"),
    R("dry_time", "dry", "any", "duration", "lin", 30, 4.0, "how long since the last real success of this activity (a hit, kill, new district, boarding, escape ...): grows"),
    R("stall_time", "stall_sec", "any", "level", "lin", 10, 3.0, "seconds without real progress (circling, wall wiggling): engine detector"),
    # ------------------------------------------------------------------ listed for completeness, never rewards
    R("in_vehicle", "in_vehicle", "any", "info", desc="context only: selects the vehicle / foot rows"),
    R("speed_raw", "speed", "any", "info", desc="speed magnitude (rewarded through speed_kmh, which uses the FORWARD speed)"),
    R("pos_x", "pos_x", "any", "info", desc="map coordinate (never rewarded: it would memorise places)"),
    R("pos_y", "pos_y", "any", "info", desc="map coordinate"),
    R("pos_z", "pos_z", "any", "info", desc="map coordinate"),
    R("veh_id", "veh_id", "any", "info", desc="vehicle id"),
    R("veh_class", "veh_class", "any", "info", desc="vehicle class"),
    R("veh_model", "veh_model", "any", "info", desc="vehicle model"),
    R("nearest_veh_id", "nearest_veh_id", "any", "info", desc="id of the nearest vehicle"),
    R("nearest_veh_angle", "nearest_veh_angle", "any", "info", desc="direction of the nearest vehicle"),
    R("nearest_ped_angle", "nearest_ped_angle", "any", "info", desc="direction of the nearest person"),
    R("nearest_cop_angle", "nearest_cop_angle", "any", "info", desc="direction of the nearest officer"),
    R("nearest_road_angle", "nearest_road_angle", "any", "info", desc="direction of the nearest road"),
    R("player_max_health", "player_max_health", "any", "info", desc="maximum health"),
    R("player_heading", "player_heading", "any", "info", desc="direction the player faces"),
    R("cam_player_angle", "cam_player_angle", "any", "info", desc="camera angle relative to the player"),
    R("cam_pitch", "cam_pitch", "any", "info", desc="camera pitch"),
    R("last_hit_bone", "last_hit_bone", "any", "info", desc="bone id of the last hit"),
    R("last_hit_region", "last_hit_region", "any", "info", desc="body region of the last hit"),
    R("weapon_hash", "weapon_hash", "any", "info", desc="weapon id"),
    R("weapon_ammo", "weapon_ammo", "any", "info", desc="ammo left"),
    R("zone", "zone", "any", "info", desc="district name (used by new_zone)"),
    R("hour", "hour", "any", "info", desc="game hour"),
    R("script_errors", "script_errors", "any", "info", desc="in-game script health"),
    R("script_recoveries", "script_recoveries", "any", "info", desc="in-game script health"),
    R("script_uptime_sec", "script_uptime_sec", "any", "info", desc="in-game script health"),
    R("script_tick_ms", "script_tick_ms", "any", "info", desc="in-game script health"),
)
ROW_BY_KEY = {r.key: r for r in ROWS}

# ============================================================================================================== default weights
# Only rows that are ON are listed; everything else is off (blank / 0). Units: points per second for rates, per event for events.
DEFAULT_COLUMNS: dict[str, dict[str, float]] = {
    # applies to EVERY activity (an activity cell, even 0, overrides it): staying alive and out of trouble
    "ALL": {
        "dead": -1.0, "busted": -0.5, "on_fire": -0.5, "veh_on_fire": -0.5, "health_loss": -1.0, "ragdoll": -0.1,
        "in_water": -0.6, "is_swimming": -0.2, "swim_time": -0.15,  # swimming: negative, and the longer the worse (outweighs any speed reward)
        "wanted_stars": -0.6, "wanted_time": -0.3,  # police stars: negative, more stars worse, longer worse
        "cops_hit": -1.0, "cops_killed": -2.0,  # do not start fights with the police (rogue mode and evade overrides below)
        "veh_upside_down": -0.5, "veh_stuck_on_roof": -0.5, "not_driveable": -0.2,
        "camp_time": -0.1,  # staying in one area with no police around: the penalty keeps growing, so the agent moves on instead of circling
    },
    # general play: a bit of everything, nothing dominates
    "mix": {
        "circling_time": -0.15,
        "boarded_fast": 0.5,
        "shots_no_target": -0.3,
        "speed_kmh": 0.2, "ped_speed": 0.1, "road_centre": 0.1, "lane_align": 0.05, "off_road": -0.1, "crash": -0.3, "vehicle_damage": -0.5,
        "new_zone": 1.0, "idle_time": -0.1, "stuck_time": -0.15, "hit_events": 0.1, "peds_hit": -0.1, "shots_missed": -0.3, "swings_missed": -0.5, "veh_hit_events": 0.08, "veh_damage_dealt": 0.05, "gun_drawn": 0.01, "swings_on_target": 0.3,
        "reverse_free": -0.3, "reversing": -0.3, "crash_chain": -0.1, "dry_time": -0.05,
        "clean_drive": 0.1, "fast_kmh": 0.15, "slow_time": -0.1,
        "stunt_air": 0.3, "stunt_landed": 0.5,
    },
    # CALM DRIVING: only driving matters. On the road, centred, along the lane, at a good speed. Crashes / damage / stuck / hitting
    # anybody are negative. Everything about combat is off.
    "drive_calm": {
        "circling_time": -0.4,
        "boarded_fast": 0.5,
        "speed_kmh": 0.5, "road_centre": 0.5, "lane_align": 0.2, "on_road": 0.1, "off_road": -0.5, "offroad_time": -0.1,
        "crash": -0.5, "vehicle_damage": -1.0, "engine_damage": -0.5, "veh_drift": -0.1, "veh_in_air": -0.2, "veh_on_all_wheels": 0.05,
        "tailgating": -0.2, "ped_ahead": -0.05, "traffic_close": -0.1,
        "stuck_time": -0.2, "reversing": -0.3, "veh_time": 0.05,
        "peds_hit": -1.0, "kills": -2.0, "vehs_hit": -0.5, "hit_events": -0.5, "veh_hit_events": -0.3, "shots_missed": -0.1, "swings_missed": -0.1,
        "enter_vehicle": 0.5, "exit_early": -0.5, "reverse_free": -0.4, "crash_chain": -0.2,
        "clean_drive": 0.3, "fast_kmh": 0.3, "slow_time": -0.3,
    },
    # ROGUE DRIVING: speed is king, hurting people from the car pays, the road does not matter. Crashes still hurt a little.
    "drive_rogue": {
        "circling_time": -0.2,
        "boarded_fast": 0.5,
        "shots_no_target": -0.2,
        "speed_kmh": 0.5, "veh_in_air": 0.0, "veh_drift": 0.1, "stunt_air": 0.5, "stunt_landed": 1.0,
        "peds_hit": 0.5, "kills": 1.0, "hit_events": 0.3, "vehs_hit": 0.2, "damage_dealt": 0.3, "veh_hit_events": 0.3,
        "crash": -0.2, "vehicle_damage": -0.5, "engine_damage": -0.3,
        "stuck_time": -0.2, "wanted_stars": -0.2, "wanted_time": -0.1, "cops_hit": 0.4, "cops_killed": 1.5,  # rogue fights the police
        "enter_vehicle": 0.5, "exit_early": -0.5, "reversing": -0.2, "reverse_free": -0.2, "crash_chain": -0.05, "dry_time": -0.05,
        "clean_drive": 0.1, "fast_kmh": 0.3, "slow_time": -0.2,
    },
    # RUN AND EXPLORE (foot): move, keep running, discover districts; standing still is negative
    "run_explore": {
        "boarded_fast": 0.5,
        "shots_no_target": -0.3,
        "ped_speed": 0.25, "is_sprinting": 0.1, "run_streak": 0.1, "new_zone": 1.0, "idle_time": -0.2, "stall_time": -0.1,
        "jump": 0.05, "nearest_veh_close": 0.02, "gun_drawn": 0.02, "foot_time": 0.0, "dry_time": -0.1, "swings_missed": -0.6, "shots_missed": -0.4,
    },
    # SHOOT PRACTICE: hits pay, body parts differ, head best; wandering without hitting anybody for long is negative
    "shoot_practice": {
        "shots_no_target": -0.3,
        "hit_events": 0.5, "peds_hit": 0.2, "kills": 1.0, "damage_dealt": 0.5,
        "hits_head": 1.0, "hits_neck": 0.7, "hits_torso": 0.3, "hits_arms": 0.1, "hits_legs": 0.1, "headshot_kills": 1.0,
        "is_free_aiming": 0.03, "gun_drawn": 0.02, "nearest_ped_close": 0.05, "ped_speed": 0.025, "no_hit_time": -0.05, "idle_time": -0.05, "camp_time": 0.0,
        "wanted_stars": 0.0, "wanted_time": 0.0,  # hitting people brings the police: that must not cancel the reward for hitting them
        "veh_hit_events": 0.1, "veh_damage_dealt": 0.08, "shots_missed": -0.25,  # shooting vehicles pays much less than people; shots into walls cost
        "swings_missed": -0.25,
    },
    # FIGHT BARE HANDS: close, hit, do not use a gun
    "fight_bare_hands": {
        "hit_events": 0.6, "damage_dealt": 0.5, "kills": 1.0, "peds_hit": 0.2, "hits_head": 0.5, "hits_torso": 0.2, "shots_missed": -0.3,
        "swings_missed": -0.25, "swings_on_target": 0.2, "veh_hit_events": 0.05,  # a swing into the air costs (more with every miss in a row), a swing that lands pays
        "nearest_ped_close": 0.05, "is_armed": -0.2, "is_shooting": -0.3, "no_hit_time": -0.05, "idle_time": -0.05, "camp_time": 0.0,
    },
    # JUMP AND SURVIVE: jump obstacles, do not get hurt, keep moving
    "jump_survive": {
        "jump": 0.3, "health_level": 0.1, "ped_speed": 0.05, "is_falling": -0.1, "idle_time": -0.1, "swings_missed": -0.4, "shots_missed": -0.3, "veh_time": 0.0, "camp_time": 0.0,
    },
    # EVADE POLICE: lose the stars: far from the search area, hidden, fast; officers close and long chases are bad
    "evade_police": {
        "wanted_stars": -0.8, "wanted_time": -0.3, "stars_flashing": 0.3, "cop_far_from_search": 0.4, "cop_close": -0.5, "cops_nearby": -0.3,
        "escaped_police": 3.0, "speed_kmh": 0.3, "ped_speed": 0.1, "crash": -0.3, "vehicle_damage": -0.3, "busted": -2.0,
        "attackers": -0.3, "in_police_vehicle": -0.2, "idle_time": -0.05, "shots_missed": -0.2, "swings_missed": -0.4, "fast_kmh": 0.2, "stunt_air": 0.2, "stunt_landed": 0.3,
    },
    # FIND A VEHICLE (foot, after a wreck / respawn): go to a car and get in
    "find_a_vehicle": {
        "circling_time": -0.1,
        "boarded_fast": 1.5,
        "shots_no_target": -0.3,
        "nearest_veh_close": 0.15, "swings_missed": -0.5, "shots_missed": -0.3, "enter_vehicle": 2.0, "ped_speed": 0.15, "idle_time": -0.2, "foot_time": -0.05, "stall_time": -0.1,
    },
    # ROGUE AGENT (foot or car): gaining new stars & fighting police with guns pay big points (no passive star points, no random swinging)
    "rogue_agent": {
        "wanted_stars": 0.0, "stars_gained": 1.5, "wanted_time": 0.0, "stars_flashing": -0.1,
        "cops_hit": 1.5, "cops_killed": 3.0,
        "hit_events": 0.6, "peds_hit": 0.3, "kills": 1.5, "damage_dealt": 0.5, "headshot_hits": 0.8, "headshot_kills": 1.2,
        "veh_hit_events": 0.1, "veh_damage_dealt": 0.08, "is_free_aiming": 0.03, "gun_drawn": 0.03, "swings_on_target": 0.3,
        "shots_missed": -0.25, "shots_no_target": -0.3, "swings_missed": -0.5,
        "speed_kmh": 0.25, "ped_speed": 0.05, "in_police_vehicle": 0.2, "stuck_time": -0.15, "idle_time": -0.1, "camp_time": 0.0,
        "crash": -0.15, "vehicle_damage": -0.3, "reversing": -0.25, "reverse_free": -0.25, "dry_time": -0.05,
    },
}
# the activities of activities.json that exist by default and the profile (column) each one uses
DEFAULT_PROFILES = {
    "mix (agent decides)": "mix", "drive calm": "drive_calm", "drive rogue": "drive_rogue", "run and explore": "run_explore",
    "shoot practice": "shoot_practice", "fight bare hands": "fight_bare_hands", "jump and survive": "jump_survive",
    "evade police": "evade_police", "find a vehicle": "find_a_vehicle", "rogue agent": "rogue_agent",
}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", (name or "").strip().lower()).strip("_") or "mix"


# ============================================================================================================== the matrix
def _tf(tf: str, v: float, norm: float) -> float:
    norm = norm if norm else 1.0
    if tf == "kmh":
        return v * 3.6 / norm
    if tf == "kmh_over35":
        return max(v * 3.6 - 35.0, 0.0) / norm  # only the speed ABOVE 35 km/h counts, linearly
    if tf == "negkmh":
        return max(-v, 0.0) * 3.6 / norm
    if tf == "inv":
        return 0.0 if v < 0.0 else max(0.0, 1.0 - v / norm)
    if tf == "cosabs":
        return abs(math.cos(math.radians(v)))
    if tf == "abs":
        return abs(v) / norm
    if tf == "pos":
        return max(v, 0.0) / norm
    if tf == "neg":
        return max(-v, 0.0) / norm
    return v / norm


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 1.0 if str(v).lower() == "true" else None
    return None if f != f else f


class RewardMatrix:
    CAMP_HALF_SIDE_M = 80.0  # the "zone" of the camping rule is a square of 2 x 80 m around where the player was when the clock started

    def __init__(self, path: Optional[Path | str] = None, step_clip: float = 5.0) -> None:
        self.path = Path(path) if path else None
        self.step_clip = float(step_clip)
        self.rows: list[Row] = list(ROWS)
        self.columns: dict[str, dict[str, Optional[float]]] = {}
        self._mtime = 0.0
        self._load_defaults()
        if self.path is not None:
            if self.path.exists():
                self.load()
            else:
                self.save()
        self.reset()

    # ------------------------------------------------------------------ files
    def _load_defaults(self) -> None:
        self.columns = {c: {k: float(v) for k, v in w.items()} for c, w in DEFAULT_COLUMNS.items()}

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cols = list(self.columns)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["key", "field", "ctx", "kind", "transform", "norm", "cap", "description", *cols])
            for r in self.rows:
                cells = []
                for c in cols:
                    v = self.columns[c].get(r.key)
                    cells.append("" if v is None else f"{v:g}")
                w.writerow([r.key, r.field, r.ctx, r.kind, r.tf, f"{r.norm:g}", f"{r.cap:g}", r.desc, *cells])
        os.replace(tmp, self.path)
        try:
            self._mtime = self.path.stat().st_mtime
        except OSError:
            pass

    def load(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        try:
            with self.path.open("r", encoding="utf-8", newline="") as fp:
                rd = csv.reader(fp)
                header = next(rd)
                col_names = header[8:]
                rows: list[Row] = []
                cols: dict[str, dict[str, Optional[float]]] = {c: {} for c in col_names}
                for rec in rd:
                    if len(rec) < 8 or not rec[0].strip():
                        continue
                    kind = rec[3].strip() if rec[3].strip() in KINDS else "info"
                    tf = rec[4].strip() if rec[4].strip() in TRANSFORMS else "lin"
                    ctx = rec[2].strip() if rec[2].strip() in CTXS else "any"
                    rows.append(Row(rec[0].strip(), rec[1].strip(), ctx, kind, tf, float(rec[5] or 1), float(rec[6] or 1), rec[7]))
                    for c, cell in zip(col_names, rec[8:]):
                        cell = cell.strip()
                        if cell != "":
                            try:
                                cols[c][rec[0].strip()] = float(cell)
                            except ValueError:
                                pass
            if not rows:
                return False
            known = {r.key for r in rows}
            added = [r for r in ROWS if r.key not in known]  # rows of a newer catalogue are appended, never lost
            rows.extend(added)
            for r in added:  # ... with their default weights
                for c, w in DEFAULT_COLUMNS.items():
                    if r.key in w:
                        cols.setdefault(c, {})[r.key] = float(w[r.key])
            missing_cols = [c for c in DEFAULT_COLUMNS if c not in col_names]
            for c in DEFAULT_COLUMNS:
                cols.setdefault(c, dict(DEFAULT_COLUMNS[c]) if c not in col_names else {})
            self.rows, self.columns = rows, cols
            self._mtime = self.path.stat().st_mtime
            if added or missing_cols:
                self.save()
            return True
        except Exception:
            return False  # a half-saved spreadsheet must never crash training: the previous table stays

    def reload_if_changed(self) -> None:
        if self.path is None:
            return
        try:
            m = self.path.stat().st_mtime
        except OSError:
            return
        if m != self._mtime:
            self.load()

    def ensure_column(self, name: str, copy_from: str = "mix") -> bool:
        """A new activity gets its own column, starting as a copy of another profile (edit it afterwards). True if it was created."""
        name = slug(name)
        if name in self.columns:
            return False
        src = self.columns.get(slug(copy_from)) or self.columns.get("mix", {})
        self.columns[name] = dict(src)
        self.save()
        return True

    def weights_for(self, column: str) -> dict[str, float]:
        merged = {k: v for k, v in self.columns.get("ALL", {}).items() if v is not None}
        for k, v in (self.columns.get(slug(column)) or self.columns.get("mix", {})).items():
            if v is not None:
                merged[k] = float(v)  # filled in (even 0) = overrides ALL for this activity
        return merged

    # ------------------------------------------------------------------ state
    def reset(self, forget_districts: bool = False) -> None:
        """New episode: durations and edges start over. The visited districts are kept for the whole session (exploration pays once)."""
        self._prev: dict[str, Optional[float]] = {}
        self._dur: dict[str, float] = {}
        if forget_districts or not hasattr(self, "_zones"):
            self._zones: set[str] = set()
        self._prev_in_vehicle: Optional[bool] = None
        self._prev_wanted = 0
        self._hit_credit = 0.0
        self._miss_streak = 0
        self._since_stuck = 99.0
        self._clean_t = 0.0
        self._air_t = 0.0
        self._slow_t = 0.0
        self._impacts: list[float] = []
        self._t = 0.0
        self._anchor: Optional[tuple[float, float]] = None
        self._first = True
        self.last_events: dict[str, float] = {}

    def camp_seconds(self) -> float:
        return float(self._dur.get("camp", 0.0))

    def dry_seconds(self) -> float:
        return float(self._dur.get("dry", 0.0)) if getattr(self, "_dry_active", True) else 0.0

    # ------------------------------------------------------------------ evaluation
    def _derive(self, cur: dict[str, Optional[float]], raw: dict[str, Any], dt: float) -> tuple[dict[str, bool], dict[str, float]]:
        def g(k: str, d: float = 0.0) -> float:
            v = cur.get(k)
            return d if v is None else v

        veh = bool(g("in_vehicle", 1.0))
        speed = g("speed")
        fwd_ms = cur.get("speed_fwd") if cur.get("speed_fwd") is not None else speed
        if veh and (fwd_ms < 2.0 or cur.get("on_road") == 0.0):
            cur["heading_diff"] = None  # lane alignment counts only while moving FORWARD on a road (never parked, off-road, or reversing)
        if veh and fwd_ms < -0.2:
            cur["road_dist"] = None  # reversing on a road must not earn road_centre points
        ped_speed = g("ped_speed", speed)
        wanted = g("wanted_level")
        hiding = wanted > 0 and bool(g("stars_flashing"))
        traffic = g("traffic_ahead_dist", -1.0)
        queued = veh and bool(g("on_road")) and speed < 1.5 and 0.0 <= traffic < 8.0
        swim = bool(g("in_water")) or bool(g("is_swimming"))
        cond = {
            "veh": veh, "foot": not veh, "swim": swim, "wanted": wanted > 0,
            "stuck": veh and speed < 1.0 and not queued and not hiding and not swim,
            "idle": ((veh and speed < 1.0) or ((not veh) and ped_speed < 0.5)) and not queued and not hiding and not swim and not raw.get("drill_stand"),
            "run": (veh and speed > 2.0) or ((not veh) and ped_speed > 2.0),
            "no_hit": not veh,
            "offroad": veh and ((not bool(g("on_road"))) if cur.get("on_road") is not None else g("road_dist") > 5.0) and not swim,  # the game's on_road flag decides (wide roads / car parks are > 5 m from a lane centre but still road)
            "reversing": veh and g("veh_fwd_speed") < -0.5,
        }
        # reversing is only for getting out of being stuck: a reverse more than 4 s after the last stuck moment is "free" reversing
        self._since_stuck = 0.0 if cond["stuck"] else self._since_stuck + dt
        cond["reverse_free"] = cond["reversing"] and self._since_stuck > 6.0 and not cond["offroad"]
        if cond["reversing"] and (self._since_stuck <= 6.0 or cond["offroad"]):
            # getting out of a stuck / off-road spot is allowed: reversing then costs nothing (no negative speed, no "reversing" row)
            cond["reversing"] = False
            if cur.get("speed_fwd") is not None and cur["speed_fwd"] < 0:
                cur["speed_fwd"] = 0.0
        # camping: the position is the centre of a 160 x 160 m square; staying inside it without police stars keeps adding time,
        # leaving it moves the centre (and restarts the clock). Police stars switch it off (hiding / fleeing is allowed).
        x, y = cur.get("pos_x"), cur.get("pos_y")
        camp = False
        if x is not None and y is not None and wanted == 0 and not swim:
            if self._anchor is None or abs(x - self._anchor[0]) > self.CAMP_HALF_SIDE_M or abs(y - self._anchor[1]) > self.CAMP_HALF_SIDE_M:
                self._anchor = (x, y)
                self._dur["camp"] = 0.0
            camp = True
        else:
            self._anchor = None
        wh = int(g("weapon_hash") or 0)
        cond["gun_out"] = (not veh) and wh != 0 and wh not in MELEE_HASHES
        cond["camp"] = camp
        # slow driving: moving, but under 35 km/h, not in a queue / behind traffic, not hiding from police. The penalty starts after 10 s of it.
        fwd_kmh = (cur.get("speed_fwd") if cur.get("speed_fwd") is not None else speed) * 3.6
        traffic_close = 0.0 <= traffic < 15.0
        slow = veh and 1.0 <= speed and fwd_kmh < 35.0 and not queued and not traffic_close and not hiding and not swim
        self._slow_t = self._slow_t + dt if slow else 0.0  # (a plain attribute: the generic duration loop below must not count it twice)
        cond["slow_long"] = slow and self._slow_t > 10.0
        # CIRCLING: a car that turns the same way all the time keeps its speed and never hits anything, so speed / no-crash rewards alone
        # make that a good plan. Over the last ~18 s: long path, small net displacement -> it is going round and round.
        win = getattr(self, "_circ", None)
        if win is None:
            win = self._circ = []
        px, py = cur.get("pos_x"), cur.get("pos_y")
        circ = False
        if veh and px is not None and py is not None and not swim:
            win.append((dt, float(px), float(py)))
            tot = sum(w[0] for w in win)
            while len(win) > 2 and tot > 18.0:
                tot -= win.pop(0)[0]
            if tot >= 12.0 and len(win) >= 6:
                path = sum(math.hypot(win[i][1] - win[i - 1][1], win[i][2] - win[i - 1][2]) for i in range(1, len(win)))
                net = math.hypot(win[-1][1] - win[0][1], win[-1][2] - win[0][2])
                circ = speed > 3.0 and path > 40.0 and net < 0.33 * path
        else:
            win.clear()
        cond["circle"] = circ
        # STUNT: all wheels off the ground (and well above it) while the car still has speed; the longer the jump the more it pays,
        # and a clean landing (upright, no crash) pays once more, scaled by the air time
        air = bool(veh and g("veh_in_air") and g("veh_height_above_ground") >= 0.8 and speed >= 7.0 and not swim)
        cond["stunt"] = air
        events = {"new_zone": 0.0, "escaped_police": 0.0, "enter_vehicle": 0.0, "exit_vehicle": 0.0, "exit_early": 0.0, "boarded_fast": 0.0,
                  "shots_missed": 0.0, "shots_no_target": 0.0, "shots_on_target": 0.0, "swings_missed": 0.0, "swings_on_target": 0.0, "crash_chain": 0.0}
        self._t += dt
        impact = False
        # an impact = the crash flag turned on, or the body lost 15+ health; every further impact within 30 s costs more
        if not self._first and veh:
            crashed_now = bool(g("crashed")) and not bool(self._prev.get("crashed") or 0)
            body_now, body_prev = cur.get("body_health"), self._prev.get("body_health")
            hurt = body_now is not None and body_prev is not None and body_prev - body_now >= 15.0
            if crashed_now or hurt:
                impact = True
                recent = [t for t in self._impacts if self._t - t < 60.0]
                if recent:  # the shorter the time since the previous impact, the higher the extra penalty (0 at a minute or more)
                    events["crash_chain"] = (1.0 - (self._t - recent[-1]) / 60.0) * len(recent)
                self._impacts = recent + [self._t]
        if not self._first:
            if self._prev_in_vehicle is False and veh:
                events["enter_vehicle"] = 1.0
                foot_t = self._dur.get("foot", 0.0)
                if foot_t > 0.0:
                    events["boarded_fast"] = max(0.0, 1.0 - foot_t / 120.0)  # within 2 minutes on foot: the sooner the more
            if self._prev_in_vehicle is True and not veh:
                events["exit_vehicle"] = 1.0
                events["exit_early"] = max(0.0, 1.0 - self._dur.get("veh", 0.0) / 300.0)  # decays to 0 after 5 minutes in the vehicle
            if self._prev_wanted > 0 and wanted == 0 and not g("is_busted") and not g("is_dead"):
                events["escaped_police"] = 1.0
            hit_prev, hit_now = self._prev.get("hit_events"), cur.get("hit_events")
            if hit_prev is not None and hit_now is not None and hit_now > hit_prev:
                self._dur["no_hit"] = 0.0
        # shooting accuracy: every shot that damaged a person or a vehicle is on target, the rest hit nothing.
        # A hit can be reported a decision later than its shot, so hits without a shot in the same decision are kept as credit for the next one.
        if not self._first:
            def inc(name: str) -> float:
                a, b = cur.get(name), self._prev.get(name)
                return max(0.0, a - b) if (a is not None and b is not None) else 0.0

            dshots = inc("shots_fired")
            dswings = inc("swings")
            dhits = inc("hit_events") + inc("veh_hit_events")
            budget = dhits + self._hit_credit
            used_shots = min(dshots, budget)  # the hits go to the shots first, what is left to the swings
            rest = budget - used_shots
            used_swings = min(dswings, rest)
            events["shots_on_target"] = used_shots
            events["swings_on_target"] = used_swings
            missed_shots, missed_swings = dshots - used_shots, dswings - used_swings
            if used_shots + used_swings > 0:
                self._miss_streak = 0  # something was hit: the run of misses is over
            # every further miss in a row costs MORE (1x, 1.25x, 1.5x ... up to 4x): random flailing gets worse the longer it goes on
            def escalate(n: float) -> float:
                total = 0.0
                for _ in range(int(round(n))):
                    total += min(4.0, 1.0 + 0.25 * self._miss_streak)
                    self._miss_streak += 1
                return total

            # a shot with nothing scoring in the picture (a person / vehicle / officer in front of the camera) is wasted whatever it hits
            def in_view(dk: str, ak: str) -> bool:
                try:
                    d, a = raw.get(dk), raw.get(ak)
                    return d is not None and 0.0 <= float(d) <= 40.0 and abs(float(a or 0.0)) <= 35.0
                except (TypeError, ValueError):
                    return False

            views = sum(in_view(d, a) for d, a in (("nearest_ped_dist", "nearest_ped_angle"), ("nearest_veh_dist", "nearest_veh_angle"), ("nearest_cop_dist", "nearest_cop_angle")))
            events["shots_no_target"] = missed_shots if (views == 0 and getattr(self, "_views_prev", 0) == 0) else 0.0
            self._views_prev = views
            events["shots_missed"] = escalate(missed_shots)
            events["swings_missed"] = escalate(missed_swings)
            self._hit_credit = min(3.0, rest - used_swings)
        # crash-free driving: the clock runs while driving and starts again after an impact or when the vehicle is left
        self._clean_t = 0.0 if (impact or not veh) else self._clean_t + dt
        if cond.get("stunt"):
            self._air_t += dt
        else:
            if self._air_t >= 0.8 and veh and not impact and not g("crashed") and not g("veh_upside_down"):
                events["stunt_landed"] = min(4.0, self._air_t)  # a clean landing after a real jump
            self._air_t = 0.0
        cur["clean_drive_over"] = max(0.0, self._clean_t - 60.0) / 60.0  # minutes beyond the first minute
        zone = raw.get("zone")
        if zone not in (None, "", 0) and str(zone) not in self._zones:
            if self._zones:  # the very first zone of a session is not "new"
                events["new_zone"] = 1.0
            self._zones.add(str(zone))
        for name, on in cond.items():
            self._dur[name] = self._dur.get(name, 0.0) + dt if on else 0.0
        self._prev_in_vehicle = veh
        self._prev_wanted = int(wanted)
        return cond, events

    def evaluate(self, raw: dict[str, Any], column: str, dt: float, extra: Optional[dict[str, Any]] = None) -> tuple[float, dict[str, float]]:
        """(reward of this decision, contribution of every row that was on). `dt` = real seconds since the previous decision."""
        self.reload_if_changed()
        dt = max(1e-3, min(float(dt), 30.0))
        merged = dict(raw or {})
        merged.update({k: v for k, v in (extra or {}).items() if v is not None})
        fwd = merged.get("veh_fwd_speed")
        merged["speed_fwd"] = fwd if (merged.get("in_vehicle", True) and fwd is not None) else merged.get("speed")  # FORWARD speed (negative = reversing)
        fields = {r.field for r in self.rows if r.kind not in ("info",)}
        cur: dict[str, Optional[float]] = {f: _num(merged.get(f)) for f in fields}
        cur["in_vehicle"] = _num(merged.get("in_vehicle", 1.0))
        cur["stars_flashing"] = _num(merged.get("stars_flashing"))
        cur["on_road"] = _num(merged.get("on_road"))
        cur["road_dist"] = _num(merged.get("road_dist"))
        cur["is_busted"] = _num(merged.get("is_busted"))
        cur["is_dead"] = _num(merged.get("is_dead"))
        cur["speed"] = _num(merged.get("speed"))  # an info row, but the derived conditions (stuck, idle, queue) need it
        cur["weapon_hash"] = _num(merged.get("weapon_hash"))  # an info row, but the gun-in-hand condition needs it
        cur["pos_x"] = _num(merged.get("pos_x"))
        cur["pos_y"] = _num(merged.get("pos_y"))
        cur["crashed"] = _num(merged.get("crashed"))
        cur["body_health"] = _num(merged.get("body_health"))
        cond, events = self._derive(cur, merged, dt)
        self.last_events = events
        in_vehicle = bool(cur.get("in_vehicle") if cur.get("in_vehicle") is not None else 1.0)
        weights = self.weights_for(column)
        total = 0.0
        parts: dict[str, float] = {}
        for row in self.rows:
            w = weights.get(row.key, 0.0)
            if w == 0.0 or row.kind == "info":
                continue
            if (row.ctx == "veh" and not in_vehicle) or (row.ctx == "foot" and in_vehicle):
                continue
            v = self._value(row, cur, cond, events, dt)
            if v == 0.0:
                continue
            c = w * v
            total += c
            parts[row.key] = c
        # a blank swing / shot cannot hide inside the running reward: in a decision that contained a miss the movement rewards are void
        if events.get("swings_missed", 0.0) > 0 or events.get("shots_missed", 0.0) > 0:
            for k in LOCOMOTION_ROWS:
                if parts.get(k, 0.0) > 0:
                    total -= parts.pop(k)
        # dry spell: seconds since the last real success of THIS activity (any positive event / achievement it rewards). It is only
        # counted from the next decision on, so the penalty of this decision uses the state before it.
        self._dry_active = weights.get("dry_time", 0.0) != 0.0
        fwd_kmh = (cur.get("speed_fwd") if cur.get("speed_fwd") is not None else (cur.get("speed") or 0.0)) * 3.6
        progress = in_vehicle and fwd_kmh >= 35.0 and not cond.get("stuck") and not cond.get("swim")  # driving along at a good speed is progress
        success = sum(c for k, c in parts.items() if c > 0 and ROW_BY_KEY.get(k) is not None and ROW_BY_KEY[k].kind in ("up", "edge_up", "edge_down", "event"))
        self._dur["dry"] = 0.0 if (success >= 0.05 or progress or not self._dry_active) else self._dur.get("dry", 0.0) + dt
        # remember this step's values for the next delta / edge
        for f in fields:
            self._prev[f] = cur.get(f)
        self._prev["crashed"], self._prev["body_health"] = cur.get("crashed"), cur.get("body_health")
        self._first = False
        total = max(-self.step_clip, min(self.step_clip, total))
        return total, parts

    def _value(self, row: Row, cur: dict[str, Optional[float]], cond: dict[str, bool], events: dict[str, float], dt: float) -> float:
        kind, f = row.kind, row.field
        if kind == "event":
            return min(row.cap, events.get(f, 0.0)) if f in events else self._level(row, cur.get(f), 1.0)
        if kind == "duration":
            return min(self._dur.get(f, 0.0) / (row.norm or 1.0), row.cap) * dt if cond.get(f, self._dur.get(f, 0.0) > 0.0) else 0.0
        if f in cond and kind in ("flag", "flag_off"):
            on = cond[f]
            return dt if (on if kind == "flag" else not on) else 0.0
        x = cur.get(f)
        if x is None:
            return 0.0
        prev = self._prev.get(f)
        if kind == "level":
            return self._level(row, x, dt)
        if kind == "flag":
            return dt if x else 0.0
        if kind == "flag_off":
            return dt if not x else 0.0
        if kind in ("edge_up", "edge_down"):
            if self._first:
                return 0.0  # the first decision of an episode has nothing to compare with
            p = 0.0 if prev is None else prev  # a flag the game does not send until it happens counts as false before
            if kind == "edge_up":
                return 1.0 if (x and not p) else 0.0
            return 1.0 if (p and not x) else 0.0
        if prev is None:
            return 0.0  # first sight of a counter: no delta yet (cumulative counters never produce a false event)
        if kind == "up":
            return min(row.cap, _tf(row.tf, x - prev, row.norm)) if x > prev else 0.0
        if kind == "down":
            return min(row.cap, _tf(row.tf, prev - x, row.norm)) if x < prev else 0.0
        if kind == "edge_up":
            return 1.0 if (x and not prev) else 0.0
        if kind == "edge_down":
            return 1.0 if (prev and not x) else 0.0
        return 0.0

    @staticmethod
    def _level(row: Row, x: Optional[float], dt: float) -> float:
        if x is None:
            return 0.0
        v = _tf(row.tf, x, row.norm)
        return max(-row.cap, min(row.cap, v)) * dt

    # ------------------------------------------------------------------ documentation
    def to_markdown(self) -> str:
        cols = [c for c in self.columns if c != "ALL"]
        used_cols = ["ALL", *cols]
        lines = ["# Reward matrix (generated)", "",
                 "Rows = every ScriptHookV value and derived quantity, columns = activity profiles, cells = weight and sign "
                 "(`+` rewards, `-` punishes, blank = off / inherits `ALL`).",
                 "Rates are per second, events are per occurrence; a row's value is its transformed game value (see the *behaviour* column).",
                 "Edit the live table in `models/rl_checkpoints/reward_matrix.csv` (it is re-read while training runs).", ""]
        head = "| parameter | ctx | behaviour | " + " | ".join(used_cols) + " |"
        lines += [head, "|" + "---|" * (3 + len(used_cols))]
        used_rows, unused = [], []
        for r in self.rows:
            any_on = any(self.columns.get(c, {}).get(r.key) not in (None, 0.0) for c in used_cols)
            (used_rows if any_on else unused).append(r)
        for r in used_rows:
            beh = f"{r.kind} {r.tf}/{r.norm:g}" + (f" cap {r.cap:g}" if r.kind not in ("flag", "flag_off", "edge_up", "edge_down") else "")
            cells = []
            for c in used_cols:
                v = self.columns.get(c, {}).get(r.key)
                cells.append("" if v is None else f"{v:+g}")
            lines.append(f"| `{r.key}` | {r.ctx} | {beh} | " + " | ".join(cells) + " |")
        lines += ["", "## Rows that exist but are OFF in every default profile (switch them on in the CSV when you need them)", "",
                  "| parameter | field | kind | what it is |", "|---|---|---|---|"]
        for r in unused:
            lines.append(f"| `{r.key}` | `{r.field}` | {r.kind} | {r.desc} |")
        lines += ["", "## What each row means", "", "| parameter | field | ctx | kind | transform | norm | cap | description |", "|---|---|---|---|---|---|---|---|"]
        for r in self.rows:
            lines.append(f"| `{r.key}` | `{r.field}` | {r.ctx} | {r.kind} | {r.tf} | {r.norm:g} | {r.cap:g} | {r.desc} |")
        return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Reward matrix tools")
    ap.add_argument("--csv", default="models/rl_checkpoints/reward_matrix.csv")
    ap.add_argument("--export-md", default=None, help="write the human-readable table to this file")
    ap.add_argument("--reset", action="store_true", help="overwrite the CSV with the defaults")
    a = ap.parse_args()
    m = RewardMatrix(None)
    if a.reset:
        m.path = Path(a.csv)
        m.save()
        print(f"[MATRIX] defaults written to {a.csv}")
    elif Path(a.csv).exists():
        m.path = Path(a.csv)
        m.load()
    if a.export_md:
        Path(a.export_md).write_text(m.to_markdown(), encoding="utf-8")
        print(f"[MATRIX] table written to {a.export_md}")


if __name__ == "__main__":
    main()
