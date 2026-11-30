# Reward matrix (generated)

Rows = every ScriptHookV value and derived quantity, columns = activity profiles, cells = weight and sign (`+` rewards, `-` punishes, blank = off / inherits `ALL`).
Rates are per second, events are per occurrence; a row's value is its transformed game value (see the *behaviour* column).
Edit the live table in `models/rl_checkpoints/reward_matrix.csv` (it is re-read while training runs).

| parameter | ctx | behaviour | ALL | mix | drive_calm | drive_rogue | run_explore | shoot_practice | fight_bare_hands | jump_survive | evade_police | find_a_vehicle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `speed_kmh` | veh | level kmh/100 cap 2 |  | +0.2 | +0.5 | +0.5 |  |  |  |  | +0.3 |  |
| `road_centre` | veh | level inv/6 cap 1 |  | +0.1 | +0.5 |  |  |  |  |  |  |  |
| `on_road` | veh | flag lin/1 |  |  | +0.1 |  |  |  |  |  |  |  |
| `off_road` | veh | flag lin/1 |  | -0.1 | -0.5 |  |  |  |  |  |  |  |
| `lane_align` | veh | level cosabs/1 cap 1 |  | +0.05 | +0.2 |  |  |  |  |  |  |  |
| `crash` | veh | edge_up lin/1 |  | -0.3 | -0.5 | -0.2 |  |  |  |  | -0.3 |  |
| `vehicle_damage` | veh | down lin/1000 cap 2 |  | -0.5 | -1 | -0.5 |  |  |  |  | -0.3 |  |
| `engine_damage` | veh | down lin/1000 cap 2 |  |  | -0.5 | -0.3 |  |  |  |  |  |  |
| `not_driveable` | veh | flag_off lin/1 | -0.2 |  |  |  |  |  |  |  |  |  |
| `veh_on_fire` | veh | flag lin/1 | -0.5 |  |  |  |  |  |  |  |  |  |
| `veh_upside_down` | veh | flag lin/1 | -0.5 |  |  |  |  |  |  |  |  |  |
| `veh_stuck_on_roof` | veh | flag lin/1 | -0.5 |  |  |  |  |  |  |  |  |  |
| `veh_in_air` | veh | flag lin/1 |  |  | -0.2 | +0 |  |  |  |  |  |  |
| `stunt_air` | veh | duration lin/2 cap 3 |  | +0.3 |  | +0.5 |  |  |  |  | +0.2 |  |
| `stunt_landed` | veh | event lin/1 cap 4 |  | +0.5 |  | +1 |  |  |  |  | +0.3 |  |
| `veh_on_all_wheels` | veh | flag lin/1 |  |  | +0.05 |  |  |  |  |  |  |  |
| `veh_drift` | veh | level abs/10 cap 2 |  |  | -0.1 | +0.1 |  |  |  |  |  |  |
| `tailgating` | veh | level inv/20 cap 1 |  |  | -0.2 |  |  |  |  |  |  |  |
| `traffic_close` | veh | level inv/15 cap 1 |  |  | -0.1 |  |  |  |  |  |  |  |
| `ped_ahead` | veh | level inv/15 cap 1 |  |  | -0.05 |  |  |  |  |  |  |  |
| `in_police_vehicle` | any | flag lin/1 |  |  |  |  |  |  |  |  | -0.2 |  |
| `stuck_time` | veh | duration lin/5 cap 3 |  | -0.15 | -0.2 | -0.2 |  |  |  |  |  |  |
| `offroad_time` | veh | duration lin/10 cap 3 |  |  | -0.1 |  |  |  |  |  |  |  |
| `reversing` | veh | flag lin/1 |  |  | -0.05 |  |  |  |  |  |  |  |
| `reverse_free` | veh | flag lin/1 |  | -0.2 | -0.4 | -0.2 |  |  |  |  |  |  |
| `crash_chain` | veh | event lin/1 cap 6 |  | -0.1 | -0.2 | -0.05 |  |  |  |  |  |  |
| `clean_drive` | veh | level lin/1 cap 3 |  | +0.1 | +0.3 | +0.1 |  |  |  |  |  |  |
| `fast_kmh` | veh | level kmh_over35/65 cap 2 |  | +0.15 | +0.3 | +0.3 |  |  |  |  | +0.2 |  |
| `slow_time` | veh | duration lin/30 cap 4 |  | -0.1 | -0.3 | -0.2 |  |  |  |  |  |  |
| `veh_time` | veh | duration lin/300 cap 2 |  |  | +0.05 |  |  |  |  | +0 |  |  |
| `ped_speed` | foot | level lin/8 cap 1.5 |  | +0.1 |  |  | +0.25 | +0.025 |  | +0.05 | +0.1 | +0.15 |
| `is_sprinting` | foot | flag lin/1 |  |  |  |  | +0.1 |  |  |  |  |  |
| `jump` | foot | edge_up lin/1 |  |  |  |  | +0.05 |  |  | +0.3 |  |  |
| `is_falling` | foot | flag lin/1 |  |  |  |  |  |  |  | -0.1 |  |  |
| `run_streak` | foot | duration lin/30 cap 2 |  |  |  |  | +0.1 |  |  |  |  |  |
| `idle_time` | foot | duration lin/5 cap 3 |  | -0.1 |  |  | -0.2 | -0.05 | -0.05 | -0.1 | -0.05 | -0.2 |
| `foot_time` | foot | duration lin/300 cap 3 |  |  |  |  | +0 |  |  |  |  | -0.05 |
| `no_hit_time` | foot | duration lin/30 cap 2 |  |  |  |  |  | -0.05 | -0.05 |  |  |  |
| `nearest_veh_close` | foot | down lin/10 cap 2 |  |  |  |  | +0.02 |  |  |  |  | +0.15 |
| `nearest_ped_close` | any | level inv/30 cap 1 |  |  |  |  |  | +0.05 | +0.05 |  |  |  |
| `health_level` | any | level lin/200 cap 1 |  |  |  |  |  |  |  | +0.1 |  |  |
| `health_loss` | any | down lin/200 cap 2 | -1 |  |  |  |  |  |  |  |  |  |
| `on_fire` | any | flag lin/1 | -0.5 |  |  |  |  |  |  |  |  |  |
| `ragdoll` | any | flag lin/1 | -0.1 |  |  |  |  |  |  |  |  |  |
| `dead` | any | edge_up lin/1 | -1 |  |  |  |  |  |  |  |  |  |
| `busted` | any | edge_up lin/1 | -0.5 |  |  |  |  |  |  |  | -2 |  |
| `in_water` | any | flag lin/1 | -0.6 |  |  |  |  |  |  |  |  |  |
| `is_swimming` | any | flag lin/1 | -0.2 |  |  |  |  |  |  |  |  |  |
| `swim_time` | any | duration lin/10 cap 3 | -0.15 |  |  |  |  |  |  |  |  |  |
| `hit_events` | any | up lin/1 cap 5 |  | +0.1 | -0.5 | +0.3 |  | +0.5 | +0.6 |  |  |  |
| `peds_hit` | any | up lin/1 cap 5 |  | -0.1 | -1 | +0.5 |  | +0.2 | +0.2 |  |  |  |
| `kills` | any | up lin/1 cap 5 |  |  | -2 | +1 |  | +1 | +1 |  |  |  |
| `vehs_hit` | any | up lin/1 cap 5 |  |  | -0.5 | +0.2 |  |  |  |  |  |  |
| `damage_dealt` | any | up lin/100 cap 3 |  |  |  | +0.3 |  | +0.5 | +0.5 |  |  |  |
| `headshot_kills` | any | up lin/1 cap 5 |  |  |  |  |  | +1 |  |  |  |  |
| `hits_head` | any | up lin/1 cap 5 |  |  |  |  |  | +1 | +0.5 |  |  |  |
| `hits_neck` | any | up lin/1 cap 5 |  |  |  |  |  | +0.7 |  |  |  |  |
| `hits_torso` | any | up lin/1 cap 5 |  |  |  |  |  | +0.3 | +0.2 |  |  |  |
| `hits_arms` | any | up lin/1 cap 5 |  |  |  |  |  | +0.1 |  |  |  |  |
| `hits_legs` | any | up lin/1 cap 5 |  |  |  |  |  | +0.1 |  |  |  |  |
| `veh_hit_events` | any | up lin/1 cap 5 |  | +0.3 | -0.3 | +0.3 |  | +0.3 | +0.2 |  |  |  |
| `veh_damage_dealt` | any | up lin/1000 cap 2 |  | +0.1 |  |  |  | +0.3 |  |  |  |  |
| `swings_missed` | any | event lin/1 cap 20 |  | -0.5 | -0.1 |  | -0.6 | -0.25 | -0.25 | -0.4 | -0.4 | -0.5 |
| `swings_on_target` | any | event lin/1 cap 5 |  | +0.3 |  |  |  |  | +0.2 |  |  |  |
| `shots_missed` | any | event lin/1 cap 20 |  | -0.3 | -0.1 |  | -0.4 | -0.25 | -0.3 | -0.3 | -0.2 | -0.3 |
| `shots_no_target` | any | event lin/1 cap 20 |  | -0.3 |  | -0.2 | -0.3 | -0.3 |  |  |  | -0.3 |
| `is_shooting` | any | flag lin/1 |  |  |  |  |  |  | -0.3 |  |  |  |
| `is_free_aiming` | any | flag lin/1 |  |  |  |  |  | +0.1 |  |  |  |  |
| `is_armed` | any | flag lin/1 |  |  |  |  |  |  | -0.2 |  |  |  |
| `gun_drawn` | foot | flag lin/1 |  | +0.01 |  |  | +0.02 | +0.02 |  |  |  |  |
| `attackers` | any | level lin/5 cap 2 |  |  |  |  |  |  |  |  | -0.3 |  |
| `wanted_stars` | any | level lin/5 cap 1 | -0.6 |  |  | -0.2 |  |  |  |  | -0.8 |  |
| `wanted_time` | any | duration lin/60 cap 3 | -0.3 |  |  | -0.1 |  |  |  |  | -0.3 |  |
| `stars_flashing` | any | flag lin/1 |  |  |  |  |  |  |  |  | +0.3 |  |
| `cops_hit` | any | up lin/1 cap 5 | -1 |  |  | +0.4 |  |  |  |  |  |  |
| `cops_killed` | any | up lin/1 cap 5 | -2 |  |  | +1.5 |  |  |  |  |  |  |
| `cops_nearby` | any | level lin/5 cap 2 |  |  |  |  |  |  |  |  | -0.3 |  |
| `cop_close` | any | level inv/80 cap 1 |  |  |  |  |  |  |  |  | -0.5 |  |
| `cop_far_from_search` | any | level lin/300 cap 1 |  |  |  |  |  |  |  |  | +0.4 |  |
| `escaped_police` | any | event lin/1 cap 1 |  |  |  |  |  |  |  |  | +3 |  |
| `new_zone` | any | event lin/1 cap 1 |  | +1 |  |  | +1 |  |  |  |  |  |
| `enter_vehicle` | any | event lin/1 cap 1 |  |  | +0.5 | +0.5 |  |  |  |  |  | +2 |
| `boarded_fast` | any | event lin/1 cap 1 |  | +0.5 | +0.5 | +0.5 | +0.5 |  |  |  |  | +1.5 |
| `exit_early` | any | event lin/1 cap 1 |  |  | -0.5 | -0.5 |  |  |  |  |  |  |
| `circling_time` | veh | duration lin/20 cap 3 |  | -0.15 | -0.4 | -0.2 |  |  |  |  |  | -0.1 |
| `camp_time` | any | duration lin/60 cap 4 | -0.1 |  |  |  |  | +0 | +0 | +0 |  |  |
| `dry_time` | any | duration lin/30 cap 4 |  | -0.05 |  | -0.05 | -0.1 |  |  |  |  |  |
| `stall_time` | any | level lin/10 cap 3 |  |  |  |  | -0.1 |  |  |  |  | -0.1 |

## Rows that exist but are OFF in every default profile (switch them on in the CSV when you need them)

| parameter | field | kind | what it is |
|---|---|---|---|
| `reverse_kmh` | `veh_fwd_speed` | level | driving backwards, km/h / 100 |
| `forward_kmh` | `veh_fwd_speed` | level | forward speed along the car (same as speed unless sliding) |
| `vehicle_health` | `body_health` | level | how healthy the vehicle is (0..1) |
| `is_driveable` | `is_driveable` | flag | vehicle can still be driven |
| `veh_roll` | `veh_roll` | level | tilt sideways (degrees / 90) |
| `veh_pitch` | `veh_pitch` | level | tilt nose up/down (degrees / 90) |
| `veh_height` | `veh_height_above_ground` | level | height above ground (aircraft / jumps), m / 50 |
| `veh_siren` | `veh_siren_on` | flag | siren is on |
| `in_boat` | `in_boat` | flag | driving a boat |
| `in_heli` | `in_heli` | flag | flying a helicopter |
| `in_plane` | `in_plane` | flag | flying a plane |
| `is_aircraft` | `is_aircraft` | flag | in any aircraft |
| `is_running` | `is_running` | flag | running |
| `is_in_cover` | `is_in_cover` | flag | behind cover |
| `height_above_ground` | `height_above_ground` | level | height above ground on foot |
| `entering_vehicle` | `entering_vehicle` | flag | in the animation of getting into a vehicle |
| `nearest_road_close` | `nearest_road_dist` | level | closeness to the nearest road |
| `armor_level` | `player_armor` | level | armour left |
| `armor_loss` | `player_armor` | down | armour lost |
| `threat` | `threat_combat` | flag | in combat with a threat |
| `dead_seen` | `dead_seen` | up | deaths seen nearby (not necessarily yours) |
| `headshot_hits` | `headshot_hits` | up | hits to the head / neck |
| `hits_other` | `hits_other` | up | hits on other body parts |
| `shots_fired` | `shots_fired` | up | every shot fired (hit or miss) |
| `swings` | `swings` | up | every melee swing / punch attempted (hit or miss) |
| `shots_on_target` | `shots_on_target` | event | shots that hit a person or a vehicle |
| `is_reloading` | `is_reloading` | flag | reloading |
| `has_gun` | `has_gun` | flag | owns a gun |
| `aim_target_close` | `fire_target_dist` | level | closeness of the target in the crosshair |
| `peds_nearby` | `peds_nearby` | level | people around |
| `vehs_nearby` | `vehs_nearby` | level | vehicles around |
| `police_vehs_nearby` | `police_vehs_nearby` | level | police vehicles around |
| `exit_vehicle` | `exit_vehicle` | event | every time a vehicle is left |
| `in_vehicle` | `in_vehicle` | info | context only: selects the vehicle / foot rows |
| `speed_raw` | `speed` | info | speed magnitude (rewarded through speed_kmh, which uses the FORWARD speed) |
| `pos_x` | `pos_x` | info | map coordinate (never rewarded: it would memorise places) |
| `pos_y` | `pos_y` | info | map coordinate |
| `pos_z` | `pos_z` | info | map coordinate |
| `veh_id` | `veh_id` | info | vehicle id |
| `veh_class` | `veh_class` | info | vehicle class |
| `veh_model` | `veh_model` | info | vehicle model |
| `nearest_veh_id` | `nearest_veh_id` | info | id of the nearest vehicle |
| `nearest_veh_angle` | `nearest_veh_angle` | info | direction of the nearest vehicle |
| `nearest_ped_angle` | `nearest_ped_angle` | info | direction of the nearest person |
| `nearest_cop_angle` | `nearest_cop_angle` | info | direction of the nearest officer |
| `nearest_road_angle` | `nearest_road_angle` | info | direction of the nearest road |
| `player_max_health` | `player_max_health` | info | maximum health |
| `player_heading` | `player_heading` | info | direction the player faces |
| `cam_player_angle` | `cam_player_angle` | info | camera angle relative to the player |
| `cam_pitch` | `cam_pitch` | info | camera pitch |
| `last_hit_bone` | `last_hit_bone` | info | bone id of the last hit |
| `last_hit_region` | `last_hit_region` | info | body region of the last hit |
| `weapon_hash` | `weapon_hash` | info | weapon id |
| `weapon_ammo` | `weapon_ammo` | info | ammo left |
| `zone` | `zone` | info | district name (used by new_zone) |
| `hour` | `hour` | info | game hour |
| `script_errors` | `script_errors` | info | in-game script health |
| `script_recoveries` | `script_recoveries` | info | in-game script health |
| `script_uptime_sec` | `script_uptime_sec` | info | in-game script health |
| `script_tick_ms` | `script_tick_ms` | info | in-game script health |

## What each row means

| parameter | field | ctx | kind | transform | norm | cap | description |
|---|---|---|---|---|---|---|---|
| `speed_kmh` | `speed_fwd` | veh | level | kmh | 100 | 2 | FORWARD speed of the vehicle, km/h divided by 100 (35 km/h = 0.35); reversing makes it negative |
| `reverse_kmh` | `veh_fwd_speed` | veh | level | negkmh | 100 | 1 | driving backwards, km/h / 100 |
| `forward_kmh` | `veh_fwd_speed` | veh | level | kmh | 100 | 2 | forward speed along the car (same as speed unless sliding) |
| `road_centre` | `road_dist` | veh | level | inv | 6 | 1 | 1 on the road centre, 0 at 6 m away (lower distance = more) |
| `on_road` | `on_road` | veh | flag | lin | 1 | 1 | the car is on a road |
| `off_road` | `offroad` | veh | flag | lin | 1 | 1 | the car is off the road: the game's on_road flag is false (distance to the lane centre is NOT used: wide roads are more than 5 m from it) |
| `lane_align` | `heading_diff` | veh | level | cosabs | 1 | 1 | driving along the road (either lane direction) = 1, across = 0 |
| `crash` | `crashed` | veh | edge_up | lin | 1 | 1 | every crash / collision of the vehicle |
| `vehicle_damage` | `body_health` | veh | down | lin | 1000 | 2 | body damage taken, fraction of 1000 |
| `engine_damage` | `engine_health` | veh | down | lin | 1000 | 2 | engine damage taken, fraction of 1000 |
| `vehicle_health` | `body_health` | veh | level | lin | 1000 | 1 | how healthy the vehicle is (0..1) |
| `is_driveable` | `is_driveable` | veh | flag | lin | 1 | 1 | vehicle can still be driven |
| `not_driveable` | `is_driveable` | veh | flag_off | lin | 1 | 1 | vehicle is wrecked / cannot be driven |
| `veh_on_fire` | `veh_on_fire` | veh | flag | lin | 1 | 1 | the vehicle burns |
| `veh_upside_down` | `veh_upside_down` | veh | flag | lin | 1 | 1 | vehicle on its roof |
| `veh_stuck_on_roof` | `veh_stuck_on_roof` | veh | flag | lin | 1 | 1 | vehicle stuck on its roof |
| `veh_in_air` | `veh_in_air` | veh | flag | lin | 1 | 1 | vehicle airborne (jump) |
| `stunt_air` | `stunt` | veh | duration | lin | 2 | 3 | STUNT: all wheels in the air, well above the ground, with speed (>= 25 km/h): pays per second and more the longer the jump lasts |
| `stunt_landed` | `stunt_landed` | veh | event | lin | 1 | 4 | a clean landing (upright, no crash) after a jump of at least 0.8 s: value = seconds in the air |
| `veh_on_all_wheels` | `veh_on_all_wheels` | veh | flag | lin | 1 | 1 | all four wheels on the ground |
| `veh_roll` | `veh_roll` | veh | level | abs | 90 | 1 | tilt sideways (degrees / 90) |
| `veh_pitch` | `veh_pitch` | veh | level | abs | 90 | 1 | tilt nose up/down (degrees / 90) |
| `veh_drift` | `veh_lat_speed` | veh | level | abs | 10 | 2 | sliding sideways (m/s / 10) |
| `veh_height` | `veh_height_above_ground` | veh | level | lin | 50 | 2 | height above ground (aircraft / jumps), m / 50 |
| `veh_siren` | `veh_siren_on` | veh | flag | lin | 1 | 1 | siren is on |
| `tailgating` | `traffic_ahead_dist` | veh | level | inv | 20 | 1 | closeness to the traffic ahead (1 touching, 0 at 20 m) |
| `traffic_close` | `traffic_nearest_dist` | veh | level | inv | 15 | 1 | closeness to the nearest vehicle |
| `ped_ahead` | `ped_ahead_dist` | veh | level | inv | 15 | 1 | closeness to a pedestrian ahead |
| `in_boat` | `in_boat` | veh | flag | lin | 1 | 1 | driving a boat |
| `in_heli` | `in_heli` | veh | flag | lin | 1 | 1 | flying a helicopter |
| `in_plane` | `in_plane` | veh | flag | lin | 1 | 1 | flying a plane |
| `is_aircraft` | `is_aircraft` | veh | flag | lin | 1 | 1 | in any aircraft |
| `in_police_vehicle` | `in_police_vehicle` | any | flag | lin | 1 | 1 | driving a police vehicle |
| `stuck_time` | `stuck` | veh | duration | lin | 5 | 3 | how long the car has been stuck (nearly stopped, not queueing): grows |
| `offroad_time` | `offroad` | veh | duration | lin | 10 | 3 | how long it has been off the road: grows |
| `reversing` | `reversing` | veh | flag | lin | 1 | 1 | reversing (any reason) |
| `reverse_free` | `reverse_free` | veh | flag | lin | 1 | 1 | reversing although the car was NOT stuck (reversing is only for getting out of being stuck / blocked) |
| `crash_chain` | `crash_chain` | veh | event | lin | 1 | 6 | a vehicle impact SOON after the previous one: value = (1 - minutes since the previous impact) x impacts in the last minute, so crashes close together cost more and more; a gap of 1 minute or more costs nothing extra |
| `clean_drive` | `clean_drive_over` | veh | level | lin | 1 | 3 | driving without any impact: 0 for the first minute, then it grows linearly (2 min = 1, 4 min = 3) per second; a crash or leaving the vehicle resets it |
| `fast_kmh` | `speed_fwd` | veh | level | kmh_over35 | 65 | 2 | forward speed ABOVE 35 km/h, linear (100 km/h = 1.0): driving fast pays more and more |
| `slow_time` | `slow_long` | veh | duration | lin | 30 | 4 | driving slower than 35 km/h (but moving, not queueing) for more than 10 s: grows the longer it lasts (30 s beyond the first 10 = x1) |
| `veh_time` | `veh` | veh | duration | lin | 300 | 2 | how long it has stayed in the vehicle (staying in is good in driving activities) |
| `ped_speed` | `ped_speed` | foot | level | lin | 8 | 1.5 | walking / running speed, m/s / 8 (sprint is ~7) |
| `is_sprinting` | `is_sprinting` | foot | flag | lin | 1 | 1 | sprinting |
| `is_running` | `is_running` | foot | flag | lin | 1 | 1 | running |
| `jump` | `is_jumping` | foot | edge_up | lin | 1 | 1 | every jump |
| `is_falling` | `is_falling` | foot | flag | lin | 1 | 1 | falling |
| `is_in_cover` | `is_in_cover` | foot | flag | lin | 1 | 1 | behind cover |
| `height_above_ground` | `height_above_ground` | foot | level | lin | 50 | 2 | height above ground on foot |
| `run_streak` | `run` | foot | duration | lin | 30 | 2 | how long it has been moving without stopping: grows (long runs pay) |
| `idle_time` | `idle` | foot | duration | lin | 5 | 3 | how long it has been standing still ON FOOT (a car that stands still is stuck_time): grows |
| `foot_time` | `foot` | foot | duration | lin | 300 | 3 | how long it has been on foot: grows (5 min = 1.0) |
| `no_hit_time` | `no_hit` | foot | duration | lin | 30 | 2 | how long since it last hurt someone: grows |
| `entering_vehicle` | `entering_vehicle` | any | flag | lin | 1 | 1 | in the animation of getting into a vehicle |
| `nearest_veh_close` | `nearest_veh_dist` | foot | down | lin | 10 | 2 | ON FOOT only: metres gained towards the nearest vehicle (10 m closer = 1). Standing next to a car pays nothing; never counted while driving |
| `nearest_ped_close` | `nearest_ped_dist` | any | level | inv | 30 | 1 | closeness to the nearest person |
| `nearest_road_close` | `nearest_road_dist` | any | level | inv | 50 | 1 | closeness to the nearest road |
| `health_level` | `player_health` | any | level | lin | 200 | 1 | how much health is left (0..1) |
| `health_loss` | `player_health` | any | down | lin | 200 | 2 | health lost (fraction of 200) |
| `armor_level` | `player_armor` | any | level | lin | 100 | 1 | armour left |
| `armor_loss` | `player_armor` | any | down | lin | 100 | 2 | armour lost |
| `on_fire` | `on_fire` | any | flag | lin | 1 | 1 | the player burns |
| `ragdoll` | `is_ragdoll` | any | flag | lin | 1 | 1 | knocked down / tumbling |
| `dead` | `is_dead` | any | edge_up | lin | 1 | 1 | the player died |
| `busted` | `is_busted` | any | edge_up | lin | 1 | 1 | arrested |
| `threat` | `threat_combat` | any | flag | lin | 1 | 1 | in combat with a threat |
| `in_water` | `in_water` | any | flag | lin | 1 | 1 | in the water (the vehicle or the player) |
| `is_swimming` | `is_swimming` | any | flag | lin | 1 | 1 | swimming |
| `swim_time` | `swim` | any | duration | lin | 10 | 3 | how long it has been in water: grows (the longer the worse) |
| `hit_events` | `hit_events` | any | up | lin | 1 | 5 | every damaging hit on someone |
| `peds_hit` | `peds_hit` | any | up | lin | 1 | 5 | every different person hit / run over |
| `kills` | `kills` | any | up | lin | 1 | 5 | every kill |
| `vehs_hit` | `vehs_hit` | any | up | lin | 1 | 5 | every vehicle hit |
| `damage_dealt` | `damage_dealt` | any | up | lin | 100 | 3 | damage dealt to people (hp / 100) |
| `dead_seen` | `dead_seen` | any | up | lin | 1 | 5 | deaths seen nearby (not necessarily yours) |
| `headshot_hits` | `headshot_hits` | any | up | lin | 1 | 5 | hits to the head / neck |
| `headshot_kills` | `headshot_kills` | any | up | lin | 1 | 5 | kills with a head shot |
| `hits_head` | `hits_head` | any | up | lin | 1 | 5 | hits on the head |
| `hits_neck` | `hits_neck` | any | up | lin | 1 | 5 | hits on the neck |
| `hits_torso` | `hits_torso` | any | up | lin | 1 | 5 | hits on the torso |
| `hits_arms` | `hits_arms` | any | up | lin | 1 | 5 | hits on the arms |
| `hits_legs` | `hits_legs` | any | up | lin | 1 | 5 | hits on the legs |
| `hits_other` | `hits_other` | any | up | lin | 1 | 5 | hits on other body parts |
| `shots_fired` | `shots_fired` | any | up | lin | 1 | 5 | every shot fired (hit or miss) |
| `veh_hit_events` | `veh_hit_events` | any | up | lin | 1 | 5 | every time a vehicle was damaged by your shots / punches |
| `veh_damage_dealt` | `veh_damage_dealt` | any | up | lin | 1000 | 2 | damage dealt to vehicles (body + engine, fraction of 1000) |
| `swings` | `swings` | any | up | lin | 1 | 5 | every melee swing / punch attempted (hit or miss) |
| `swings_missed` | `swings_missed` | any | event | lin | 1 | 20 | swings / punches that hit NOTHING (air): no person and no vehicle was damaged |
| `swings_on_target` | `swings_on_target` | any | event | lin | 1 | 5 | swings / punches that hurt a person or a vehicle |
| `shots_missed` | `shots_missed` | any | event | lin | 1 | 20 | shots that hit NOTHING (a wall, the sky): fired, but no person and no vehicle was damaged |
| `shots_no_target` | `shots_no_target` | any | event | lin | 1 | 20 | shots fired while NOTHING that can score was in the picture (no person, vehicle or officer within 40 m and within 35 degrees of the camera, before AND after the decision): a wasted frame |
| `shots_on_target` | `shots_on_target` | any | event | lin | 1 | 5 | shots that hit a person or a vehicle |
| `is_shooting` | `is_shooting` | any | flag | lin | 1 | 1 | the weapon is firing |
| `is_reloading` | `is_reloading` | any | flag | lin | 1 | 1 | reloading |
| `is_free_aiming` | `is_free_aiming` | any | flag | lin | 1 | 1 | aiming with the crosshair |
| `is_armed` | `is_armed` | any | flag | lin | 1 | 1 | holding a weapon |
| `gun_drawn` | `gun_out` | foot | flag | lin | 1 | 1 | ON FOOT with a gun in the hand (not fists / a melee weapon): the default on-foot plan is get to a vehicle or draw the gun and shoot |
| `has_gun` | `has_gun` | any | flag | lin | 1 | 1 | owns a gun |
| `aim_target_close` | `fire_target_dist` | any | level | inv | 40 | 1 | closeness of the target in the crosshair |
| `peds_nearby` | `peds_nearby` | any | level | lin | 10 | 2 | people around |
| `attackers` | `attackers` | any | level | lin | 5 | 2 | people attacking you |
| `vehs_nearby` | `vehs_nearby` | any | level | lin | 10 | 2 | vehicles around |
| `wanted_stars` | `wanted_level` | any | level | lin | 5 | 1 | police stars / 5: more stars = more of it, every second |
| `wanted_time` | `wanted` | any | duration | lin | 60 | 3 | how long the police have been after you: grows (1 min = 1.0) |
| `stars_flashing` | `stars_flashing` | any | flag | lin | 1 | 1 | stars flash: the police lost you (hiding phase) |
| `cops_hit` | `cops_hit` | any | up | lin | 1 | 5 | police officers hurt |
| `cops_killed` | `cops_killed` | any | up | lin | 1 | 5 | police officers killed |
| `cops_nearby` | `cops_nearby` | any | level | lin | 5 | 2 | police officers around |
| `cop_close` | `nearest_cop_dist` | any | level | inv | 80 | 1 | closeness of the nearest officer (1 touching, 0 at 80 m) |
| `cop_far_from_search` | `wanted_center_dist` | any | level | lin | 300 | 1 | distance from where the police search (far = safe) |
| `police_vehs_nearby` | `police_vehs_nearby` | any | level | lin | 5 | 2 | police vehicles around |
| `escaped_police` | `escaped_police` | any | event | lin | 1 | 1 | every time the stars are lost |
| `new_zone` | `new_zone` | any | event | lin | 1 | 1 | every new city district entered (exploration) |
| `enter_vehicle` | `enter_vehicle` | any | event | lin | 1 | 1 | every time a vehicle is entered |
| `boarded_fast` | `boarded_fast` | any | event | lin | 1 | 1 | boarded a vehicle after being on foot: 1.0 when it took no time, falling to 0 at 2 minutes on foot (a slower boarding pays nothing extra) |
| `exit_vehicle` | `exit_vehicle` | any | event | lin | 1 | 1 | every time a vehicle is left |
| `exit_early` | `exit_early` | any | event | lin | 1 | 1 | leaving a vehicle soon after boarding (1 right away, 0 after 5 minutes) |
| `circling_time` | `circle` | veh | duration | lin | 20 | 3 | driving in circles: the last ~18 s of driving covered a long path (40 m+) but ended close to where they began (under a third of the path): grows while it lasts |
| `camp_time` | `camp` | any | duration | lin | 60 | 4 | how long it has stayed inside the same 160 x 160 m square WITHOUT police stars (running in circles): grows, 4 min = 4x |
| `dry_time` | `dry` | any | duration | lin | 30 | 4 | how long since the last real success of this activity (a hit, kill, new district, boarding, escape ...): grows |
| `stall_time` | `stall_sec` | any | level | lin | 10 | 3 | seconds without real progress (circling, wall wiggling): engine detector |
| `in_vehicle` | `in_vehicle` | any | info | lin | 1 | 1 | context only: selects the vehicle / foot rows |
| `speed_raw` | `speed` | any | info | lin | 1 | 1 | speed magnitude (rewarded through speed_kmh, which uses the FORWARD speed) |
| `pos_x` | `pos_x` | any | info | lin | 1 | 1 | map coordinate (never rewarded: it would memorise places) |
| `pos_y` | `pos_y` | any | info | lin | 1 | 1 | map coordinate |
| `pos_z` | `pos_z` | any | info | lin | 1 | 1 | map coordinate |
| `veh_id` | `veh_id` | any | info | lin | 1 | 1 | vehicle id |
| `veh_class` | `veh_class` | any | info | lin | 1 | 1 | vehicle class |
| `veh_model` | `veh_model` | any | info | lin | 1 | 1 | vehicle model |
| `nearest_veh_id` | `nearest_veh_id` | any | info | lin | 1 | 1 | id of the nearest vehicle |
| `nearest_veh_angle` | `nearest_veh_angle` | any | info | lin | 1 | 1 | direction of the nearest vehicle |
| `nearest_ped_angle` | `nearest_ped_angle` | any | info | lin | 1 | 1 | direction of the nearest person |
| `nearest_cop_angle` | `nearest_cop_angle` | any | info | lin | 1 | 1 | direction of the nearest officer |
| `nearest_road_angle` | `nearest_road_angle` | any | info | lin | 1 | 1 | direction of the nearest road |
| `player_max_health` | `player_max_health` | any | info | lin | 1 | 1 | maximum health |
| `player_heading` | `player_heading` | any | info | lin | 1 | 1 | direction the player faces |
| `cam_player_angle` | `cam_player_angle` | any | info | lin | 1 | 1 | camera angle relative to the player |
| `cam_pitch` | `cam_pitch` | any | info | lin | 1 | 1 | camera pitch |
| `last_hit_bone` | `last_hit_bone` | any | info | lin | 1 | 1 | bone id of the last hit |
| `last_hit_region` | `last_hit_region` | any | info | lin | 1 | 1 | body region of the last hit |
| `weapon_hash` | `weapon_hash` | any | info | lin | 1 | 1 | weapon id |
| `weapon_ammo` | `weapon_ammo` | any | info | lin | 1 | 1 | ammo left |
| `zone` | `zone` | any | info | lin | 1 | 1 | district name (used by new_zone) |
| `hour` | `hour` | any | info | lin | 1 | 1 | game hour |
| `script_errors` | `script_errors` | any | info | lin | 1 | 1 | in-game script health |
| `script_recoveries` | `script_recoveries` | any | info | lin | 1 | 1 | in-game script health |
| `script_uptime_sec` | `script_uptime_sec` | any | info | lin | 1 | 1 | in-game script health |
| `script_tick_ms` | `script_tick_ms` | any | info | lin | 1 | 1 | in-game script health |
