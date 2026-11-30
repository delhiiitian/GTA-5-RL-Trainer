# What the Game PC sends (telemetry reference)

`RLTelemetry.cs` (in-game script) -> UDP 127.0.0.1:5556 -> `rl_server.py` -> TCP -> the trainer, as `info["raw"]`.
Every field the script sends reaches the trainer, even ones `rl_server.py` has never heard of (they travel in `extra`).
So **you never need to touch the Game PC code to get a new value**: add a line to `telemetry_extra.txt` (below).

## Core (original)
`in_vehicle speed road_dist on_road heading_diff crashed body_health engine_health is_driveable player_health is_dead
wanted_level stars_flashing pos_x pos_y veh_id nearest_road_dist/angle nearest_veh_id/dist/angle alt_veh_* nearest_ped_dist/angle
threat_combat in_water is_swimming in_boat entering_vehicle cam_player_angle cam_pitch peds_hit kills vehs_hit`
(`speed` is now the real walking speed on foot; it used to be a constant 0.)

## Combat and body parts
| field | meaning |
|---|---|
| `damage_dealt`, `hit_events` | cumulative HP NPCs lost while you were their last damager / number of damaging hits |
| `hits_head`, `hits_neck`, `hits_torso`, `hits_arms`, `hits_legs`, `hits_other` | damaging hits by body region (bones from SDK `enums.h`) |
| `last_hit_bone`, `last_hit_region` | bone id / region id (1 head, 2 neck, 3 torso, 4 arms, 5 legs, 0 other) of the latest hit |
| `headshot_hits`, `headshot_kills` | head/neck hits, kills whose last hit was head/neck |
| `veh_hit_events`, `veh_damage_dealt` | every time a VEHICLE loses health while you are its last damager (shots, punches; not your own car) / the body + engine health those vehicles lost |
| `swings` | (added by the Game PC server, not the script) melee swings / punches attempted with bare hands or a melee weapon: every attack-button press, at most one per 0.45 s, for the agent and for you |
| `kills`, `dead_seen` | kills attributed to you (4 independent checks) / every NPC seen dying nearby |
| `cops_hit`, `cops_killed`, `cops_nearby`, `nearest_cop_dist`, `nearest_cop_angle` | police |
| `shots_fired`, `weapon_hash`, `weapon_ammo`, `has_gun`, `is_shooting`, `is_reloading`, `is_free_aiming`, `is_armed`, `fire_target_dist` | weapon state |

Points per body part: `LocalRewardEngine.HIT_REGION_POINTS` in `reward_engine.py` (head 2.0, neck 1.5, torso 0.5, arms 0.3, legs 0.3).

## Player state
`player_armor player_max_health ped_speed pos_z player_heading height_above_ground is_ragdoll is_falling is_jumping is_sprinting
is_running is_in_cover on_fire is_busted in_police_vehicle`

## Vehicle (while driving)
`veh_class` (14 boat, 15 heli, 16 plane, 18 emergency ...) `veh_model in_heli in_plane is_aircraft veh_roll veh_pitch veh_upside_down
veh_on_all_wheels veh_stuck_on_roof veh_in_air veh_on_fire veh_siren_on veh_height_above_ground veh_lat_speed veh_fwd_speed`

## Surroundings and police search
`peds_nearby attackers ped_ahead_dist vehs_nearby police_vehs_nearby traffic_nearest_dist traffic_ahead_dist zone hour wanted_center_dist`
(`*_dist` is -1 when nothing is there; `zone` is the city district code, used for the exploration bonus.)

## Script health
`script_errors script_recoveries script_uptime_sec script_tick_ms`

## Add ANY other value without editing the script
1. Find the native: `python tools/native_lookup.py PED_MONEY` (reads `scripthook/inc/natives.h`) prints a ready line.
2. Put it in `<GTA V>/scripts/telemetry_extra.txt` (or edit `game_computer/telemetry_extra.txt`), format
   `name|0xHASH|returnType|arg,arg`. The script re-reads the file every 3 seconds.
3. It arrives as `x_<name>`. Reward it with a rule in `this_computer/models/rl_checkpoints/custom_rewards.json`:
   `{"rules": [{"field": "x_ped_money", "mode": "delta", "weight": 0.01, "max_per_step": 5, "tasks": ["free"]}]}`
   (modes: `delta`, `neg_delta`, `level`, `flag`; hot-reloaded too).

## Crash safety
* **In-game script:** every tick is wrapped; after 5 failures in a row it rebuilds its sockets and caches (`script_recoveries`).
* **Game PC server:** a failing request returns an error reply instead of killing the server; a trainer that vanishes mid-reply
  is ignored; if the whole server dies it rebuilds itself automatically (and `run_rl_server.bat` restarts the process).
* **Trainer:** a crash saves the checkpoint and resumes automatically (`--max-restarts`, default 20); network loss waits and reconnects.
