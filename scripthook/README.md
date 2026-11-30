# ScriptHookV SDK (`scripthook/`) — Game Data Extraction Reference

This document catalogs the commands, memory/pool extractors, types, and enums in `D:\Projects\Gameplayer\scripthook` that can be used to extract state and telemetry out of GTA V (ScriptHookV SDK `v1.0.617.1a`, see [readme.txt](file:///D:/Projects/Gameplayer/scripthook/readme.txt)).

> [!NOTE]
> The signatures below are taken verbatim from [inc/natives.h](file:///D:/Projects/Gameplayer/scripthook/inc/natives.h), [inc/main.h](file:///D:/Projects/Gameplayer/scripthook/inc/main.h), [inc/types.h](file:///D:/Projects/Gameplayer/scripthook/inc/types.h), and [inc/enums.h](file:///D:/Projects/Gameplayer/scripthook/inc/enums.h).  
> Parameter names shown as `p0`, `p1`, `Any`, etc. appear literally that way in `inc/natives.h` because Rockstar's original parameter names were not decompiled for those arguments.

---

## 1. Using These Commands in C# (`RLTelemetry.cs`) vs C++

- **In C++ (ScriptHookV `.asi`):** Call directly with the namespace, e.g. `PLAYER::GET_PLAYER_WANTED_LEVEL(player)` or `VEHICLE::GET_VEHICLE_ENGINE_HEALTH(veh)`. Output pointer parameters (`int*`, `float*`, `Vector3*`, `Entity*`) take `&var`.
- **In C# (ScriptHookVDotNet, like `game_computer/RLTelemetry.cs`):** Call any native by its exact `Hash.<NATIVE_NAME>` via `Function.Call<T>(Hash.<NAME>, args...)`. For pointer (`*`) output parameters, pass `OutputArgument` objects and read `.GetResult<T>()`.

### Natives Already Used in `game_computer/RLTelemetry.cs`
- `Hash.GET_CLOSEST_VEHICLE_NODE_WITH_HEADING`
- `Hash.GET_GAMEPLAY_CAM_ROT`
- `Hash.GET_VEHICLE_DOOR_LOCK_STATUS`
- `Hash.HAS_ENTITY_COLLIDED_WITH_ANYTHING`
- `Hash.IS_ENTITY_IN_WATER`
- `Hash.IS_PED_GETTING_INTO_A_VEHICLE`
- `Hash.IS_PED_IN_ANY_BOAT`
- `Hash.IS_PED_IN_ANY_VEHICLE`
- `Hash.IS_PED_SWIMMING`
- `Hash.IS_PED_SWIMMING_UNDER_WATER`
- `Hash.IS_POINT_ON_ROAD`

---

## 2. Quick-Pick Ideas for RL Telemetry & Reward Shaping

If you want to expand `RLTelemetry.cs` or design new rewards/penalties, these are the highest-signal extractors from this SDK:

| Goal | Recommended Natives / Functions | Why Useful |
|---|---|---|
| **Driving & Traffic** | `PLAYER::GET_TIME_SINCE_PLAYER_DROVE_ON_PAVEMENT`, `PLAYER::GET_TIME_SINCE_PLAYER_DROVE_AGAINST_TRAFFIC`, `PLAYER::GET_TIME_SINCE_PLAYER_HIT_VEHICLE`, `PLAYER::GET_TIME_SINCE_PLAYER_HIT_PED`, `VEHICLE::IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS`, `VEHICLE::IS_VEHICLE_ON_ALL_WHEELS`, `VEHICLE::IS_VEHICLE_IN_BURNOUT` | Exact timers since sidewalk driving, wrong-way driving, or hitting cars/peds (`0` / low ms = just happened). |
| **Vehicle Condition & Type** | `VEHICLE::GET_VEHICLE_ENGINE_HEALTH`, `VEHICLE::GET_VEHICLE_BODY_HEALTH`, `VEHICLE::GET_VEHICLE_PETROL_TANK_HEALTH`, `VEHICLE::IS_VEHICLE_TYRE_BURST`, `VEHICLE::GET_VEHICLE_CLASS`, `VEHICLE::_IS_VEHICLE_ENGINE_ON`, `VEHICLE::IS_VEHICLE_STOLEN`, `VEHICLE::IS_VEHICLE_SIREN_ON` | Granular damage, flat tires, stolen vs emergency vehicle checks. |
| **On-Foot Motion & Stuck Detection** | `AI::IS_PED_STILL`, `AI::IS_PED_WALKING`, `AI::IS_PED_RUNNING`, `AI::IS_PED_SPRINTING`, `AI::IS_PED_STRAFING`, `PED::IS_PED_CLIMBING`, `PED::IS_PED_VAULTING`, `PED::IS_PED_JUMPING`, `PED::IS_PED_FALLING`, `PED::IS_PED_RAGDOLL`, `PLAYER::GET_PLAYER_SPRINT_STAMINA_REMAINING` | Distinguish actual walking/sprinting/strafing from standing still against a wall or falling/ragdolling. |
| **Combat, Kills & NPC Threats** | `PED::GET_PED_NEARBY_PEDS`, `PED::GET_PED_NEARBY_VEHICLES`, `PED::_GET_PED_KILLER`, `PED::GET_PED_CAUSE_OF_DEATH`, `PLAYER::HAS_PLAYER_DAMAGED_AT_LEAST_ONE_PED`, `PED::IS_PED_SHOOTING`, `PED::IS_PED_IN_MELEE_COMBAT`, `PED::GET_PED_ARMOUR`, `WEAPON::GET_CURRENT_PED_WEAPON`, `WEAPON::GET_AMMO_IN_CLIP` | Count nearby NPCs/cars, verify kills caused by `playerPed`, track combat/shooting/ammo/armor. |
| **Camera Alignment** | `CAM::GET_GAMEPLAY_CAM_ROT`, `CAM::GET_GAMEPLAY_CAM_RELATIVE_HEADING`, `CAM::GET_GAMEPLAY_CAM_RELATIVE_PITCH`, `CAM::IS_GAMEPLAY_CAM_LOOKING_BEHIND`, `CAM::GET_FOLLOW_PED_CAM_VIEW_MODE`, `CAM::GET_FOLLOW_VEHICLE_CAM_VIEW_MODE` | Measure exact camera pitch (detect sky/floor staring) and yaw relative to ped heading (`GET_GAMEPLAY_CAM_RELATIVE_HEADING`). |
| **Obstacle / Forward Raycast** | `WORLDPROBE::_CAST_RAY_POINT_TO_POINT`, `WORLDPROBE::_GET_RAYCAST_RESULT`, `WORLDPROBE::_GET_RAYCAST_RESULT_2` | Cast rays in front of ped/car to detect walls, curbs, cars, or peds before/during collision. |
| **World Pools (All Nearby Entities)** | `worldGetAllVehicles`, `worldGetAllPeds`, `worldGetAllObjects`, `worldGetAllPickups` (`main.h`) | Read every active vehicle, ped, prop, and pickup handle in memory at once. |
| **Roads, Navigation & Environment** | `PATHFIND::GET_STREET_NAME_AT_COORD`, `UI::GET_STREET_NAME_FROM_HASH_KEY`, `PATHFIND::CALCULATE_TRAVEL_DISTANCE_BETWEEN_POINTS`, `ZONE::GET_NAME_OF_ZONE`, `TIME::GET_CLOCK_HOURS`, `GAMEPLAY::_GET_CURRENT_WEATHER_TYPE`, `GAMEPLAY::GET_RAIN_LEVEL` | Road distance to destination, street/zone names, day/night & rain conditions. |

---

## 3. ScriptHookV Core SDK Types, Pools & Memory APIs

### Handle & Geometry Types (`inc/types.h`)
All entity/world references are 32-bit `int` handle typedefs (`Any` is `DWORD` / 32-bit generic value; `BOOL` is `int`; `Hash` is `DWORD`):
- `Entity`, `Ped`, `Vehicle`, `Object`, `Pickup`, `Player`, `Cam`, `Camera`, `FireId`, `Interior`, `Blip`, `Weapon`, `Group`, `CarGenerator`, `Train`, `CoverPoint`, `TaskSequence`, `ScrHandle`, `Texture`, `TextureDict`, `ColourIndex`, `Sphere`.
- `Vector3`: 24-byte aligned struct `{ float x; DWORD _paddingx; float y; DWORD _paddingy; float z; DWORD _paddingz; }`.

### World Pools, Globals & DirectX (`inc/main.h`)
| Function | Parameters | Explanation |
|---|---|---|
| `int worldGetAllVehicles(int *arr, int arrSize)` | `arr`: output array of `Vehicle` handles; `arrSize`: max capacity | Fills `arr` with handles of all vehicles currently in the world pool and returns the number written. *(Note in `readme.txt`: be careful modifying/deleting mission entities.)* |
| `int worldGetAllPeds(int *arr, int arrSize)` | `arr`: output array of `Ped` handles; `arrSize`: max capacity | Fills `arr` with handles of all peds currently in the world pool and returns the count. |
| `int worldGetAllObjects(int *arr, int arrSize)` | `arr`: output array of `Object` handles; `arrSize`: max capacity | Fills `arr` with handles of all props/objects currently in the world pool and returns the count. |
| `int worldGetAllPickups(int *arr, int arrSize)` | `arr`: output array of `Pickup` handles; `arrSize`: max capacity | Fills `arr` with handles of all pickups currently in the world pool and returns the count. |
| `UINT64 *getGlobalPtr(int globalId)` | `globalId`: GTA script global index | Returns direct pointer to a game script global variable in memory. |
| `BYTE *getScriptHandleBaseAddress(int handle)` | `handle`: script entity handle | Returns pointer to the underlying native C++ entity object in game memory (or null if invalid). |
| `eGameVersion getGameVersion()` | *(none)* | Returns current GTA V executable build enum (`VER_1_0_335_2_STEAM` through `VER_1_0_617_1_NOSTEAM`, or `VER_UNK = -1`). |
| `void keyboardHandlerRegister(KeyboardHandler handler)` / `Unregister` | callback `(DWORD key, WORD repeats, BYTE scanCode, BOOL isExtended, BOOL isWithAlt, BOOL wasDownBefore, BOOL isUpNow)` | Low-level keyboard state hook inside the game process. |

---

## 4. Native Data-Extraction Commands (`inc/natives.h`)

### `PLAYER` Namespace
| Signature | Parameters & Explanation |
|---|---|
| `Player PLAYER_ID()` | Returns current local player index (`Player`). |
| `Ped PLAYER_PED_ID()` | Returns local player's active `Ped` handle. |
| `Player GET_PLAYER_INDEX()` | Equivalent to `PLAYER_ID()` — returns current `Player` index. |
| `Ped GET_PLAYER_PED(Player player)` | `player`: player index -> Returns `Ped` handle for `player`. |
| `Ped GET_PLAYER_PED_SCRIPT_INDEX(Player player)` | `player`: player index -> Returns script `Ped` index for `player`. |
| `char* GET_PLAYER_NAME(Player player)` | `player`: player index -> Returns player display name string. |
| `int GET_NUMBER_OF_PLAYERS()` | Returns number of active players in session (`1` in single-player). |
| `int GET_PLAYER_TEAM(Player player)` | `player`: player index -> Returns team ID. |
| `void GET_PLAYER_RGB_COLOUR(Player player, int* r, int* g, int* b)` | `player`: player index; `r, g, b`: output RGB color (`0–255`). |
| `int GET_PLAYER_WANTED_LEVEL(Player player)` | Returns current wanted stars (`0–5`). |
| `BOOL IS_PLAYER_WANTED_LEVEL_GREATER(Player player, int wantedLevel)` | True if wanted level > `wantedLevel`. |
| `float GET_WANTED_LEVEL_RADIUS(Player player)` | Returns radius of active police search circle. |
| `Vector3 GET_PLAYER_WANTED_CENTRE_POSITION(Player player)` | Returns world center coordinates of police search zone. |
| `int GET_WANTED_LEVEL_THRESHOLD(int wantedLevel)` | `wantedLevel`: `0–5` -> Returns threshold score for that star level. |
| `int GET_MAX_WANTED_LEVEL()` | Returns maximum allowed wanted stars. |
| `BOOL ARE_PLAYER_FLASHING_STARS_ABOUT_TO_DROP(Player player)` | True when wanted stars are flashing before clearing. |
| `BOOL ARE_PLAYER_STARS_GREYED_OUT(Player player)` | True when wanted stars are greyed out (cops lost line-of-sight). |
| `BOOL IS_PLAYER_DEAD(Player player)` | True if player is dead. |
| `BOOL IS_PLAYER_PLAYING(Player player)` | True if player exists and is actively playing. |
| `BOOL IS_PLAYER_CONTROL_ON(Player player)` | True if player input control is enabled (false in cutscenes/restraints). |
| `BOOL IS_PLAYER_SCRIPT_CONTROL_ON(Player player)` | True if script control is enabled for player. |
| `BOOL IS_PLAYER_BEING_ARRESTED(Player player, BOOL atArresting)` | `atArresting`: check active arrest state -> True if being busted. |
| `BOOL IS_PLAYER_CLIMBING(Player player)` | True if player ped is currently climbing. |
| `BOOL IS_PLAYER_PRESSING_HORN(Player player)` | True if player is holding vehicle horn. |
| `BOOL IS_PLAYER_RIDING_TRAIN(Player player)` | True if riding a train. |
| `BOOL HAS_PLAYER_LEFT_THE_WORLD(Player player)` | True if outside world bounds. |
| `Vehicle GET_PLAYERS_LAST_VEHICLE()` | Returns handle of the last vehicle driven/used by the local player. |
| `BOOL IS_PLAYER_TARGETTING_ANYTHING(Player player)` | True if locking onto / targeting any entity. |
| `BOOL IS_PLAYER_TARGETTING_ENTITY(Player player, Entity entity)` | True if targeting specific `entity`. |
| `BOOL GET_PLAYER_TARGET_ENTITY(Player player, Entity* entity)` | Writes locked-on target handle to `*entity`; returns true if valid. |
| `BOOL IS_PLAYER_FREE_AIMING(Player player)` | True if holding free aim (right mouse / LT). |
| `BOOL IS_PLAYER_FREE_AIMING_AT_ENTITY(Player player, Entity entity)` | True if free-aim reticle is over `entity`. |
| `BOOL GET_ENTITY_PLAYER_IS_FREE_AIMING_AT(Player player, Entity* entity)` | Writes entity under free-aim crosshair to `*entity`; returns true if hitting an entity. |
| `BOOL CAN_PED_HEAR_PLAYER(Player player, Ped ped)` | True if `ped` can hear noise from `player`. |
| `float GET_PLAYER_CURRENT_STEALTH_NOISE(Player player)` | Returns current stealth noise level emitted by player. |
| `float GET_PLAYER_SPRINT_STAMINA_REMAINING(Player player)` | Returns remaining sprint stamina (`0.0–100.0`). |
| `float GET_PLAYER_SPRINT_TIME_REMAINING(Player player)` | Returns remaining sprint duration in seconds. |
| `float GET_PLAYER_UNDERWATER_TIME_REMAINING(Player player)` | Returns remaining breath/oxygen time underwater before drowning. |
| `int GET_PLAYER_MAX_ARMOUR(Player player)` | Returns player max armor cap. |
| `int GET_PLAYER_GROUP(Player player)` | Returns group ID containing followers/companions. |
| `int GET_TIME_SINCE_PLAYER_HIT_VEHICLE(Player player)` | Milliseconds since player last collided with a vehicle. |
| `int GET_TIME_SINCE_PLAYER_HIT_PED(Player player)` | Milliseconds since player last hit a ped. |
| `int GET_TIME_SINCE_PLAYER_DROVE_ON_PAVEMENT(Player player)` | Milliseconds since player last drove on sidewalk/pavement. |
| `int GET_TIME_SINCE_PLAYER_DROVE_AGAINST_TRAFFIC(Player player)` | Milliseconds since player last drove wrong-way into oncoming lanes. |
| `BOOL HAS_PLAYER_DAMAGED_AT_LEAST_ONE_PED(Player player)` | True if player damaged any ped since last reset/frame window. |
| `BOOL HAS_PLAYER_DAMAGED_AT_LEAST_ONE_NON_ANIMAL_PED(Player player)` | True if player damaged a human ped. |
| `BOOL HAS_PLAYER_BEEN_SPOTTED_IN_STOLEN_VEHICLE(Player player)` | True if witnessed/flagged driving a stolen vehicle. |
| `int GET_TIME_SINCE_LAST_ARREST()` | Milliseconds since last arrest. |
| `int GET_TIME_SINCE_LAST_DEATH()` | Milliseconds since last death. |
| `BOOL IS_SPECIAL_ABILITY_UNLOCKED(Hash playerModel)` | True if character special ability is unlocked. |
| `BOOL IS_SPECIAL_ABILITY_ACTIVE(Player player)` | True if Michael/Franklin/Trevor special ability is active. |
| `BOOL IS_SPECIAL_ABILITY_METER_FULL(Player player)` | True if special ability meter is full. |
| `BOOL IS_SPECIAL_ABILITY_ENABLED(Player player)` | True if special ability can be used. |
| `BOOL GET_PLAYER_INVINCIBLE(Player player)` | True if invincibility is active. |
| `BOOL GET_PLAYER_HAS_RESERVE_PARACHUTE(Player player)` | True if carrying reserve chute. |
| `BOOL IS_PLAYER_FREE_FOR_AMBIENT_TASK(Player player)` | True if player is available for ambient encounters/events. |
| `BOOL CAN_PLAYER_START_MISSION(Player player)` | True if no blocker prevents starting a mission. |
| `BOOL IS_PLAYER_READY_FOR_CUTSCENE(Player player)` | True if ready for cutscene playback. |
| `BOOL IS_PLAYER_ONLINE()` / `IS_PLAYER_LOGGING_IN_NP()` / `IS_SYSTEM_UI_BEING_DISPLAYED()` | Online session / platform UI state checks. |
| `BOOL IS_PLAYER_TELEPORT_ACTIVE()` / `BOOL _HAS_PLAYER_TELEPORT_FINISHED(Player player)` | Script teleport status checks. |

---

### `ENTITY` Namespace
Applies to any `Entity` handle (`Ped`, `Vehicle`, `Object`).

| Signature | Parameters & Explanation |
|---|---|
| `BOOL DOES_ENTITY_EXIST(Entity entity)` | Always verify before calling getters on a handle. |
| `BOOL IS_AN_ENTITY(Entity entity)` / `IS_ENTITY_A_PED` / `IS_ENTITY_A_VEHICLE` / `IS_ENTITY_AN_OBJECT` / `IS_ENTITY_A_MISSION_ENTITY` | Type and persistence checks (`int GET_ENTITY_TYPE(Entity)` returns `0=None, 1=Ped, 2=Vehicle, 3=Object`). |
| `Ped GET_PED_INDEX_FROM_ENTITY_INDEX(Entity entity)` / `GET_VEHICLE_INDEX_FROM_ENTITY_INDEX` / `GET_OBJECT_INDEX_FROM_ENTITY_INDEX` | Cast `Entity` handle to typed handle. |
| `Hash GET_ENTITY_MODEL(Entity entity)` | Returns 32-bit model hash (`Vehicle`/`Ped`/`Object`). |
| `Vector3 GET_ENTITY_COORDS(Entity entity, BOOL alive)` | `alive`: usually `TRUE` (checks ped alive state) -> World position `(x, y, z)`. |
| `float GET_ENTITY_HEADING(Entity entity)` | Compass heading in degrees (`0.0–360.0`). |
| `float _GET_ENTITY_PHYSICS_HEADING(Entity entity)` | Heading derived from physics matrix. |
| `Vector3 GET_ENTITY_ROTATION(Entity entity, int rotationOrder)` | Euler angles `(pitch, roll, yaw)` in degrees; `rotationOrder` typically `2`. |
| `void GET_ENTITY_QUATERNION(Entity entity, float* x, float* y, float* z, float* w)` | Orientation quaternion `(x, y, z, w)`. |
| `float GET_ENTITY_PITCH(Entity entity)` / `float GET_ENTITY_ROLL(Entity entity)` | Pitch / roll angles in degrees. |
| `Vector3 GET_ENTITY_FORWARD_VECTOR(Entity entity)` | Unit forward vector `(x, y, z)`. |
| `float GET_ENTITY_FORWARD_X(Entity entity)` / `float GET_ENTITY_FORWARD_Y(Entity entity)` | X/Y components of forward unit vector. |
| `Vector3 GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(Entity entity, float offsetX, float offsetY, float offsetZ)` | Converts local entity-relative offset (`+Y` forward, `+X` right, `+Z` up) to world coordinates (great for raycast endpoints). |
| `Vector3 GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(Entity entity, float posX, float posY, float posZ)` | Converts a world coordinate into entity-local coordinates. |
| `float GET_ENTITY_SPEED(Entity entity)` | Scalar speed in **m/s** (`* 3.6f` = km/h). |
| `Vector3 GET_ENTITY_SPEED_VECTOR(Entity entity, BOOL relative)` | Velocity vector in m/s; `relative=TRUE` gives local `(lateral, forward, vertical)` speed! |
| `Vector3 GET_ENTITY_VELOCITY(Entity entity)` | World-space velocity vector `(vx, vy, vz)` in m/s. |
| `Vector3 GET_ENTITY_ROTATION_VELOCITY(Entity entity)` | Angular velocity vector `(wx, wy, wz)`. |
| `float GET_ENTITY_HEIGHT(Entity entity, float X, float Y, float Z, BOOL atTop, BOOL inWorldCoords)` | Height relative to `(X,Y,Z)`. |
| `float GET_ENTITY_HEIGHT_ABOVE_GROUND(Entity entity)` | Distance from entity's base/center to ground directly beneath (`> 0` when airborne). |
| `int GET_ENTITY_HEALTH(Entity entity)` / `int GET_ENTITY_MAX_HEALTH(Entity entity)` | Current and max HP (`~100–200` for peds; `1000` typical for vehicles). |
| `BOOL IS_ENTITY_DEAD(Entity entity)` | True if HP `<= 0` or dead state. |
| `BOOL HAS_ENTITY_BEEN_DAMAGED_BY_ANY_OBJECT(Entity entity)` / `_PED` / `_VEHICLE` | True if damaged by object, ped, or vehicle respectively. |
| `BOOL HAS_ENTITY_BEEN_DAMAGED_BY_ENTITY(Entity entity1, Entity entity2, BOOL p2)` | True if `entity1` was damaged by `entity2`. |
| `BOOL HAS_ENTITY_COLLIDED_WITH_ANYTHING(Entity entity)` | True if entity collided with map/prop/ped/vehicle on last physics step. |
| `Hash GET_LAST_MATERIAL_HIT_BY_ENTITY(Entity entity)` | Surface material hash from last collision. |
| `Vector3 GET_COLLISION_NORMAL_OF_LAST_HIT_FOR_ENTITY(Entity entity)` | Surface normal vector of last collision impact. |
| `BOOL HAS_ENTITY_CLEAR_LOS_TO_ENTITY(Entity entity1, Entity entity2, int traceType)` | Line-of-sight check between two entities (`traceType` e.g. `17` for map+vehicles+objects). |
| `BOOL HAS_ENTITY_CLEAR_LOS_TO_ENTITY_IN_FRONT(Entity entity1, Entity entity2)` | LOS check restricted to `entity1`'s forward FOV. |
| `BOOL IS_ENTITY_IN_AIR(Entity entity)` | True if entity is airborne / off ground. |
| `BOOL IS_ENTITY_IN_WATER(Entity entity)` | True if entity touches water. |
| `float GET_ENTITY_SUBMERGED_LEVEL(Entity entity)` | Fraction `0.0–1.0` submerged in water. |
| `BOOL IS_ENTITY_UPRIGHT(Entity entity, float angle)` | True if tilt from vertical `<= angle` degrees. |
| `float GET_ENTITY_UPRIGHT_VALUE(Any entity)` | Numeric upright alignment (`1.0` = flat upright, `-1.0` = upside down). |
| `BOOL IS_ENTITY_UPSIDEDOWN(Entity entity)` | True if entity is flipped upside down. |
| `BOOL IS_ENTITY_ON_SCREEN(Entity entity)` | True if entity is inside camera frustum. |
| `BOOL IS_ENTITY_OCCLUDED(Entity entity)` | True if occluded behind world geometry. |
| `BOOL IS_ENTITY_VISIBLE(Entity entity)` / `IS_ENTITY_VISIBLE_TO_SCRIPT` | Visibility flags. |
| `BOOL IS_ENTITY_STATIC(Entity entity)` | True if non-dynamic static entity. |
| `BOOL IS_ENTITY_ATTACHED(Entity entity)` / `_TO_ANY_OBJECT` / `_TO_ANY_PED` / `_TO_ANY_VEHICLE` / `_TO_ENTITY` | Attachment checks; `Entity GET_ENTITY_ATTACHED_TO(Entity)` returns parent entity. |
| `BOOL IS_ENTITY_TOUCHING_ENTITY(Entity entity, Entity targetEntity)` / `IS_ENTITY_TOUCHING_MODEL(Entity, Hash)` | Contact overlap checks. |
| `BOOL IS_ENTITY_AT_COORD(Entity, float posX, float posY, float posZ, float sizeX, float sizeY, float sizeZ, BOOL p7, BOOL p8, int p9)` | Proximity box check around world coord. |
| `BOOL IS_ENTITY_AT_ENTITY(Entity entity1, Entity entity2, float sizeX, float sizeY, float sizeZ, BOOL p5, BOOL p6, int p7)` | Proximity box check against `entity2`. |
| `BOOL IS_ENTITY_IN_AREA(Entity, float x1, float y1, float z1, float x2, float y2, float z2, BOOL p7, BOOL p8, Any p9)` / `IS_ENTITY_IN_ANGLED_AREA` | Axis-aligned / oriented box containment checks. |
| `BOOL IS_ENTITY_IN_ZONE(Entity entity, char* zone)` | True if inside named zone (e.g., `"AIRP"`, `"DOWNT"`). |
| `int GET_ENTITY_BONE_INDEX_BY_NAME(Entity entity, char* boneName)` | Lookup bone index by name (e.g. vehicle chassis/wheel/door bones). |
| `Vector3 GET_WORLD_POSITION_OF_ENTITY_BONE(Entity entity, int boneIndex)` | World position of specified bone. |
| `Player GET_NEAREST_PLAYER_TO_ENTITY(Entity entity)` / `GET_NEAREST_PLAYER_TO_ENTITY_ON_TEAM` | Closest player handle to entity. |
| `int _GET_ENTITY_POPULATION_TYPE(Entity entity)` | Population type (ambient, mission, random, etc.). |
| `BOOL IS_ENTITY_PLAYING_ANIM(Entity entity, char* animDict, char* animName, int p4)` / `HAS_ENTITY_ANIM_FINISHED` / `GET_ENTITY_ANIM_CURRENT_TIME` | Active animation queries. |

---

### `PED` Namespace
| Signature | Parameters & Explanation |
|---|---|
| `BOOL IS_PED_IN_ANY_VEHICLE(Ped ped, BOOL atGetIn)` | True if seated inside any vehicle (`atGetIn=TRUE` includes entering animation). |
| `BOOL IS_PED_IN_VEHICLE(Ped ped, Vehicle vehicle, BOOL atGetIn)` | True if in specific `vehicle`. |
| `BOOL IS_PED_SITTING_IN_ANY_VEHICLE(Ped ped)` / `IS_PED_SITTING_IN_VEHICLE(Ped ped, Vehicle vehicle)` | True only when seated (excludes entering/exiting). |
| `BOOL IS_PED_GETTING_INTO_A_VEHICLE(Ped ped)` | True while performing enter-vehicle animation. |
| `BOOL IS_PED_TRYING_TO_ENTER_A_LOCKED_VEHICLE(Ped ped)` | True if pulling handle of a locked door. |
| `Vehicle GET_VEHICLE_PED_IS_IN(Ped ped, BOOL getLastVehicle)` | Returns current vehicle (`getLastVehicle=TRUE` returns previous vehicle if on foot). |
| `Vehicle GET_VEHICLE_PED_IS_USING(Ped ped)` | Returns vehicle currently being used/entered. |
| `Vehicle GET_VEHICLE_PED_IS_TRYING_TO_ENTER(Ped ped)` | Target vehicle ped is walking/reaching to enter. |
| `int GET_SEAT_PED_IS_TRYING_TO_ENTER(Ped ped)` | Target seat index (see `eVehicleSeat`). |
| `BOOL IS_PED_ON_FOOT(Ped ped)` | True if not in/on any vehicle. |
| `BOOL IS_PED_ON_ANY_BIKE(Ped ped)` / `IS_PED_IN_ANY_BOAT` / `IS_PED_IN_ANY_SUB` / `IS_PED_IN_ANY_HELI` / `IS_PED_IN_ANY_PLANE` / `IS_PED_IN_FLYING_VEHICLE` / `IS_PED_IN_ANY_POLICE_VEHICLE` / `IS_PED_IN_ANY_TAXI` / `IS_PED_IN_ANY_TRAIN` | Vehicle-category occupancy predicates for `ped`. |
| `BOOL IS_PED_ON_VEHICLE(Ped ped)` / `IS_PED_ON_SPECIFIC_VEHICLE(Ped ped, Vehicle)` | True if standing on top of a vehicle. |
| `BOOL IS_PED_STOPPED(Ped ped)` | True if ped velocity is near zero. |
| `BOOL IS_PED_JUMPING(Ped ped)` / `IS_PED_CLIMBING` / `IS_PED_VAULTING` / `IS_PED_FALLING` / `IS_PED_DIVING` / `IS_PED_DUCKING` / `IS_PED_PRONE` | Locomotion/posture checks. |
| `BOOL IS_PED_SWIMMING(Ped ped)` / `IS_PED_SWIMMING_UNDER_WATER(Ped ped)` | Surface and underwater swimming checks. |
| `BOOL IS_PED_RAGDOLL(Ped ped)` / `IS_PED_RUNNING_RAGDOLL_TASK(Ped ped)` / `CAN_PED_RAGDOLL(Ped ped)` | Ragdoll/knockdown state. |
| `BOOL IS_PED_IN_PARACHUTE_FREE_FALL(Ped ped)` / `GET_PED_PARACHUTE_STATE(Ped ped)` / `GET_PED_PARACHUTE_LANDING_TYPE(Ped ped)` | Skydiving & parachute landing states. |
| `BOOL IS_PED_JUMPING_OUT_OF_VEHICLE(Ped ped)` / `IS_PED_HANGING_ON_TO_VEHICLE(Ped ped)` | Eject / hang-on checks. |
| `BOOL IS_PED_IN_COMBAT(Ped ped, Ped target)` / `CAN_PED_IN_COMBAT_SEE_TARGET(Ped ped, Ped target)` | Combat engagement & target visibility against `target` (`0` = any). |
| `BOOL IS_PED_SHOOTING(Ped ped)` | True if firing a weapon this frame. |
| `BOOL IS_PED_SHOOTING_IN_AREA(Ped, float x1, y1, z1, x2, y2, z2, BOOL p7, BOOL p8)` / `IS_ANY_PED_SHOOTING_IN_AREA` | Gunfire detection inside box. |
| `BOOL IS_PED_RELOADING(Ped ped)` / `IS_PED_AIMING_FROM_COVER(Ped ped)` / `IS_PED_IN_COVER(Ped ped, BOOL p1)` | Gunplay/cover status. |
| `BOOL IS_PED_IN_MELEE_COMBAT(Ped ped)` / `Ped GET_MELEE_TARGET_FOR_PED(Ped ped)` | Active fist/melee fight & target ped. |
| `BOOL IS_PED_DOING_DRIVEBY(Ped ped)` / `IS_PED_PLANTING_BOMB(Ped ped)` | Drive-by / explosive placement. |
| `BOOL IS_PED_JACKING(Ped ped)` / `IS_PED_BEING_JACKED(Ped ped)` / `Ped GET_PEDS_JACKER(Ped)` / `Ped GET_JACK_TARGET(Ped)` | Carjacking checks. |
| `BOOL IS_PED_PERFORMING_STEALTH_KILL(Ped)` / `IS_PED_BEING_STEALTH_KILLED(Ped)` / `WAS_PED_KILLED_BY_STEALTH(Ped)` / `WAS_PED_KILLED_BY_TAKEDOWN(Ped)` | Stealth melee checks. |
| `BOOL IS_PED_FLEEING(Ped ped)` / `IS_PED_EVASIVE_DIVING(Ped ped, Entity* evadingEntity)` | Panic/flee/dodge state. |
| `BOOL IS_PED_INJURED(Ped ped)` / `IS_PED_HURT(Ped ped)` / `IS_PED_FATALLY_INJURED(Ped ped)` / `IS_PED_DEAD_OR_DYING(Ped ped, BOOL p1)` | Injury and death status. |
| `Entity _GET_PED_KILLER(Ped ped)` | Returns entity (`Ped`/`Vehicle`) that killed `ped`! Great for counting NPC kills by player. |
| `Hash GET_PED_CAUSE_OF_DEATH(Ped ped)` | Weapon/damage hash that killed `ped`. |
| `int _GET_PED_TIME_OF_DEATH(Ped ped)` | Game timer timestamp when `ped` died. |
| `BOOL GET_PED_LAST_DAMAGE_BONE(Ped ped, Any* outBone)` | Bone ID last hit on `ped` (compare with `eBone`). |
| `int GET_PED_ARMOUR(Ped ped)` / `int GET_PED_MAX_HEALTH(Ped ped)` / `int GET_PED_MONEY(Ped ped)` | Armor (`0–100`), max HP, and carried cash. |
| `int GET_PED_ACCURACY(Ped ped)` / `Any GET_PED_ALERTNESS(Ped ped)` | AI accuracy & alertness level. |
| `BOOL GET_PED_STEALTH_MOVEMENT(Ped ped)` / `IS_PED_RUNNING_MOBILE_PHONE_TASK(Ped ped)` / `IS_PED_WEARING_HELMET(Ped ped)` | Stealth crouch, phone usage, helmet status. |
| `BOOL IS_PED_A_PLAYER(Ped ped)` / `IS_PED_MALE(Ped ped)` / `IS_PED_HUMAN(Ped ped)` / `int GET_PED_TYPE(Ped ped)` | Ped classification (`GET_PED_TYPE`: civilian, cop, gang, animal, etc.). |
| `BOOL IS_PED_FACING_PED(Ped ped1, Player ped2, float angle)` | True if `ped1` faces `ped2` within `angle` degrees. |
| `BOOL IS_PED_HEADTRACKING_PED(Ped ped1, Ped ped2)` / `IS_PED_HEADTRACKING_ENTITY(Ped, Entity)` | Head-tracking checks. |
| `int GET_RELATIONSHIP_BETWEEN_PEDS(Ped ped1, Ped ped2)` / `GET_PED_RELATIONSHIP_GROUP_HASH(Ped)` | Relationship enum (`eRelationship`: Companion=0..Hate=5). |
| `int GET_PED_NEARBY_VEHICLES(Ped ped, int* sizeAndVehs)` | `sizeAndVehs[0]` = max count allocated; fills array with nearby `Vehicle` handles and returns count. |
| `int GET_PED_NEARBY_PEDS(Ped ped, int* sizeAndPeds, int pedTypeToIgnore)` | `sizeAndPeds[0]` = max count allocated; fills array with nearby `Ped` handles and returns count. |
| `BOOL GET_CLOSEST_PED(float x, float y, float z, float radius, BOOL p4, BOOL p5, Ped* outPed, BOOL p7, BOOL p8, int pedType)` | Finds closest matching ped within `radius`; writes to `*outPed`. |
| `Ped GET_RANDOM_PED_AT_COORD(float x, y, z, float xRadius, yRadius, zRadius, int pedType)` | Random ped in box (`pedType = -1` for any). |
| `BOOL IS_COP_PED_IN_AREA_3D(float x1, y1, z1, float x2, y2, z2)` / `IS_ANY_PED_NEAR_POINT(float x, y, z, float radius)` | Spatial cop/ped presence checks. |
| `Vector3 GET_PED_BONE_COORDS(Ped ped, int boneId, float offsetX, float offsetY, float offsetZ)` / `int GET_PED_BONE_INDEX(Ped, int boneId)` | World coords / index for bone (use `eBone`, e.g., `SKEL_Head = 0x796e`). |
| `Vector3 GET_PED_EXTRACTED_DISPLACEMENT(Ped ped, BOOL p1)` | Animation-driven displacement vector. |

---

### `VEHICLE` Namespace
| Signature | Parameters & Explanation |
|---|---|
| `BOOL IS_VEHICLE_DRIVEABLE(Vehicle vehicle, BOOL isOnFireCheck)` | True if vehicle is intact enough to drive. |
| `BOOL _IS_VEHICLE_ENGINE_ON(Vehicle vehicle)` | True if engine is currently running. |
| `float GET_VEHICLE_ENGINE_HEALTH(Vehicle vehicle)` | Engine health (`1000.0` pristine; `< 0` burning/destroyed). |
| `float GET_VEHICLE_BODY_HEALTH(Vehicle vehicle)` / `float _GET_VEHICLE_BODY_HEALTH_2(Any p0)` | Body shell health (`1000.0` pristine). |
| `float GET_VEHICLE_PETROL_TANK_HEALTH(Vehicle vehicle)` | Fuel tank health (`~1000.0` pristine). |
| `BOOL _IS_VEHICLE_DAMAGED(Vehicle vehicle)` | True if vehicle has sustained any damage. |
| `Vector3 GET_VEHICLE_DEFORMATION_AT_POS(Vehicle vehicle, float offsetX, float offsetY, float offsetZ)` | Mesh deformation vector at local vehicle offset. |
| `Hash GET_VEHICLE_CAUSE_OF_DESTRUCTION(Vehicle vehicle)` | Weapon/reason hash if destroyed. |
| `float _GET_VEHICLE_SPEED(Vehicle vehicle)` | Vehicle speed (also compare `ENTITY::GET_ENTITY_SPEED(vehicle)`). |
| `float GET_VEHICLE_ACCELERATION(Vehicle vehicle)` / `GET_VEHICLE_MAX_BRAKING` / `GET_VEHICLE_MAX_TRACTION` / `_GET_VEHICLE_MAX_SPEED(Hash modelHash)` | Per-vehicle & per-model performance stats. |
| `float GET_VEHICLE_CLASS_MAX_ACCELERATION(int vehClass)` / `_BRAKING` / `_TRACTION` / `_AGILITY` | Class-level reference stats. |
| `BOOL IS_VEHICLE_STOPPED(Vehicle vehicle)` | True if stationary. |
| `BOOL IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS(Vehicle vehicle)` | True if AI/player vehicle is stopped for a red traffic light. |
| `BOOL IS_VEHICLE_ON_ALL_WHEELS(Vehicle vehicle)` | True if all wheels touch ground (`FALSE` when jumping/flipping/tilted). |
| `BOOL IS_VEHICLE_IN_BURNOUT(Vehicle vehicle)` | True if tires are spinning in burnout. |
| `BOOL IS_VEHICLE_STUCK_ON_ROOF(Vehicle vehicle)` | True if overturned and stuck on roof. |
| `BOOL IS_VEHICLE_STUCK_TIMER_UP(Vehicle vehicle, int p1, int p2)` | Native stuck-timer trigger check (`p1`: timer type 0–3, `p2`: threshold ms). |
| `BOOL IS_VEHICLE_TYRE_BURST(Vehicle vehicle, int wheelID, BOOL completely)` | True if tire `wheelID` (0=FL,1=FR,4=RL,5=RR) is flat (`completely=TRUE` for blown to rim). |
| `BOOL IS_VEHICLE_DOOR_DAMAGED(Vehicle veh, int doorID)` / `IS_VEHICLE_DOOR_FULLY_OPEN` / `float GET_VEHICLE_DOOR_ANGLE_RATIO(Vehicle, int door)` | Door damage/open status (see `eVehicleDoor`). |
| `BOOL IS_VEHICLE_WINDOW_INTACT(Vehicle vehicle, int windowIndex)` / `BOOL _ARE_ALL_VEHICLE_WINDOWS_INTACT(Vehicle)` | Glass intact check (see `eVehicleWindow`). |
| `BOOL IS_VEHICLE_BUMPER_BROKEN_OFF(Vehicle vehicle, BOOL front)` | Bumper fallen off (`front=TRUE` front bumper, `FALSE` rear). |
| `BOOL _IS_HEADLIGHT_L_BROKEN(Vehicle)` / `_IS_HEADLIGHT_R_BROKEN(Vehicle)` | Headlight damage checks. |
| `float _GET_HELI_MAIN_ROTOR_HEALTH(Vehicle)` / `_GET_HELI_TAIL_ROTOR_HEALTH` / `_GET_HELI_ENGINE_HEALTH` | Helicopter component healths. |
| `int _GET_VEHICLE_LANDING_GEAR(Vehicle vehicle)` | Plane landing gear state (see `eVehicleLandingGear`). |
| `int GET_VEHICLE_NUMBER_OF_PASSENGERS(Vehicle vehicle)` / `int GET_VEHICLE_MAX_NUMBER_OF_PASSENGERS(Vehicle vehicle)` | Occupied vs max passenger seats (excludes driver). |
| `BOOL IS_VEHICLE_SEAT_FREE(Vehicle vehicle, int seatIndex)` / `BOOL _IS_ANY_VEHICLE_SEAT_EMPTY(Vehicle)` | Seat availability (see `eVehicleSeat`: `-1` = driver). |
| `Ped GET_PED_IN_VEHICLE_SEAT(Vehicle vehicle, int seatIndex)` / `Ped GET_LAST_PED_IN_VEHICLE_SEAT(Vehicle, int seatIndex)` | Current/last `Ped` in seat (`-1` = driver). |
| `Ped _GET_PED_USING_VEHICLE_DOOR(Vehicle vehicle, int doorIndex)` | Ped currently opening/using `doorIndex`. |
| `int GET_VEHICLE_DOOR_LOCK_STATUS(Vehicle vehicle)` | Lock status (`eVehicleLockStatus`). *(Used in `RLTelemetry.cs`)* |
| `BOOL GET_VEHICLE_DOORS_LOCKED_FOR_PLAYER(Vehicle vehicle, Player player)` | True if locked specifically for `player`. |
| `BOOL IS_VEHICLE_STOLEN(Vehicle vehicle)` | True if vehicle is flagged stolen. |
| `BOOL _GET_VEHICLE_OWNER(Vehicle vehicle, Entity* entity)` | Writes owner entity if set. |
| `BOOL IS_VEHICLE_SIREN_ON(Vehicle vehicle)` / `IS_VEHICLE_ALARM_ACTIVATED(Vehicle)` / `IS_TAXI_LIGHT_ON(Vehicle)` / `IS_VEHICLE_SEARCHLIGHT_ON(Vehicle)` | Siren, alarm, taxi sign, heli searchlight state. |
| `BOOL GET_VEHICLE_LIGHTS_STATE(Vehicle vehicle, int* lightsOn, int* highbeamsOn)` | Headlight & high-beam boolean flags. |
| `BOOL IS_VEHICLE_IN_GARAGE_AREA(char* garageName, Vehicle vehicle)` | True if inside named garage. |
| `int GET_VEHICLE_CLASS(Vehicle vehicle)` / `int GET_VEHICLE_CLASS_FROM_NAME(Hash modelHash)` | Returns `eVehicleClass` (`0=Compacts..21=Trains`). |
| `char* GET_DISPLAY_NAME_FROM_VEHICLE_MODEL(Hash modelHash)` | GXT label key for vehicle model name. |
| `BOOL IS_THIS_MODEL_A_CAR` / `_A_BIKE` / `_A_BICYCLE` / `_A_QUADBIKE` / `_A_BOAT` / `_A_SUBMERSIBLE` / `_A_HELI` / `_A_PLANE` / `_A_TRAIN(Hash model)` | Model category boolean helpers. |
| `BOOL IS_BIG_VEHICLE(Vehicle vehicle)` / `DOES_VEHICLE_HAVE_ROOF` / `DOES_VEHICLE_HAVE_WEAPONS` / `IS_VEHICLE_A_CONVERTIBLE` / `GET_CONVERTIBLE_ROOF_STATE` | Vehicle capabilities and convertible roof (`eVehicleRoofState`). |
| `Vehicle GET_CLOSEST_VEHICLE(float x, y, z, float radius, Hash modelHash, int flags)` | Nearest vehicle (`modelHash=0` for any, common `flags=70` or `71`). |
| `Vehicle GET_RANDOM_VEHICLE_IN_SPHERE(float x, y, z, float radius, Hash modelHash, int flags)` | Random vehicle in sphere. |
| `BOOL IS_ANY_VEHICLE_NEAR_POINT(float x, y, z, float radius)` / `IS_COP_VEHICLE_IN_AREA_3D(float x1, x2, y1, y2, z1, z2)` | Spatial vehicle / police cruiser checks. |
| `float GET_VEHICLE_DIRT_LEVEL(Vehicle)` / `float _GET_VEHICLE_SUSPENSION_HEIGHT(Vehicle)` | Dirt accumulation (`0.0–15.0`) and suspension offset. |
| `BOOL GET_VEHICLE_TRAILER_VEHICLE(Vehicle vehicle, Vehicle* trailer)` / `IS_VEHICLE_ATTACHED_TO_TRAILER` / `IS_VEHICLE_ATTACHED_TO_TOW_TRUCK` / `GET_ENTITY_ATTACHED_TO_TOW_TRUCK` | Trailer/tow-truck queries. |

---

### `CAM` Namespace
| Signature | Parameters & Explanation |
|---|---|
| `Vector3 GET_GAMEPLAY_CAM_COORD()` / `Vector3 _GET_GAMEPLAY_CAM_COORDS()` | Active player camera world position. |
| `Vector3 GET_GAMEPLAY_CAM_ROT(Any rotationOrder)` | Active camera Euler rotation `(pitch, yaw/roll order)` — typically `rotationOrder = 2` (`X`=pitch, `Z`=yaw). *(Used in `RLTelemetry.cs`)* |
| `float GET_GAMEPLAY_CAM_RELATIVE_HEADING()` | Camera horizontal yaw **relative to player ped heading** (`0` = directly behind looking forward; `+-180` = facing player). |
| `float GET_GAMEPLAY_CAM_RELATIVE_PITCH()` | Camera vertical pitch relative to horizontal (`< 0` looking down, `> 0` looking up). |
| `float GET_GAMEPLAY_CAM_FOV()` | Vertical field-of-view in degrees. |
| `float _GET_GAMEPLAY_CAM_ZOOM()` | Current camera zoom factor. |
| `BOOL IS_GAMEPLAY_CAM_LOOKING_BEHIND()` | True if holding Look Behind (`C`). |
| `BOOL IS_GAMEPLAY_CAM_RENDERING()` / `IS_GAMEPLAY_CAM_SHAKING()` | Active rendering & camera shake checks. |
| `BOOL IS_FOLLOW_PED_CAM_ACTIVE()` / `int GET_FOLLOW_PED_CAM_VIEW_MODE()` / `Any GET_FOLLOW_PED_CAM_ZOOM_LEVEL()` | On-foot follow camera state & view mode (`0=Near, 1=Med, 2=Far, 4=FirstPerson`). |
| `BOOL IS_FOLLOW_VEHICLE_CAM_ACTIVE()` / `int GET_FOLLOW_VEHICLE_CAM_VIEW_MODE()` / `Any GET_FOLLOW_VEHICLE_CAM_ZOOM_LEVEL()` | Vehicle follow camera state & view mode. |
| `BOOL IS_AIM_CAM_ACTIVE()` / `IS_FIRST_PERSON_AIM_CAM_ACTIVE()` / `IS_CINEMATIC_CAM_RENDERING()` | Weapon aim & cinematic camera state. |
| `BOOL IS_SPHERE_VISIBLE(float x, float y, float z, float radius)` | True if a world sphere is visible in the current camera view. |
| `BOOL IS_SCREEN_FADED_OUT()` / `IS_SCREEN_FADED_IN()` / `IS_SCREEN_FADING_OUT()` / `IS_SCREEN_FADING_IN()` | Detects black screen fades / respawn transitions. |
| `Cam GET_RENDERING_CAM()` / `Vector3 GET_CAM_COORD(Cam)` / `Vector3 GET_CAM_ROT(Cam, Any p1)` / `float GET_CAM_FOV(Cam)` | Scripted camera getters. |

---

### `PATHFIND` & `WORLDPROBE` Namespaces

#### `PATHFIND` (Roads, Navmesh & Routing)
| Signature | Parameters & Explanation |
|---|---|
| `BOOL IS_POINT_ON_ROAD(float x, float y, float z, Entity entity)` | True if `(x, y, z)` lies on a drivable road surface. *(Used in `RLTelemetry.cs`)* |
| `BOOL GET_CLOSEST_VEHICLE_NODE(float x, y, z, Vector3* outPosition, int nodeType, float p5, float p6)` | Nearest road node (`nodeType`: `0`=paved, `1`=all roads). |
| `BOOL GET_CLOSEST_VEHICLE_NODE_WITH_HEADING(float x, y, z, Vector3* outPosition, float* outHeading, int nodeType, float p6, int p7)` | Nearest road node position **and** lane traffic heading. *(Used in `RLTelemetry.cs`)* |
| `BOOL GET_CLOSEST_MAJOR_VEHICLE_NODE(float x, y, z, Vector3* outPosition, float unknown1, int unknown2)` | Nearest main arterial/highway road node. |
| `BOOL GET_NTH_CLOSEST_VEHICLE_NODE(float x, y, z, int nthClosest, Vector3* outPosition, Any u1, u2, u3)` | Returns `nthClosest` road node. |
| `BOOL GET_NTH_CLOSEST_VEHICLE_NODE_WITH_HEADING(...)` / `_ID` / `_ID_WITH_HEADING` | Ranked nearby road nodes with node ID & heading. |
| `BOOL GET_NTH_CLOSEST_VEHICLE_NODE_FAVOUR_DIRECTION(float x, y, z, float desiredX, desiredY, desiredZ, int nthClosest, Vector3* outPosition, float* outHeading, int p9, Any p10, p11)` | Nearest road node heading toward `(desiredX, desiredY, desiredZ)`. |
| `BOOL GET_VEHICLE_NODE_PROPERTIES(float x, y, z, Any* density, Any* flags)` | Road traffic density & node flags at coords. |
| `BOOL _GET_SUPPORTS_GPS_ROUTE_FLAG(int nodeID)` / `BOOL _GET_IS_SLOW_ROAD_FLAG(int nodeID)` | Node routing flags. |
| `Any GET_CLOSEST_ROAD(float x, y, z, Any p3..p10)` | Closest road segment endpoints & lane counts. |
| `BOOL GET_SAFE_COORD_FOR_PED(float x, y, z, BOOL onGround, Vector3* outPosition, int flags)` | Safe sidewalk/walkable spawn coord for a ped (`flags`: e.g. `16` = pavement). |
| `void GET_STREET_NAME_AT_COORD(float x, y, z, Hash* streetName, Hash* crossingRoad)` | Street & cross-street name hashes (convert to string with `UI::GET_STREET_NAME_FROM_HASH_KEY`). |
| `float CALCULATE_TRAVEL_DISTANCE_BETWEEN_POINTS(float x1, y1, z1, float x2, y2, z2)` | Approximate road/GPS path distance between two points. |
| `BOOL ARE_ALL_NAVMESH_REGIONS_LOADED()` / `IS_NAVMESH_LOADED_IN_AREA(float x1, y1, z1, x2, y2, z2)` | Pedestrian navmesh streaming checks. |

#### `WORLDPROBE` (Raycasts / Obstacle Distance Sensors)
| Signature | Parameters & Explanation |
|---|---|
| `int _CAST_RAY_POINT_TO_POINT(float x1, y1, z1, float x2, y2, z2, int flags, Entity entity, int p8)` | Casts thin line ray from `(x1,y1,z1)` to `(x2,y2,z2)`, ignoring `entity`, with `eIntersectFlags` (`-1`=everything, `1`=map, `2`=vehicles, `12`=peds, `16`=objects; `p8` typically `7`). Returns `rayHandle`. |
| `Any _CAST_3D_RAY_POINT_TO_POINT(float x1, y1, z1, float x2, y2, z2, float radius, int flags, Entity entity, int p8)` | Capsule/swept-sphere raycast of thickness `radius`. Returns `rayHandle`. |
| `int _GET_RAYCAST_RESULT(int rayHandle, BOOL* hit, Vector3* endCoords, Vector3* surfaceNormal, Entity* entityHit)` | Extracts raycast result: whether anything was hit, exact hit point, surface normal, and hit `Entity` handle. Returns state (`2` = complete). |
| `int _GET_RAYCAST_RESULT_2(int rayHandle, BOOL* hit, Vector3* endCoords, Vector3* surfaceNormal, Hash* _materialHash, Entity* entityHit)` | Same as above plus hit surface `_materialHash`. |

---

### `WEAPON`, `AI`, `CONTROLS` Namespaces

#### `WEAPON`
| Signature | Parameters & Explanation |
|---|---|
| `BOOL GET_CURRENT_PED_WEAPON(Ped ped, Hash* weaponHash, BOOL p2)` | Writes currently held weapon hash (`eWeapon`) to `*weaponHash`. |
| `Hash GET_SELECTED_PED_WEAPON(Ped ped)` | Returns selected weapon hash even while weapon wheel is hidden. |
| `Hash GET_BEST_PED_WEAPON(Ped ped, BOOL p1)` | Best weapon in ped inventory. |
| `BOOL GET_CURRENT_PED_VEHICLE_WEAPON(Ped ped, Hash* weaponHash)` | Active mounted vehicle weapon hash. |
| `Entity GET_CURRENT_PED_WEAPON_ENTITY_INDEX(Ped ped)` / `Entity GET_WEAPON_OBJECT_FROM_PED(Ped, BOOL p1)` | Physical weapon object handle. |
| `BOOL IS_PED_ARMED(Ped ped, int typeFlags)` | True if ped holds a weapon (`typeFlags`: bitmask e.g. `4` guns, `6` melee/guns, `7` all except fists). |
| `BOOL IS_PED_WEAPON_READY_TO_SHOOT(Ped ped)` / `BOOL _IS_PED_RELOADING(Ped ped)` / `BOOL IS_PED_CURRENT_WEAPON_SILENCED(Ped ped)` | Weapon firing readiness, reload, and suppressor status. |
| `BOOL HAS_PED_GOT_WEAPON(Ped ped, Hash weaponHash, BOOL p2)` | Checks ownership of `weaponHash`. |
| `int GET_AMMO_IN_PED_WEAPON(Ped ped, Hash weaponhash)` / `BOOL GET_AMMO_IN_CLIP(Ped, Hash, int* ammo)` / `int GET_MAX_AMMO_IN_CLIP(Ped, Hash, BOOL)` / `BOOL GET_MAX_AMMO(Ped, Hash, int* ammo)` | Total ammo, current magazine count, and max ammo caps. |
| `int GET_PED_AMMO_BY_TYPE(Ped ped, Any ammoType)` / `Any _GET_PED_AMMO_TYPE(Ped ped, Hash weaponHash)` | Ammo lookup by ammo type hash. |
| `float GET_MAX_RANGE_OF_CURRENT_PED_WEAPON(Ped ped)` / `int GET_WEAPON_DAMAGE_TYPE(Hash)` / `Any GET_WEAPONTYPE_GROUP(Hash)` | Effective range, damage class, and weapon group (`eWeaponGroup`). |
| `BOOL GET_PED_LAST_WEAPON_IMPACT_COORD(Ped ped, Vector3* coord)` | World coordinate where ped's last shot hit! |
| `BOOL HAS_PED_BEEN_DAMAGED_BY_WEAPON(Ped ped, Hash weaponHash, int weaponType)` / `HAS_ENTITY_BEEN_DAMAGED_BY_WEAPON` | Checks if entity was damaged by specific weapon/type (`weaponType=2` checks any weapon). |

#### `AI` (Ped Movement & Tasks)
| Signature | Parameters & Explanation |
|---|---|
| `BOOL IS_PED_STILL(Ped ped)` / `IS_PED_WALKING` / `IS_PED_RUNNING` / `IS_PED_SPRINTING` / `IS_PED_STRAFING` | Ground locomotion state flags for any ped! |
| `BOOL IS_MOVE_BLEND_RATIO_STILL(Ped)` / `_WALKING` / `_RUNNING` / `_SPRINTING` | Animation move-blend state checks. |
| `float GET_PED_DESIRED_MOVE_BLEND_RATIO(Ped ped)` | Current desired movement speed ratio (`0.0`=still .. `3.0`=sprint). |
| `BOOL IS_PED_GETTING_UP(Ped ped)` / `IS_PED_IN_WRITHE(Ped ped)` / `IS_PED_BEING_ARRESTED(Ped)` / `IS_PED_CUFFED(Ped)` / `IS_PED_RUNNING_ARREST_TASK(Ped)` | Recovery/writhe/arrest task flags. |
| `int GET_SCRIPT_TASK_STATUS(Ped targetPed, Hash taskHash)` / `BOOL GET_IS_TASK_ACTIVE(Ped ped, int taskNumber)` / `int GET_SEQUENCE_PROGRESS(Ped)` | Task progress checks (`7` = task finished/not running). |
| `int GET_ACTIVE_VEHICLE_MISSION_TYPE(Vehicle veh)` | Active AI driver mission ID. |
| `Any GET_NAVMESH_ROUTE_DISTANCE_REMAINING(Ped ped, Any* p1, Any* p2)` / `Any GET_NAVMESH_ROUTE_RESULT(Ped ped)` | AI navmesh pathfinding distance & state. |
| `BOOL PED_HAS_USE_SCENARIO_TASK(Ped ped)` / `IS_PED_ACTIVE_IN_SCENARIO(Ped ped)` / `IS_SCENARIO_OCCUPIED(...)` | Ambient scenario activity checks. |

#### `CONTROLS` (Player Input Verification)
`index` is usually `0` (player control) or `2` (frontend/menu); `control` uses `eControl` (e.g., `ControlMoveUpOnly=32`, `ControlSprint=21`, `ControlAttack=24`, `ControlVehicleMoveLeftRight=59`).
| Signature | Parameters & Explanation |
|---|---|
| `BOOL IS_CONTROL_PRESSED(int index, int control)` / `IS_CONTROL_JUST_PRESSED` / `IS_CONTROL_RELEASED` / `IS_CONTROL_JUST_RELEASED` | Reads whether key/gamepad action is currently pressed/released (`IS_DISABLED_CONTROL_*` checks even locked controls). |
| `float GET_CONTROL_NORMAL(int index, int control)` / `int GET_CONTROL_VALUE(int index, int control)` | Analog axis `-1.0..1.0` or `0.0..1.0` (`0–255` raw int value) — confirms whether virtual keys (`WASD` / steering / mouse look) actually reached GTA V! |
| `BOOL IS_CONTROL_ENABLED(int index, int control)` | True if control isn't disabled by script/game. |
| `BOOL _GET_LAST_INPUT_METHOD(int index)` | `TRUE` = keyboard & mouse, `FALSE` = controller. |
| `Any GET_LOCAL_PLAYER_AIM_STATE()` / `BOOL IS_LOOK_INVERTED()` | Target-assist mode (`0=Assisted Aim .. 3=Free Aim`) & mouse/stick Y inversion. |

---

### `FIRE`, `WATER`, `TIME`, `ZONE`, `INTERIOR`, `GAMEPLAY`, `OBJECT`, `STATS`, `UI`, `AUDIO`, `GRAPHICS`, `SYSTEM`

#### `FIRE` & `WATER`
- `BOOL IS_ENTITY_ON_FIRE(Entity entity)` — True if ped/vehicle is burning.
- `int GET_NUMBER_OF_FIRES_IN_RANGE(float x, float y, float z, float radius)` / `BOOL GET_CLOSEST_FIRE_POS(Entity* fire, float x, float y, float z)` — Active fire count & nearest fire location *(declared with `Entity* fire` in `natives.h`, used to receive nearest fire coordinates)*.
- `BOOL IS_EXPLOSION_IN_AREA(int explosionType, float x1, y1, z1, float x2, y2, z2)` / `IS_EXPLOSION_IN_SPHERE` / `IS_EXPLOSION_IN_ANGLED_AREA` / `Entity _GET_PED_INSIDE_EXPLOSION_AREA(...)` — Explosion detection (`explosionType = -1` for any, or `eExplosionType`).
- `BOOL GET_WATER_HEIGHT(float x, y, z, float* height)` / `GET_WATER_HEIGHT_NO_WAVES(...)` — Water surface Z elevation at `(x, y, z)`.
- `BOOL TEST_PROBE_AGAINST_WATER` / `TEST_PROBE_AGAINST_ALL_WATER` / `TEST_VERTICAL_PROBE_AGAINST_ALL_WATER(float x, y, z, Any p3, Any* outZ)` — Line/vertical ray checks against water surface.

#### `TIME`, `ZONE` & `INTERIOR`
- `int GET_CLOCK_HOURS()`, `GET_CLOCK_MINUTES()`, `GET_CLOCK_SECONDS()`, `GET_CLOCK_DAY_OF_WEEK()`, `GET_CLOCK_DAY_OF_MONTH()`, `GET_CLOCK_MONTH()`, `GET_CLOCK_YEAR()` — In-game clock & calendar.
- `int GET_MILLISECONDS_PER_GAME_MINUTE()` — Game time scale (normally `2000` ms per game minute).
- `void GET_POSIX_TIME` / `GET_LOCAL_TIME(int* year, month, day, hour, minute, second)` — Real OS clock.
- `char* GET_NAME_OF_ZONE(float x, y, z)` / `int GET_ZONE_AT_COORDS(float x, y, z)` / `int GET_ZONE_SCUMMINESS(int zoneId)` / `Hash GET_HASH_OF_MAP_AREA_AT_COORDS(float x, y, z)` — Neighborhood short code (`"VINE"`, `"DTWN"`, etc.), zone ID, and area crime/scumminess rating.
- `BOOL IS_INTERIOR_SCENE()` / `int GET_INTERIOR_FROM_ENTITY(Entity)` / `int GET_INTERIOR_AT_COORDS(float x, y, z)` / `Hash GET_ROOM_KEY_FROM_ENTITY(Entity)` — Detects whether player is indoors inside an interior MLO vs outdoors.

#### `GAMEPLAY` (World Physics, Weather, Combat Spatial Checks, Timers)
- `Hash _GET_CURRENT_WEATHER_TYPE()` / `Hash _GET_NEXT_WEATHER_TYPE()` / `BOOL IS_PREV_WEATHER_TYPE(char*)` / `IS_NEXT_WEATHER_TYPE(char*)` — Active & upcoming weather hashes/names.
- `void _GET_WEATHER_TYPE_TRANSITION(Any* p0, Any* p1, float* progress_or_time)` — Weather blend state.
- `Any GET_RAIN_LEVEL()` / `Any GET_SNOW_LEVEL()` / `float GET_WIND_SPEED()` / `Vector3 GET_WIND_DIRECTION()` — Precipitation & wind conditions (`GET_RAIN_LEVEL` returns float bit pattern in `Any` / `float` in C#).
- `BOOL GET_MISSION_FLAG()` / `Any GET_RANDOM_EVENT_FLAG()` / `BOOL IS_STUNT_JUMP_IN_PROGRESS()` — Mission, random event, and stunt jump flags.
- `BOOL GET_GROUND_Z_FOR_3D_COORD(float x, y, z, float* groundZ, BOOL unk)` — Terrain/ground elevation under `(x, y, z)`.
- `void GET_MODEL_DIMENSIONS(Hash modelHash, Vector3* minimum, Vector3* maximum)` — Bounding box extents of any vehicle/ped/object model!
- `float GET_DISTANCE_BETWEEN_COORDS(float x1, y1, z1, float x2, y2, z2, BOOL useZ)` — 2D (`useZ=FALSE`) or 3D (`useZ=TRUE`) Euclidean distance.
- `float GET_HEADING_FROM_VECTOR_2D(float dx, float dy)` / `float GET_ANGLE_BETWEEN_2D_VECTORS(float x1, y1, x2, y2)` — Exact heading/angle calculations matching GTA's coordinate frame.
- `BOOL IS_AREA_OCCUPIED(...)` / `BOOL IS_POSITION_OCCUPIED(...)` / `BOOL FIND_SPAWN_POINT_IN_DIRECTION(...)` — Space/obstacle occupancy tests.
- `BOOL IS_BULLET_IN_AREA` / `IS_BULLET_IN_BOX` / `IS_BULLET_IN_ANGLED_AREA` / `HAS_BULLET_IMPACTED_IN_AREA` / `IS_PROJECTILE_IN_AREA` / `IS_SNIPER_BULLET_IN_AREA` — Incoming/outgoing bullet and projectile checks around an entity.
- `Any GET_GAME_TIMER()` / `float GET_FRAME_TIME()` / `int GET_FRAME_COUNT()` — Game milliseconds uptime, frame delta seconds (`dt`), and frame counter.
- `Hash GET_HASH_KEY(char* value)` — Jenkins one-at-a-time hash for model/weapon/weather strings.

#### `OBJECT`, `STATS`, `UI`, `AUDIO`, `GRAPHICS`, `SYSTEM`
- **OBJECT:** `Object GET_CLOSEST_OBJECT_OF_TYPE(float x, y, z, float radius, Hash modelHash, BOOL isMission, BOOL p6, BOOL p7)`, `BOOL HAS_OBJECT_BEEN_BROKEN(Object)`, `void GET_STATE_OF_CLOSEST_DOOR_OF_TYPE(Hash type, float x, y, z, BOOL* locked, float* heading)`, `BOOL IS_DOOR_CLOSED(Hash door)`, `BOOL IS_ANY_OBJECT_NEAR_POINT(...)`.
- **STATS:** `BOOL STAT_GET_INT(Hash statHash, int* outValue, int p2)`, `STAT_GET_FLOAT`, `STAT_GET_BOOL`, `STAT_GET_POS`, `STAT_GET_STRING` — Read built-in GTA V career/session stats (e.g. `GET_HASH_KEY("SP0_KILLS")`, driving distance, money, etc.).
- **UI & Radar/Blips:** `BOOL IS_PAUSE_MENU_ACTIVE()`, `BOOL IS_HUD_HIDDEN()`, `BOOL IS_RADAR_HIDDEN()`, `BOOL IS_HUD_COMPONENT_ACTIVE(int id)` (`eHudComponent`), `BOOL IS_WAYPOINT_ACTIVE()`, `char* GET_STREET_NAME_FROM_HASH_KEY(Hash hash)`, `char* _GET_LABEL_TEXT(char* labelName)`, `Any GET_NUMBER_OF_ACTIVE_BLIPS()`, `Blip GET_FIRST_BLIP_INFO_ID(Blip blip)` / `Blip GET_NEXT_BLIP_INFO_ID(Blip blip)` / `Vector3 GET_BLIP_COORDS(Any p0)` / `int GET_BLIP_SPRITE(Blip blip)` / `int GET_BLIP_COLOUR(Blip blip)` / `Any GET_BLIP_INFO_ID_ENTITY_INDEX(Any p0)` (pass a `eBlipSprite` ID such as waypoint `8`, mission, or enemy blips).
- **AUDIO:** `BOOL IS_HORN_ACTIVE(Vehicle)`, `BOOL _IS_VEHICLE_RADIO_LOUD(Vehicle)`, `int GET_PLAYER_RADIO_STATION_INDEX()`, `char* GET_PLAYER_RADIO_STATION_NAME()`, `BOOL IS_ANY_SPEECH_PLAYING(Ped)`, `BOOL IS_MOBILE_PHONE_CALL_ONGOING()`, `BOOL IS_ALARM_PLAYING(char*)`.
- **GRAPHICS:** `void GET_SCREEN_RESOLUTION(int* x, int* y)` / `_GET_SCREEN_ACTIVE_RESOLUTION(int* x, int* y)` / `float _GET_SCREEN_ASPECT_RATIO(BOOL b)` / `BOOL _WORLD3D_TO_SCREEN2D(float x3d, float y3d, float z3d, float* x2d, float* y2d)` (project any 3D world ped/car/waypoint onto normalized `0.0–1.0` screen pixel coordinates for vision/CNN verification!).
- **SYSTEM:** `float VDIST(float x1, y1, z1, float x2, y2, z2)`, `float VDIST2(...)`, `float VMAG(float x, y, z)`, `float SIN(float)`, `float COS(float)`, `int FLOOR/CEIL/ROUND(float)`.

---

## 5. Key Constants Reference (`inc/enums.h`)

- **`eVehicleSeat`**: `VehicleSeatNone = -3`, `VehicleSeatAny = -2`, `VehicleSeatDriver = -1`, `VehicleSeatPassenger = 0`, `VehicleSeatLeftFront = -1`, `VehicleSeatRightFront = 0`, `VehicleSeatLeftRear = 1`, `VehicleSeatRightRear = 2`.
- **`eVehicleDoor`**: `0 = FrontLeft`, `1 = FrontRight`, `2 = BackLeft`, `3 = BackRight`, `4 = Hood`, `5 = Trunk`, `6 = Trunk2`.
- **`eVehicleWindow`**: `0 = FrontLeft`, `1 = FrontRight`, `2 = BackLeft`, `3 = BackRight`.
- **`eVehicleLockStatus`**: `0 = None`, `1 = Unlocked`, `2 = Locked`, `3 = LockedForPlayer`, `4 = StickPlayerInside`, `7 = CanBeBrokenInto`, `8 = CanBeBrokenIntoPersist`, `10 = CannotBeTriedToEnter`.
- **`eVehicleClass`**: `0 = Compacts`, `1 = Sedans`, `2 = SUVs`, `3 = Coupes`, `4 = Muscle`, `5 = SportsClassics`, `6 = Sports`, `7 = Super`, `8 = Motorcycles`, `9 = OffRoad`, `10 = Industrial`, `11 = Utility`, `12 = Vans`, `13 = Cycles`, `14 = Boats`, `15 = Helicopters`, `16 = Planes`, `17 = Service`, `18 = Emergency`, `19 = Military`, `20 = Commercial`, `21 = Trains`.
- **`eIntersectFlags`** (for `WORLDPROBE`): `-1 = Everything`, `1 = Map`, `2 = MissionEntities`, `12 = Peds1 (4|8)`, `16 = Objects`, `256 = Vegetation`.
- **`eRelationship`**: `0 = Companion`, `1 = Respect`, `2 = Like`, `3 = Neutral`, `4 = Dislike`, `5 = Hate`, `255 = Pedestrians`.
- **Full Enum Lists in [inc/enums.h](file:///D:/Projects/Gameplayer/scripthook/inc/enums.h)**: `eControl` (lines 289–629), `eBone` (lines 696–796), `eWeapon` (lines 1259–1315), `eWeaponGroup` (lines 1317–1330), `eExplosionType` (lines 1153–1194), `eBlipSprite` (lines 59–272), `eHudComponent` (lines 1424–1478).
