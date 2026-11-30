# GTA V "plays like a human" - final build: run book

Two PCs. **Game PC** = GTA V + the in-game script + `rl_server.py`. **Trainer PC** = `train_rl.py` (GPU).
Design background and every decision: `BRAINSTORM.md`. Per-version change notes: `this_computer/README.md`.

---

## 1. What v1 contains

| area | what it does |
|---|---|
| **Long, smooth actions** | The agent's 6th output is a **hold time** (0.1 - 4 s, log scale). The Game PC keeps the keys down for that long with no gap and **stops early** on an interrupt: obstacle/blocked, damage, a person / vehicle / cop appearing, wanted-level change, water, death, vehicle change, human takeover. Per-activity cap, and never more than 2 s inside a car. |
| **Activities** | `activities.json` (master on the Game PC, synced to the trainer on connect): 9 built in (mix, drive calm, drive rogue, run and explore, shoot practice, fight bare hands, jump and survive, evade police, find a vehicle) + any you add. 32 observation slots are reserved, so adding one never changes the model size. |
| **Teach by playing** | Press **F11** in the game (no GTA binding uses it). The on-screen overlay and the console list the activities: pick with the **numpad** (Num1..9, Num+/- = page, **Num0 = new activity**). You play; every decision (until you change what you are doing, up to 4 s) is recorded as the agent's own action. Press F11 again to hand back: the agent now keeps doing the chosen activity. |
| **Noise filter** | Death, arrest, cut-scenes, screen fades, the 3 s after a respawn/teleport, steps that do not fit the activity (e.g. on foot during "drive calm") and shots at protected targets are **not** recorded. The reason is printed once (`[DEMO] not recorded: ...`). |
| **Constraints** (`constraints.json`) | Not activities - rules for all of them. Default: **never shoot police** (shield: the shot is dropped within 40 m of an officer), **water: -1 when a vehicle enters, +1 when it gets out** (no penalty while in it), demo filters (dead / arrested / cut-scene / fade). Edit the file; it is re-read live and synced. |
| **Unit rewards** (spec mode only) | Every scoring component is **+1 or -1** (events once, rates per second), so a kill, a hit and a second of running are worth the same and nothing can dominate. `--reward-mode points` brings back the old point sizes (the scoreboard of the spec). |
| **Privileged critic** | The critic also sees the full ordered telemetry array (`shared/telemetry_schema.py`, append-only, 104 fields, 160 slots). The **actor never does**, and it is trained with random hiding of the game-derived inputs, so the playing model works without game data. |
| **Memory** | The observation holds the previous action (6 numbers) next to the 4-frame stack. |
| **Pretrained weights** | An older checkpoint (other observation / action size) is **kept as a backup and converted automatically**: the vision layers are carried over. Old demonstrations are padded to the new layout. |
| **Compute** | Replay buffers and demonstrations live on disk (memory-mapped), automatic clean-up keeps the newest 3 checkpoints. |

## 2. Files to copy to the Game PC (replace the old ones)

```
game_computer\RLTelemetry.cs            -> <GTA V>\scripts\RLTelemetry.cs       (run_rl_server.bat does it)
game_computer\telemetry_extra.txt       -> <GTA V>\scripts\telemetry_extra.txt  (adds cut-scene / fade fields; copy it by hand
                                           if you already have one there)
game_computer\keybindings.json
game_computer\run_rl_server.bat
game_computer\game_connector\  (rl_server.py, human_input.py, activity_menu.py, ...)
game_computer\shared\          (rl_protocol.py, activities.py, constraints.py, telemetry_schema.py)
```
Python on the Game PC needs nothing new (the overlay uses tkinter, which ships with Python; `--no-overlay` turns it off).
GTA V must run **borderless/windowed** for the overlay to show on top of it.

## 3. Start

1. **Game PC:** start GTA V (story mode), press Insert once if scripts were just copied, then `run_rl_server.bat`.
   It prints `server v4...`, and `press F11 in the game to take over and teach the agent`.
2. **Trainer PC:** `run_rl_train.bat --host auto` (add `--fresh --transfer-from models\rl_checkpoints\gtav_sac_driving_latest.zip` to start new
   agents with the old vision weights; without `--fresh` an old checkpoint is converted automatically).

## 4. Teaching one activity

1. Press **F11** -> pick the activity with the numpad (or **Num0** to add a new one: type its name in the Game PC console).
2. Play it for a few minutes (long clean runs / drives, as a person would).
3. Press **F11** -> the agent takes over and keeps practising **that** activity; the log shows `[ACTIVITY] -> <name>`.
4. Press F11 again any time to teach another one. Choose `mix` to return to the normal random task rotation.

Good habits: sprint in long stretches (Shift+W, mouse looks around), release W to stop, Space to jump, aim with the right mouse and click to shoot.
The game-side server logs why steps were skipped, so a clean session is easy to check.

## 4b. The F11 modes (everything the F11 key does)

**F11 is one key with two jobs.** It hands the keyboard and mouse between you and the agent, and every time you take over it opens the **activity menu**.

### The two states

| state | what happens | on-screen box (top left) | what the agent / trainer does |
|---|---|---|---|
| **AGENT** (default) | the agent plays, you do not touch anything | `[AGENT]  activity: <name>` | learns by itself, with the reward column of that activity |
| **HUMAN** (after F11) | you play; the Game PC sends NO agent keys | `[HUMAN]  activity: <name>` + the menu for 7 s | records every decision of yours (until you change what you are doing, up to the activity's maximum hold) as demonstrations; imitates them |

Press **F11 again** to give control back. The chosen activity **stays** until you pick another one: the agent keeps practising exactly that.

### The menu (opens right after F11, stays open 7 seconds, nothing pressed = the previous activity stays)

| numpad key | does |
|---|---|
| **Num1 .. Num9** | pick the activity with that number on the current page |
| **Num+ / Num-** | next / previous page (when you have more than 9 activities) |
| **Num0 = OTHER** | create a NEW activity: type its name in the Game PC console (see "creating a new activity" below) |

The numpad is used because the number row changes weapons in GTA V. (Aircraft and submarine controls use Num4/5/6/8; the menu only reacts during its 7 seconds.)

### The built-in activities (the "F11 modes")

| key | activity | what you do while teaching | task / playstyle | counts only | longest hold | own agent | reward column (see 5f) |
|---|---|---|---|---|---|---|---|
| 1 | **mix (agent decides)** | nothing special: the agent is back to the normal random task rotation | free / balanced | anywhere | 4 s | driving / on-foot | `mix` |
| 2 | **drive calm** | drive properly: on the road, centred, along the lane, good speed, no crashes, hit nobody | drive / calm | in a vehicle | 1.5 s | driving | `drive_calm` |
| 3 | **drive rogue** | drive fast, off-road is fine, run people over | free / rogue | in a vehicle | 1.5 s | driving | `drive_rogue` |
| 4 | **run and explore** | sprint in long stretches, look around, go to new districts, find vehicles and people | free / balanced | on foot | 4 s | on-foot | `run_explore` |
| 5 | **shoot practice** | aim with the right mouse + crosshair, click to shoot; head > neck > torso > arms / legs | free / rogue | on foot | 1.5 s | **`shoot`** (separate agent) | `shoot_practice` |
| 6 | **fight bare hands** | close in and punch; no weapon | free / rogue | on foot | 1.5 s | **`fight`** (separate agent) | `fight_bare_hands` |
| 7 | **jump and survive** | vault obstacles, do not get hurt, keep moving | free / calm | on foot | 3 s | on-foot | `jump_survive` |
| 8 | **evade police** | police stars on: get away, hide, change car (stars are added by the trainer) | evade / balanced | anywhere | 2 s | driving / on-foot | `evade_police` |
| 9 | **find a vehicle** | after a wreck / respawn: walk to a car and get in | free / calm | on foot | 4 s | on-foot | `find_a_vehicle` |
| 0 | **OTHER** | a new activity of your own | you choose | you choose | 4 s | you choose | a copy of the profile you choose |

* **counts only** = a recorded step that does not fit the chosen activity (you are on foot while teaching *drive calm*) is **not** recorded; the reason is printed (`[DEMO] not recorded: ...`).
  Also skipped automatically: death, arrest, cut-scenes, screen fades, the 3 seconds after a respawn / teleport, and shots at protected targets (police).
* **longest hold** = the longest the agent may keep one action pressed in that activity; in a vehicle never more than 2 s. Long holds are how "run until something shows up" works; events cut a hold short.
* **own agent**: *shoot practice* and *fight bare hands* train separate small agents with their own replay and demonstrations; the others share the driving / on-foot agents.
* **Automatic switches while the agent plays**: a driving activity that loses its vehicle (wrecked, died, respawned) switches to *find a vehicle* by itself and returns to the chosen activity when a car is entered again.
  With `--auto-activity` and a trained selector (`run_rl_selector.bat`) the agent also picks the activity itself while the activity is *mix*; a choice you made with F11 always wins.

### Creating a new activity (F11 -> Num0)

The Game PC console asks, one line each (Enter on the last ones = defaults):

1. **name** of the activity (empty = cancel)
2. **driving or foot** (`d` / `f`): decides which steps count
3. **playstyle**: `c`alm / `b`alanced / `r`ogue
4. **what to reward** (pick from a numbered list, comma separated, `0` = nothing special, the agent just copies you): hit people, kill people, head shots, keep moving, do not get hurt, jump, fire the weapon, stay airborne, spare police, get out of water
5. **start the reward table from profile** (Enter = `mix`): the trainer creates a column for it in `reward_matrix.csv` as a copy of that profile; edit the column afterwards
6. **own agent?** (`y` / `N`): a separate small agent with its own replay and demonstrations (recommended for very different skills)

The new activity is saved in `activities.json` on the Game PC, synced to the trainer at once, takes the next free slot (32 in total) and is selected immediately.
Without chosen rewards it is **imitation-only**: no extra rules, the agent only copies you (the normal rewards of its profile still apply). Add rules any time by editing `activities.json` / the CSV.

### A typical session

1. `F11` -> `Num2` (drive calm) -> drive properly for a few minutes.
2. `F11` -> the agent drives calm by itself; watch the log: `[ACTIVITY] -> drive calm`.
3. `F11` -> `Num3` (drive rogue) -> drive fast and hit things for a few minutes -> `F11`.
4. `F11` -> `Num0` -> name `parkour`, `f`, `c`, rewards `6`, start from `jump_survive`, own agent `y` -> play it -> `F11`.
5. Later: `run_rl_selector.bat` (it needs at least two activities recorded), then `run_rl_play.bat --auto-activity`.

## 5. Useful flags

| flag | meaning |
|---|---|
| `--reward-mode unit` / `points` | +-1 rewards (default) / the original points |
| `--bc-weight N` | strength of imitation of your demonstrations (default 1.0, 0 = off) |
| `--no-hold` | single-tick decisions (the old behaviour) |
| `--task file` + `task.json` | pin a task by hand (activities override it while one is chosen) |
| `--no-cleanup`, `--keep-checkpoints N` | stale-model clean-up |
| server: `--demo-key f12`, `--no-demo`, `--no-overlay`, `--auto-aim`, `--demo-max-hold 4` | Game PC options |

## 5b. The complete feature set (all of it is in this build)

| feature | how to use it |
|---|---|
| **Skill agents** (one agent per activity) | `activities.json` field `"agent"`: `"auto"` = the driving / on-foot agent by situation; a name = that activity gets its OWN agent, replay buffer and demonstrations (built in: *shoot practice* -> `shoot`, *fight bare hands* -> `fight`). Creating an activity with Num0 asks whether it should be its own agent. A skill agent is created the first time it is needed, starting from the vision weights of the best agent; `--skill-buffer-size` (8000) sets its replay size. |
| **Memory** (long-range) | Always on. The observation holds the last 8 decisions (action, speed, hold, why it ended, reward, health ...) and a GRU reads them in both actor and critic: "I am running to that car" survives for tens of seconds. |
| **Pretrained vision** | `--vision resnet18` adds a frozen ImageNet ResNet-18 (first 3 stages, on the newest frame) next to the CNN. Better features from little data; updates are about 2-3x slower. Default `cnn`. Weights come from the torch cache (they are already on this PC) - if missing it says so. |
| **Auxiliary heads** | `--aux-weight 0.1` (default, 0 = off): the vision network also predicts the game's numbers from the picture. Ignored at play time. Logged as `aux_loss`. |
| **Distillation** | `run_rl_distill.bat` (no game needed): labels every situation in the agents' replay buffers with the matching agent's action and trains ONE unified model -> `gtav_sac_unified_latest.zip`. Play it with `run_rl_play.bat --unified`. |
| **Learned selector** | `run_rl_selector.bat` trains a classifier on everything recorded with an activity chosen (needs >= 2 activities). `run_rl_play.bat --auto-activity` then picks the activity itself while the Game PC says `mix` (a human choice always wins; 70 % confidence for 3 decisions in a row). |
| **Doctor** | `run_rl_doctor.bat`: GPU, RAM, disk, saved models, Game PC reachable / server version / telemetry fields / activity sync. Run it before every long training. |

Recommended order for the final training: `run_rl_doctor.bat` -> `run_rl_train.bat --host auto` (add `--vision resnet18` if you want to try it) -> teach
activities with F11 as you go -> `run_rl_selector.bat` and `run_rl_distill.bat` whenever you want the combined versions -> `run_rl_play.bat [--unified] [--auto-activity]`.

Any older checkpoint (other observation / action / network layout) is backed up and converted at the next start (vision weights are carried over), so nothing
you trained so far is lost when you change `--vision` or when the layout grows.

## 5c. Two picture modes: grey (default) and colour

Edit ONE place, the trainer's `.env` file (`this_computer\.env`):

```
FRAME_COLOR=0      # grey 84x160, 4 frames: fast, small, works with every older checkpoint (DEFAULT)
FRAME_COLOR=1      # COLOUR 128x224, 3 frames: small targets, police lights, the crosshair and the pretrained branch see real colour
FRAME_SIZE=        # optional HEIGHTxWIDTH for the chosen mode, e.g. 180x320 or 320x320 (empty = the mode's default)
```
The trainer tells the Game PC which picture it wants with every request, so the Game PC switches by itself - no second file to edit, no flag to keep in sync.
Colour costs about 5x memory and compute: the replay buffer size is reduced automatically (128x224 -> 8000 steps, 180x320 -> 6000, ~4 GB per agent on disk).
Changing the mode changes the network input, so the older checkpoints are backed up and converted at the next start (vision weights are carried over);
demonstrations recorded in grey keep their actions but their pictures no longer fit a colour model - record new ones after switching.
`--frame-profile fast|quality|hd|HxW[xC]` on the command line overrides the `.env` for one run. `run_rl_doctor.bat` prints the active picture mode.

## 5d. Driving rules, losing the car, and your own activities with their own rewards

* **Driving always moves forward.** The S key / negative throttle is ignored (coast) unless the car is **stuck or blocked** (nearly stopped for 1 s); then it may reverse
  for up to 3 s. `--allow-reverse` on the server brings back free reversing. Your own S presses while driving are recorded the same way (as what actually happened).
* **Losing the car.** If a driving activity (*drive calm*, *drive rogue*) has no vehicle any more (wrecked, died and respawned on foot, thrown out) for 1.5 s, the agent switches to the
  *find a vehicle* activity by itself (rewards for boarding, the on-foot agent acts) and returns to the chosen activity as soon as it sits in a car again. The log shows both switches.
* **F11 -> Num0 = OTHER (new activity).** It is listed on the menu. It asks: name, driving or foot, playstyle (calm / balanced / rogue), **what to reward** (pick from the list, e.g. `3, 7`
  = head shots + firing; `0` = nothing special: the agent only copies you) and whether it should be its own agent. Rewards you pick become the activity's **rules**
  (`"rewards"` in `activities.json`, see `game_computer\shared
eward_templates.py` for the format: any telemetry field, mode delta / neg_delta / level / flag, weight).
  The normal rewards (alive, moving, damage ...) always apply too; your rules are added on top (+1 / -1 per event or per second in the default reward mode).
  Edit `activities.json` any time (the server re-reads it, the trainer is synced): a rule can use ANY field, including values you add with `telemetry_extra.txt`.

## 5f. THE REWARD MATRIX (the reward system, default)

Every ScriptHookV value (all 104 values of the telemetry array) and every derived quantity (how long it has been swimming, how long the police have been
after you, how long it stood still, a new district, boarding a vehicle ...) is a **row**. Every activity is a **column**. A cell is a signed weight:
`+` rewards, `-` punishes, `0` / blank = off. The reward of one decision is

    sum over rows of  weight[row, column of the active activity]  x  value of the row  (x seconds for rates)

* **Open it:** `models\rl_checkpoints\reward_matrix.csv` (created at the first start) in Excel or any editor; save, and training picks it up live.
  `REWARD_MATRIX.md` in the project root is the same table in readable form (regenerate it with `python -m compute_brain.reward_matrix --export-md ..\REWARD_MATRIX.md`).
* **Columns = activity profiles:** `drive_calm` (only driving matters), `drive_rogue` (speed + hurting people), `run_explore`, `shoot_practice` (body parts: head 1.0, neck 0.7,
  torso 0.3 ...), `fight_bare_hands`, `jump_survive`, `evade_police`, `find_a_vehicle`, `mix`, and **`ALL`**, which applies to every activity (death, fire, losing health, police stars,
  water, never hurting police). An activity cell that is filled in (even `0`) overrides `ALL` for that activity; blank inherits it.
* **How a value becomes a reward** (columns `kind`, `transform`, `norm`, `cap` of each row - also editable): `level` = weight x f(value) x seconds, e.g. `speed_kmh` with norm 100:
  35 km/h = 0.35, so weight +0.5 gives **+0.175 per second**, 70 km/h gives +0.35 (faster = more, slower = less). `flag` per second while true. `up` / `down` per increase / decrease
  (hits, kills, health lost, crash damage). `edge_up` once when something starts (crash -0.5, jump, death). `duration` **grows the longer it lasts** (swimming, police stars, standing still,
  stuck, off the road, a long run). `inv` = closer is more (road distance, nearest cop). `info` rows (coordinates, ids ...) are listed but can never be rewarded.
* **Context:** `veh` rows count only in a vehicle, `foot` rows only on foot, so road distance never pays while walking.
* **Signs chosen by judgement:** positive = speed, staying centred on the road along the lane, new districts, long runs, hits / kills / head shots in the combat activities, boarding a car in
  *find a vehicle*, escaping the police. Negative = crash / vehicle damage / stuck / off-road (calm), health lost, fire, being upside down, **swimming (grows with time)**, **police stars
  (more stars worse, a longer chase worse)**, hurting or killing police (always), idle time, death, arrest, leaving a car right after boarding it.
* **A new activity** (F11 -> Num0) gets its own column, created on first use as a copy of the profile you chose ("start from profile"); edit that column in the CSV.
  You can also add ROWS: any value from `telemetry_extra.txt` (`x_...`) becomes a reward by adding a row with its field name.
* **Scale:** the matrix values are already about +-1 per second, so the learner's reward scale defaults to 1.0 (0.1 for the old point rules). One decision is clipped to +-5.
* **Shooting accuracy (shots must land):** every shot that damaged a person or a VEHICLE is on target, every other shot (a wall, the sky) is a **miss**. In *shoot practice* a miss costs -0.15 and a
  hit pays (person +0.5 plus body-part bonus, vehicle +0.3 plus damage), in *fight bare hands* any shot is -0.3, in *drive calm* shooting is -0.1 and damaging a vehicle is negative, in *mix* a miss is -0.05.
  A hit that is reported one decision after its shot is not charged as a miss. This needs the NEW `RLTelemetry.cs` on the Game PC (it adds `veh_hit_events` and `veh_damage_dealt`: vehicles damaged by
  your shots or punches); the rows `shots_missed`, `shots_on_target`, `veh_hit_events`, `veh_damage_dealt` are in the matrix.
* **Swinging counts the same way.** Every press of the attack button with bare hands or a melee weapon (knife, bat, crowbar, hammer, golf club, nightstick, machete, hatchet, knuckles, flashlight,
  dagger, bottle, switchblade, pool cue, wrench, battle axe) is a **swing** (the Game PC server counts it, for the agent and for you, at most one per 0.45 s so rapid clicking is not spam; it is sent as
  `swings` in the telemetry). A swing that damages a person or a vehicle is on target, a swing into the air is a miss: in *fight bare hands* a miss costs -0.25 (and more with every miss in a row) and a landed swing pays +0.2 on top of the hit
  rewards, in *shoot practice* a miss is -0.25, in *drive calm* -0.1, in *mix* / *evade police* -0.05. Hits are given to the shots first and the rest to the swings, so a decision that contains both
  is judged fairly. Rows: `swings`, `swings_missed`, `swings_on_target`.
* **Flailing gets worse the longer it goes on:** every miss in a row (shot or swing, with nothing landing in between) costs more than the one before: 1x, 1.25x, 1.5x ... up to **4x** the base
  (base -0.25 in *fight bare hands* and *shoot practice*, so the 14th miss in a row costs -1.0); the first hit that lands resets it. Standing next to a person pays only +0.05 now, so it cannot offset the penalty.
* **Reversing, repeated damage, circling and idle time (reward rows):**
  * **Forward only:** `speed_kmh` now pays the FORWARD speed, so reversing is not rewarded (backwards speed is negative). The server only lets the car reverse when it is stuck (section 5d); the row `reverse_free`
    additionally charges reversing that happens more than 4 s after the last stuck moment (calm -0.4/s, mix and rogue -0.2/s).
  * **Every hit on the vehicle costs** (`crash` -0.5 and `vehicle_damage` in calm driving) **and repeated damage costs more:** `crash_chain` adds -0.2 (calm) for every impact in the last 30 s
    (an impact = the crash flag, or the body losing 15+ health), up to 6, so the 4th crash in half a minute costs about -1.1.
  * **Circling is punished (`camp_time`, in the `ALL` column, -0.1):** the player's coordinates are the centre of a 160 x 160 m square (`RewardMatrix.CAMP_HALF_SIDE_M`); every second spent inside it
    WITHOUT police stars adds to a clock, and the penalty per second grows with the clock (1 min = x1, 4 min = x4, so up to -0.4 per second). Leaving the square moves the centre and restarts the clock.
    Police stars switch it off (fleeing / hiding is allowed). *Shoot practice*, *fight bare hands* and *jump and survive* override it to 0 because staying in one place IS the activity.
  * **No success for a long time (`dry_time`):** seconds since the last real success of the activity (a hit, kill, new district, boarding a car, escaping the police ... anything the activity pays as an event);
    the penalty grows with it (30 s = x1, 2 min = x4). On in *run and explore* (-0.1), *mix* (-0.05) and *drive rogue* (-0.05); the fighting / shooting activities have their own `no_hit_time`.
* **Driving: crash gaps, a crash-free reward, slow vs fast (calm / rogue / mix):**
  * **Time between two crashes** (`crash_chain`): the shorter the gap since the previous impact, the bigger the extra penalty: (1 - minutes since the previous impact) x the number of impacts in the last minute
    (calm weight -0.2). A gap of **one minute or more costs nothing extra**.
  * **Driving a long time without a crash is rewarded** (`clean_drive`): nothing for the first minute, then the reward per second **grows linearly** (2 min = 1, 4 min = 3, capped at 3; calm +0.3, rogue / mix +0.1).
    A crash resets the clock, and so does leaving the vehicle.
  * **Slow driving is penalised** (`slow_time`): moving but under **35 km/h** for more than **10 seconds**, and the penalty grows the longer it lasts (calm -0.3, rogue -0.2, mix -0.1).
    Not counted: standing still (that is `stuck_time`), queueing / being close behind traffic, hiding from police, water.
  * **Above 35 km/h the reward rises linearly with the speed** (`fast_kmh`: only the part above 35 km/h counts, 100 km/h = 1.0; calm / rogue +0.3, mix +0.15, evade +0.2), on top of the plain `speed_kmh` row.
    So driving fast without crashing pays the most.
* **Calibrate it from your own play:** training now also writes `models\rl_checkpoints\telemetry_log.csv` (every telemetry value per decision, who played, the reward and which rows paid;
  `--no-telemetry-log` turns it off). After a session run `python -m compute_brain.matrix_report` (or `--column drive_calm` to replay everything with one profile): it prints the reward per second of
  YOUR play versus the AGENT's (a good matrix pays your play more), which rows carry more than 40 % of the reward, which switched-on rows never fired, how you really played (km/h, road distance, running speed),
  and which situations are missing from the data (police, water, head shots ... cannot be judged until they happen). It changes nothing by itself: you apply the suggestions in the CSV.
* `--reward-system spec` brings back the earlier hand-written rules (points, `--reward-mode unit|points`, driving quality section 5e); the matrix is the default.
* The log (`gtav_sac_split_metrics.csv`) and the console show which rows paid in each step (`matrix_top`, e.g. `speed_kmh:+0.17 road_centre:+0.25`).

## 5g. The live statistics HUD (for your video)

While training runs, the trainer streams its numbers to the Game PC (UDP port 5559, fire-and-forget: it can never slow the training) and the overlay shows them over the game, top right:
AI TRAINING LIVE + who plays (AGENT / HUMAN), the activity and its reward profile, **SCORE**, **reward per second**, the last decision's reward with the rows that paid it (green = reward, red = penalty),
total rewards and penalties, **deaths, dead time, crashes**, kills / hits / **accuracy**, speed, police stars, zone, how long the hold lasted and why it ended, warnings when the same area or
a dry spell is making the penalty grow, and the learning numbers (steps, updates, episodes, actor / critic loss, mean episode reward, agent name, runtime).
The server console prints a `[STATS] ...` line every 10 s as well. The overlay works with GTA V in borderless / windowed mode (OBS "game capture" or "display capture" shows it).
Switches: server `--no-stats`, `--stats-port`, `--stats-print-sec N`; trainer `--no-stats-broadcast`, `--stats-port`. Copy the whole `game_computer` folder again (new file `stats_hud.py`).

## 5e. Driving quality (the older spec rules; the matrix covers the same ground): road position, lane and speed are rewarded

The ScriptHookV driving values `on_road`, `road_dist`, `heading_diff` and `speed` feed a per-second reward (about +1 at best, -1 at worst, on top of the movement streak,
crash / stuck / smoke / fire and hit rules, which all still apply). Every second of it counts +1 or -1 in the default unit-reward mode.

| playstyle | road position | speed | off the road |
|---|---|---|---|
| **calm** | 50 % of the score: +1 while centred (road_dist <= 2 m), fading to 0 at 6 m | 50 %: 0 at 3 m/s, +1 from 15 m/s (54 km/h); below 3 m/s it goes negative, down to -0.5 when standing | -1 per second |
| **balanced** | same | same | -0.5 per second |
| **rogue** | ignored (off-road is fine) | 100 %: +1 from 22 m/s (79 km/h) | 0 |

Driving along the road (either lane direction) counts fully, sideways across it half. A queue at a red light, hiding from the police, water and boats are exempt.
Tune it in `reward_engine.py` (`SPEC_Q_*` constants); `--no-driving-quality` switches it off (only the exact spec rules remain).

## 6. What is verified and what is not

* **Verified by the automated tests (170+, including skill agents, memory, pretrained branch, auxiliary head, selector, distillation, doctor):** protocol, hold loop interrupts, reward numbers (points and unit), activities / menu / constraints,
  demonstrations (store, padding, filters), privileged critic (actor has no access to the array), old-checkpoint conversion, memory-mapped buffers.
* **NOT verified in the running game** (needs one play session): the F11 takeover end to end, the on-screen overlay position and numpad picking, long holds
  with real interrupts, crosshair aiming and pitch, jump, the cut-scene / fade fields, body-part / kill telemetry, unit rewards over a long run.
* **Colour is available** (section 5c); the pretrained ResNet branch uses real RGB in colour mode and the grey frame repeated 3x in grey mode.

### 5h. Fixes after the first driving sessions
- `nearest_veh_close` now pays only for GETTING CLOSER to a car while on foot (10 m closer = 1 x weight; weights 0.02 run_explore, 0.15 find_a_vehicle). Standing next to a car pays nothing, and it is never counted in a vehicle. (`ped_speed` is your own speed on foot, also never counted in a vehicle.)
- The "no success for ..." (dry spell) timer only exists where the activity has a `dry_time` weight (mix, drive rogue, run explore), not in calm driving, and driving at 35 km/h or more counts as progress.
- Shooting a WORKING vehicle (health left before the shot) is a hit (`veh_hit_events`, +0.3 in mix / rogue / shoot practice, +0.2 bare hands), never a miss; wrecks pay nothing. Needs the new `RLTelemetry.cs` copied to `<GTA V>\scripts\` (press Insert to reload).
- Weapons: the server takes the weapon out by itself with the slot keys of `keybindings.json -> weapon_slots` (pistol = `6`, unarmed = `1`): wanting to shoot with fists/melee in hand pulls the pistol (once per 2.5 s); "fight bare hands" puts the fists back. With fists / a melee weapon the attack is the melee key (R) instead of a click.
- On-foot plan (5i): the default is "get to a vehicle, or draw the gun and shoot". The Game PC keeps the pistol in hand on foot (slot key 6, `keybindings.json`); `gun_drawn` (+0.1 run/explore & shoot practice, +0.05 mix) pays for a gun in hand on foot. FISTS + swings (R) are only for close combat: somebody within 2.5 m who is attacking, or the owner who pulled the player out of a car (left the vehicle without the agent choosing to, in the last 20 s). Swings that land pay +0.3 in mix, +0.2 fight bare hands.
- Blank swings / shots (5j): in a decision that contained a miss, the movement rewards (`ped_speed`, `is_sprinting`, `run_streak`, `speed_kmh`, `fast_kmh`, `new_zone`) are removed, so running can no longer hide a blank swing. Miss penalties are much higher on foot (swings_missed -0.5..-0.6, shots_missed -0.3..-0.4; still escalating up to 4x in a row).
- Hit back (5j): on foot, when the player was hurt in the last 4 s (or someone is flagged as attacker) and a person is within 4 m (police excluded while wanted), the Game PC server overrides the agent for that decision: stops running, turns the camera toward `nearest_ped_angle` (up to ~45 degrees per tick, so 180 degrees takes a few ticks), and attacks (fists + R in close combat). The agent still learns from the result: landed swings pay, blank ones cost.

### 5k. Is it really learning? `hourly_progress.csv`
- The trainer writes `models/rl_checkpoints/hourly_progress.csv` (+ `hourly_progress_trend.csv`) by itself every 10 minutes and at the end; `python -m compute_brain.progress_report` prints it any time. One row per clock hour and activity: AGENT decisions / minutes, reward per second, positives, negatives, deaths, kills, hits, shots, shot accuracy. Your own (takeover) play is counted in separate columns and never mixed into the agent's numbers.
- The trend file compares the first third and the last third of the agent's hours per activity and says LEARNING / FLAT / GETTING WORSE, using the hour-to-hour noise as the yardstick. It only uses full hours AFTER the last change of `reward_matrix.csv` (weights changed = numbers not comparable) and needs 3 such hours with 60+ agent decisions each, otherwise it says NOT ENOUGH DATA instead of guessing.
- Learning = reward per second rising hour after hour in the SAME activity, fewer deaths, more hits per hour. Random = wandering around one number.
- Handbrake (5k): space is only pressed in a TIGHT TURN AT SPEED: 40 km/h or more and |steering| >= 0.6 (`HANDBRAKE_MIN_KMH`, `HANDBRAKE_MIN_STEER` at the top of `rl_server.py`). Anywhere else the press is dropped, so the car keeps its speed.
- Off-road fix (5l): "off road" now follows the game's own `on_road` flag only. Before, a car on a WIDE road more than 5 m from the lane centre counted as off-road even though `on_road` was true, so it got `off_road` (-0.4..-0.6) and `on_road` (+) at the same time and driving on a real road could net negative. The distance is only a fallback when the game sends no flag.
- Stuck / off-road (5m): after 2 s stuck (nearly stopped, not queueing, not hiding from police) the Game PC server reverses by itself for ~2.5 s even if the agent only presses the gas (`AUTO_UNSTICK_SEC`); reverse is also allowed while off the road and slow. In the rewards, reversing while stuck (last 6 s) or off the road costs nothing (`reversing`, `reverse_free` and a negative `speed_kmh` are off then); reversing on a good road without being stuck is still penalised. `ped_ahead` in calm driving is -0.05 (was -0.3).
- Stunts (5n): `stunt_air` pays per second while ALL wheels are off the ground, the car is more than 0.8 m above it and still has 25 km/h or more; it grows with the length of the jump (2 s = 1x, up to 3x). `stunt_landed` pays once for a clean landing (upright, no crash) after a jump of 0.8 s or more, scaled by the air time (up to 4x). Weights: drive rogue 0.5 / 1.0, mix 0.3 / 0.5, evade police 0.2 / 0.3. Calm driving has stunts off (and still penalises being airborne). No new telemetry needed (`veh_in_air`, `veh_height_above_ground` already exist).
