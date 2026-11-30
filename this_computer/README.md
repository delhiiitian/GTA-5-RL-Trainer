# Compute Laptop (`this_computer`)

Runs the AI perception (`SegFormer` + `YOLO11n` / `Ollama`), RL learner, Kokoro-82M voice (`am_michael`), and OBS preview window.

## Run
1. Edit `.env` and set `GAME_HOST` to your Game Laptop's Wi-Fi IPv4 address (and matching `AUTH_TOKEN`).
2. Start:
```powershell
cd D:\Projects\Gameplayer\this_computer
python -m compute_brain.main
```

## First-Time Setup (if setting up fresh)
```powershell
.\scripts\setup_compute.ps1
```

Some information about the training: 
Parsing the metric logs reveals two distinct reporting domains: policy
  optimization metrics from the training script and vehicle environment
  telemetry from the simulation server. Explaining the SAC training columns
  (`rollout/`, `time/`, `train/`) requires mapping reinforcement learning
  concepts like entropy loss and actor loss to agent performance.
  Correlating those outputs with the simulation server telemetry
  (`RoadDist`, `OnRoad`, `Health`, `Crash`) clarifies the feedback loop
  operating between the local trainer and remote environment.
  Here is what is actually happening during training, and what every
  number on your two screens means.
  ──────
  1. How the RL Training Loop Actually Works
  At first, the AI starts with random brain weights—it literally guesses
  random steering & throttle like a blindfolded beginner, crashes, gets
  penalized, resets, and slowly discovers what pixels lead to higher
  rewards:

  1. Game PC (run_rl_server.bat) captures the current 84×160 black-and-
  white GTA V frame and sends it to this laptop.
  2. This PC (run_rl_train.bat, RTX 5050 GPU) stacks the last 4 frames (4,
  84, 160) (so the network can see motion and speed visually) and feeds
  them into the CNN Actor (SAC).
      • Note: While total_timesteps < learning_starts (256), it just tries
      random exploration to fill the memory buffer. After 256 steps, the
      GPU trains after every single frame.
  3. This PC sends [steering, throttle_brake] (-1.0 to +1.0) back to the
  Game PC.
  4. The Game PC presses W/A/S/D (or Xbox sticks/triggers) for 50 ms,
  grabs the new frame + checks RLTelemetry.cs, and computes a score
  (Reward):
      • Forward along the road: +speed × cos(heading_diff) × 0.25 (plus +
      0.1 if clean on-road at > 2 m/s)
      • Going the wrong way (heading_diff > 90°): negative score
      • Off-road (OnRoad=False or RoadDist > 5.0 m): -1.5 per step (resets
      episode with extra -5.0 after 25 steps off-road)
      • Stuck against wall (Speed < 2.9 km/h): -0.5 per step (resets with
      -8.0 after 20 steps)
      • Crash / damage (Crash=True or Health drops > 1.0): -10.0 and
      triggers reset (reverse → turn → move forward)
  5. This PC stores (frames, action, reward, next_frames) into the Replay
  Buffer (gtav_sac_replay.pkl, up to 50,000 frames) and runs 8 GPU updates
  (batch_size=256) on random past memories so it learns from both good
  drives and crashes over and over.
  ──────
  2. What the Numbers on run_rl_train.bat Mean (SB3 SAC Table)
  Stable-Baselines3 prints a summary block at the end of each episode (or
  every 4 episodes):

   Section  │ Value           │ What it means       │ What you want to s…
  ──────────┼─────────────────┼─────────────────────┼─────────────────────
   rollout/ │ ep_len_mean     │ Average steps       │ Starts ~20–40;
            │                 │ survived per        │ should slowly climb
            │                 │ episode before      │ to 100+, 300+,
            │                 │ crashing/going off- │ 1000+ as it learns
            │                 │ road/getting stuck  │ not to crash.
            │                 │ (at ~10–15 FPS, 100 │
            │                 │ steps ≈ 7–10        │
            │                 │ seconds).           │
            │ ep_rew_mean     │ Average total       │ Starts negative
            │                 │ reward earned per   │ (e.g. -20 from
            │                 │ episode before      │ quick crashes);
            │                 │ resetting.          │ moving toward 0,
            │                 │                     │ then positive (+50,
            │                 │                     │ +300) means it's
            │                 │                     │ staying on the road
            │                 │                     │ and moving fast!
   time/    │ episodes        │ Total crash/off-    │ Counts up normally.
            │                 │ road/stuck episodes │
            │                 │ completed so far.   │
            │ fps             │ Actual steps        │ ~6–18 FPS depending
            │                 │ trained per second  │ on Wi-Fi/screen
            │                 │ across network +    │ capture speed.
            │                 │ GPU.                │
            │ total_timesteps │ Cumulative driving  │ Keeps growing
            │                 │ frames trained on   │ (1457, 5000,
            │                 │ (carries over       │ 25000+).
            │                 │ across restarts via │
            │                 │ gtav_sac_latest.zip │
            │                 │ ).                  │
   train/   │ n_updates       │ How many GPU        │ Grows 8× faster
            │                 │ gradient batches    │ than
            │                 │ (×256 frames) your  │ total_timesteps.
            │                 │ RTX 5050 has        │
            │                 │ trained so far (8   │
            │                 │ per step).          │
            │ actor_loss      │ Loss of the driving │ Stabilizes/trends
            │                 │ policy (chooses     │ smoothly.
            │                 │ steering/throttle). │
            │                 │ Can go negative or  │
            │                 │ oscillate—don't     │
            │                 │ worry about its     │
            │                 │ sign; watch         │
            │                 │ ep_rew_mean         │
            │                 │ instead.            │
            │ critic_loss     │ How accurately the  │ Usually spikes at
            │                 │ AI predicts future  │ big crashes, then
            │                 │ crash/speed rewards │ drifts downward
            │                 │ from pixels.        │ over thousands of
            │                 │                     │ steps.
            │ ent_coef        │ Exploration vs      │ Gradually decreases
            │                 │ control             │ so steering stops
            │                 │ ("curiosity").      │ twitching randomly.
            │                 │ Starts around 1.0   │
            │                 │ (wild/random        │
            │                 │ steering) and       │
            │                 │ automatically       │
            │                 │ shrinks toward      │
            │                 │ 0.05–0.2 as it gets │
            │                 │ confident.          │
  ──────
  3. What the Numbers on run_rl_server.bat Mean (Game PC)
  Printed every 10 steps in
  game_computer/game_connector/rl_server.py:688-699:

  • Speed: Car speed in km/h (if ~0 for 20 steps → triggers reverse/turn
  unstick).
  • RoadDist: Meters from the nearest road centerline (> 5.0 m counts as
  off-road).
  • OnRoad: True if GTA thinks the car is on paved road, False on
  sidewalk/grass/driveway.
  • Health: Vehicle body health (1000.0 at full; any sudden drop > 1.0
  marks a crash).
  • Crash: True on collision or health drop.
  • Stuck: How many consecutive stalled ticks (0..20) have occurred so far.
  • R: Reward for that step.
  ──────
  What good progress looks like over time

  • 0–2,000 steps (~2–4 mins): Mostly random swerving, frequent resets
  (ep_rew_mean negative).
  • 3,000–10,000 steps (~10–20 mins): Learns to hit gas (W), avoids
  instant wall hits, ep_len_mean grows, ent_coef drops.
  • 15,000–40,000+ steps: Starts following bends in the road visually from
  the 84×160 grayscale camera (ep_rew_mean climbs steadily positive).

---

## Ground Truth Reference: V2 Architecture, Reward Rules & Change Log

*(Everything below documents the actual current codebase so you have a single ground truth when tuning rewards, objectives, or controls later.)*

### 1. System Split & Thought Process (Why Two PCs Are Split This Way)
- **Game PC (`game_computer/`) is a thin I/O & raw telemetry runner:**
  - `RLTelemetry.cs` (runs inside GTA V via ScriptHookVDotNet at `33 ms` / ~30 Hz) reads in-game state and streams UDP JSON to `127.0.0.1:5556`.
  - `game_connector/rl_server.py` captures `84×160` grayscale frames, executes keyboard/mouse/gamepad actions (`35 ms` tick), and forwards `info["raw"]` unchanged over TCP `5555`.
  - **Why:** So you can tune all rewards, playstyles, stuck thresholds, and GPU hyperparameters on `this_computer` without touching the Game PC — you only re-copy `RLTelemetry.cs` or `rl_server.py` if an in-game sensor or physical key/mouse mapping changes.
- **Why Map Coordinates Are NOT Fed to the CNN Policy:**
  - Feeding `(pos_x, pos_y)` into `CnnPolicy` causes overfitting/memorization of specific intersections and fails to generalize elsewhere on the map.
  - Instead, `(pos_x, pos_y)` stays strictly inside `compute_brain/reward_engine.py` for progress, `10m × 10m` zone-camping checks, and stuck detection, while the CNN learns navigation from pixels (which already include GTA V's bottom-left minimap radar).
- **Why Unified Vehicle + On-Foot RL Is Default (`auto_recover_vehicle=False`, `terminate_on_foot=False`):**
  - Earlier scripted foot-recovery (`recover_into_healthy_vehicle`) caused 3 problems: (1) GPU training froze during 20–32s recovery loops (`attempt 1/8`), (2) `F` got double-tapped mid entry-animation causing immediate get-in/get-out loops, and (3) `Space + W` next to a car jumped onto the roof.
  - Now the RL agent directly plays both **in-vehicle** and **on-foot** continuously with GPU updates running throughout (`--auto-recover` or `--driving-only` remain available as opt-in flags if ever needed).

---

### 2. Action Protocol & Input Controls (`game_computer/shared/rl_protocol.py`, `game_computer/game_connector/rl_server.py`)
- **Action vector:** `[steering (-1..+1), throttle_brake (-1..+1), handbrake (-1..+1)]` + protocol flags (`FLAG_RESET=0x01`, `FLAG_RELEASE_ALL=0x02`, `FLAG_ABANDON=0x04`, `FLAG_JUMP=0x08`).
- **Centralized Keybindings (`keybindings.json`):** Loaded via `load_keybindings()` in `rl_server.py` (with `--keybindings <path>` override); stores active DirectInput shortcuts (`driving`, `on_foot`, `combat_mouse`, `weapon_slots` 1–9) plus full reference mappings (`pc_keyboard_mouse`, `pc_gamepad`, `playstation`, `xbox`).
- **In-Vehicle Driving Controls (`apply_step`):**
  - Steering `-1..+1` -> `a`/`d` (duty-cycled proportionally) or Xbox left stick.
  - Throttle `-1..+1` -> `w` (`> 0.15`), `s` (`< -0.15` above `2.5 m/s`; when stopped `<= 2.5 m/s`, weak `-0.45..0.0` jitter is deadzoned unless `--allow-reverse`, while strong `< -0.45` reverse reaches the car so it can back off walls).
  - Handbrake (`> 0.5`) activates `space` only when `speed > 4.0 m/s` (no wheelspin burnout when stopped).
- **In-Vehicle Unstick Cycling (`reset_vehicle`):**
  - Instead of abandoning early on a wall, cycles `_unstick_cycle % 4` through 4 distinct escape moves before bailout: (0) reverse left + forward right, (1) reverse right + forward left, (2) reverse straight (`1.25×`) + forward left, (3) reverse wiggle left+right + forward right.
- **On-Foot RL Controls (`apply_on_foot_step`):**
  - **Normal movement (`unstick_mode=False`):** Uses **Mouse + `W` (`+ Shift` when `throttle > 0.35`) ONLY** — **`A`/`D`/`S` are suppressed** so the character keeps facing away from the camera.
  - **Closed-loop camera alignment (`cam_player_angle`, `cam_pitch` from `RLTelemetry.cs`):**
    - If `|cam_player_angle| > 12°` (`S`/`A`/`D` rotated character sideways or toward screen), rotates mouse `dx` proportionally (`±160` px/tick) until `cam_player_angle -> 0°`.
    - If `cam_pitch < -18°` (top-down overhead view looking down at player) or `> +10°`, pulls pitch back to `-8°` eye-level (`< -22°` also guarded in vehicle mode).
  - **Jump / Fight / Board:** `Shift` sprints at `throttle > 0.35` cleanly without noisy `handbrake` (`action_btn`) triggering random jumps mid-sprint (jumps only when `jump=True` or `throttle <= 0.35` with `action_btn`, briefly releasing `Shift` inside `trigger_jump(hold=0.12)`). Taps `r` near combat peds (`<= 2.5m`), and taps `f` **at most once every `4.0s`** near a healthy vehicle (`<= 3.2m`, paused completely while `entering_vehicle=True`).
  - **Wall Unstick (`unstick_mode=True` & `reset_on_foot`):** Unlocks `A`/`D`/`S` + jump only after `>= 8` stalled ticks `< 0.15m` against a wall; on `Stuck=60` reset, `reset_on_foot()` steps back (`S`), rotates camera `~120°` away, jumps, and walks forward (`W`).

---

### 3. Complete Reward Ground Truth (`this_computer/compute_brain/reward_engine.py`)
All live rewards & episode terminations run locally in `LocalRewardEngine.evaluate` (with live hot-reload from `models/rl_checkpoints/objective.json`):

#### A. Playstyle Objectives (`balanced` | `calm` | `rogue`)
Switch via CLI `--objective calm|rogue|balanced` or live mid-training by editing `models/rl_checkpoints/objective.json` (`{"objective": "calm"}`):
- **`balanced` *(default)*:** Rewards speed/roads (`-0.25` mild off-road), boat bonus, swimming penalty, `5×` police escape, vehicle endurance/switching, plus moderate kill rewards (`+2` / `+4` hit, `+5` / `+10+` kill).
- **`calm`:** Road cruising (+`0.50` aligned on-road, `+0.20` clean traffic), strong off-road penalty (`-1.25`), heavy penalties for hitting vehicles (`-6.0`), hitting/killing pedestrians (`-15.0` hit, `-25.0` kill), minor taps (`-2.5`), and crashes (`-15.0`).
- **`rogue`:** Zero off-road penalty; escalating pedestrian hit/kill rewards (vehicle: `+5.0` hit + `+10.0 * (1 + min(3.0, kills*0.25))` per kill; on foot: `+6.0` hit + `+15.0 * kill_mult` per kill) plus `5×` police escape jackpots.

#### B. Vehicle Driving Rewards & Penalties (`LocalRewardEngine.evaluate`)
- **Base Speed & Road Alignment:** `effective_speed * cos(heading_diff) * speed_weight` (`speed_weight = 0.40` if spotted wanted, else `0.30`). `effective_speed = 0.0` if `cramped` (`net_disp < 2.5m` over 20 steps, `long_disp < 8.0m` over 80 steps, or `zone_camp >= 25`) — prevents wheelspin/circle farming.
- **Continuous Forward Driving Streak:** When `effective_speed >= 2.0 m/s` and `alignment > 0.0`: increments `continuous_drive_steps`, adds `0.20 * min(3.0, effective_speed / 10.0) * (1.0 + min(3.0, continuous_drive_steps / 100.0))` (up to `+2.40`/step); resets to `0` on stop/reverse.
- **Exploration vs. Circling (`10m × 10m` 32-cell grid):** `+1.5` on entering a new cell; `-0.25 * (1 + min(4.0, (zone_camp - 25) / 15.0))` (`-0.25` to `-1.25`) if `zone_camp >= 25` (suppressed while hiding from police).
- **Steering Jitter:** `-0.05 * abs(steering - prev_steer)` when `effective_speed > 3.0`.
- **Police Evasion & Hideout:**
  - `stars_flashing=True` (`hiding_unseen`) & `speed < 2.0`: **`+0.35`/step** and pauses stuck/off-road counters.
  - `escaped_police` (`prev_wanted > 0 -> 0`): **`5×` jackpot `+100.0 * (1 + 0.25 * (peak_stars - 1))`**.
- **Clean Undamaged Endurance Streak:** While moving `>= 1.5 m/s` with zero crash/damage: `+15.0 * tier` at every `clean_milestone_sec = 600s` (`10m -> +15`, `20m -> +30`, `30m -> +45`) + small ongoing trickle; resets to `0` on crash/damage.
- **Vehicle Switching (Frequency Decay + Damage Tiers + Unique Vehicles):**
  - Switching within `<= 10` mins (`switch_unit_sec = 60s`): `3.0 * -(11 - max(1, mins))` (`1m -> -10× (-30.0)`, `2m -> -9× (-27.0)`, ..., `10m -> -1× (-3.0)`).
  - Switching **after `10` mins**: increases linearly `+3.0 * (mins - 10.0)`.
  - Damage-used bonus (`>= 10` steps driven): `3.0 * ceil(damage_used / 200)` (`<=200 -> 1×`, `-400 -> 2×`, `-600 -> 3×`).
  - Unique new `veh_id` bonus: `+5.0` (only unlocked if `elapsed > 10m` or `damage_used >= 200` so quick swaps aren't farmed).
- **Off-Road & Crashes:** `terminate_offroad_steps = 0` by default (allows off-road shortcuts/driving without ditching healthy cars). Minor zero-damage curb taps (`speed < 5.0` & `body_drop <= 1` & `eng_drop <= 5`): `-1.0` (`-2.5` calm) **without** ending episode. Real damage crash or fast impact (`>= 5.0 m/s`) or wrecked (`!is_driveable`, `engine_health < 300`, `body_health < 300`): `-10.0` (`-15.0` calm) + terminates (`is_wrecked` sets `pending_abandon=True`).
- **Stuck & Abandon Gate:** Escalating stall penalty when stuck outside grace (`-0.3 * scale`, `0.6 * scale` if spotted wanted); terminates at `terminate_stuck_steps = 40` (`-8.0`). Sets `pending_abandon = True` only after `abandon_after_resets = 4` failed resets within `< 2.0m` of `stuck_anchor_pos` (if car budged `>= 2.0m`, keeps the car).
- **Water / Swimming vs. Boat:**
  - `in_boat=True`: skips off-road penalties and earns `+0.30 * (1 + min(3.0, boat_steps / 50.0))`.
  - Land car in water (`in_water=True, not in_boat`): `-1.0 * (1 + min(4.0, swim_steps / 10.0))`/step.
  - Swimming (`not in_vehicle, is_swimming=True`): `-0.5 * (1 + min(4.0, swim_steps / 10.0))`/step, terminating after `25` steps.

#### C. On-Foot Rewards (`LocalRewardEngine._evaluate_on_foot`, active when `terminate_on_foot=False`)
- **Time-on-foot urgency:** `-0.05`/step during `0..15s` (`on_foot_grace_sec = 15.0`), then escalating **`-0.15 * (1 + min(6.0, (on_foot_sec - 15.0) / 30.0))`** (up to `-1.05`/step) so lingering aimlessly on foot loses score.
- **Immediate healthy-car exit penalty:** `-25.0` if exiting a healthy vehicle within `< 60s` or `<= 60` steps (`-5.0` after 60s; `-35.0` if `--driving-only` terminates on foot).
- **Speedy vehicle boarding bonus:** `max(10.0, 35.0 - 0.5 * on_foot_sec)` (`+35.0` immediately, tapering down to `+10.0` if slow) + resets `on_foot_sec = 0.0`.
- **Navigation & Combat:** `+0.50` new `10m` zone, `+0.10` displacement (`>= 0.8m`), `+0.40 * delta_road` moving toward nearest road (`nearest_road_dist > 3.5m`), `+0.80 * delta_veh` closing distance to a healthy car, and NPC hits/kills per objective (`+4/+10+` balanced, `+6/+15+` rogue, `-15/-25` calm). Terminates on foot if `stuck_steps >= 60` or `is_dead` (`-15.0`).

---

### 4. GPU Optimization, Logging & How to Run (`train_rl.py`, `run_rl_train.bat`)
- **RTX 5050 GPU settings:** Enabled CUDA TF32 + `set_float32_matmul_precision("high")`, `batch_size=512`, `gradient_steps=4`, `train_freq=4` (for runs `>= 1000` steps), checkpoint weights every `500` steps, and replay buffer saves every `10,000` steps (avoiding frequent multi-GB disk stalls).
- **Full Per-Step CSV History:** [`StepCsvLoggerCallback`](file:///D:/Projects/Gameplayer/this_computer/compute_brain/train_rl.py) writes all 56 per-step telemetry, action, reward, rolling `ep_rew_mean`/`ep_len_mean`, and SB3 loss columns continuously to `models\rl_checkpoints\gtav_<algo>_metrics.csv` (`append` on resume, fresh on `--fresh`).
- **Live Console Visibility:** `log_interval=1` prints the SB3 summary box after every completed episode, and `[GAME t=...]` includes `Obj=`, `R=`, `Upd=`, `Foot=`, `Vehs=`, `Clean=`, `Kills=`, `Boat=`, `Swim=`.
- **When to use `--fresh` vs normal resume:** Use `.\run_rl_train.bat --fresh` (or `--fresh --transfer-from models\rl_checkpoints\gtav_sac_v2_latest.zip` if keeping road CNN vision only) **once** after reward/control updates or switching objectives; thereafter run `.\run_rl_train.bat` normally with no flags to resume actor, critic, and replay buffer across sessions.

---

## V2.1 Training Upgrades (read this before resuming old checkpoints)

**Old checkpoints are incompatible** (new observation space). Start with
`.
un_rl_train.bat --fresh --transfer-from models
l_checkpoints\gtav_sac_v2_latest.zip` once to keep the old CNN vision weights.
Use `--no-vector-obs` to run the legacy image-only mode.

| Change | Where | Why |
|---|---|---|
| **Simulated game clock** (`step_dt=0.08` s per step) replaces `time.monotonic()` | `reward_engine.py` | Clean-drive milestones, on-foot urgency and vehicle-switch timing no longer depend on Wi-Fi/GPU lag or checkpoint-save stalls. |
| **Switch bonus capped** (`max_switch_bonus_mult=5` -> max +15) | `reward_engine.py` | Waiting 40 min then swapping cars could no longer be farmed. |
| **Reward scale 0.1** (`--reward-scale`) | `remote_gtav_env.py` | +/-100 event rewards were 100x the per-step shaping; critic was unstable. `ep_rew_mean` in logs is now **scaled** (raw value is `info["reward_raw"]`). |
| **Telemetry vector observation** (speed, heading, road dist, on_road, in_vehicle, wanted, nearest car/road, **objective one-hot**) | `remote_gtav_env.py` `build_vec_obs` | The policy sees speed directly and knows which objective is active, so editing `objective.json` mid-run no longer makes the replay buffer contradictory. No map coordinates are fed in (still avoids memorisation). |
| **DrQ random-shift augmentation** (`--shift-pad 4`, 0 = off) | `rl_features.py` | Biggest sample-efficiency win for pixel SAC. Only active during gradient updates. |
| **Correct time-limit handling** | `train_rl.py` | With Dict obs the replay buffer treats the 1500-step timeout as truncation, not a terminal state. |
| **Replay buffer default 30,000** | `train_rl.py`, `run_rl_train.bat` | Dict obs can't use `optimize_memory_usage` (~107 KB/step in RAM). |
| **Real benchmark** `--mode eval --eval-episodes 10` | `train_rl.py` | Deterministic runs; writes `models/rl_checkpoints/eval_report.json` (return, steps, farthest distance, end reason, crash rate). Compare versions with this, not training reward. |

Corrections to the older text above: SAC now uses `batch_size=512`, `gradient_steps=4`, `train_freq=4` (not 8 updates of 256).

**Suggested training order:** `--driving-only` first until `mean_max_disp_m` is solid, then drop the flag so one policy handles on-foot too.


---

## V2.2 Split Policies: driving + on-foot specialists, ONE training session

`run_rl_train.bat` now defaults to `--policy-mode split` (`compute_brain/multi_policy.py`). You never switch modes by hand.

- Each step, live telemetry (`in_vehicle`) picks the specialist: **driving** (cars, boats) or **on_foot** (walking, swimming, fighting, boarding).
- Both are separate SAC agents (own CNN, replay buffer, entropy, losses) and **both keep learning during the same run**.
- A mode switch ends the acting agent's episode without resetting the game, so the -25 early car-exit penalty goes to the driving agent and the +35 boarding bonus to the on-foot agent. Crash / stuck / timeout still reset the game.
- Files: `gtav_sac_driving_latest.zip`, `gtav_sac_on_foot_latest.zip` (+ `_replay.pkl` each), metrics in `gtav_sac_split_metrics.csv` (has `mode`, `mode_switched`, per-agent `agent_ep_rew_mean`/losses).
- First run with an older checkpoint in the folder auto-transfers its CNN vision weights into both specialists. `--fresh` starts over.
- `--mode eval --eval-episodes 10` benchmarks the combined system (`eval_report_split.json`, includes driving-step share and mode switches).
- `--policy-mode single` keeps the old single-policy trainer.
- RAM: `--buffer-size` is **per agent** (default 20,000 each, ~2.1 GB each).

**Adding aircraft (or any mode):** add its name to `MODES` and a branch in `route_mode` (multi_policy.py), plus a reward branch in `reward_engine.py`. `RLTelemetry.cs` does not currently report an aircraft flag, so that telemetry field must be added first.

---

## Original User Ideas & Reward Suggestions (Pure Form — Design Ground Truth)

*(Your raw design ideas preserved cleanly as originally envisioned, independent of numerical scaling in code, for future reward/training tuning:)*

1. **Movement & Stopping vs. Police Hideout**
   - Longer duration stopped at the same place -> progressively higher penalty (don't reward spinning wheels or oscillating forward/backward at the same coordinates).
   - **Police exception:** When wanted and police have lost sight (radar/stars flashing), staying hidden without moving actually helps escape and should NOT be penalized as stalling.
2. **Coordinate-Based Stuck & Circling Detection**
   - Measure real `(pos_x, pos_y)` movement over time instead of trusting wheel speed (`km/h`).
   - If the player stays at the same coordinates or keeps running in circles nearby, penalize it.
   - Do NOT pass raw map coordinates as features to the CNN/policy (otherwise the model memorizes specific map locations and goes blind elsewhere — it should generalize using camera/minimap vision).
   - Off-road freedom: players and cars do not have to stay on the road all the time.
3. **Vehicle Damage, Unsticking & Abandon Rules**
   - If vehicle health drops below `300`, exit and take another vehicle (`F`).
   - Do NOT abandon a vehicle after just a few seconds against a wall: first try every escape movement (reversing, turning left/right, forward wiggle) 3–4 times; only exit/abandon if coordinates still show the vehicle will not budge at all.
   - Heavy negative penalty if the player immediately exits a vehicle right after getting into it.
4. **Telemetry & Custom Controls Architecture**
   - Send all available game variables from the Game PC telemetry script once so future RL reward tuning happens purely on this training PC without touching the Game PC.
   - Maintain a central `keybindings.json` dictionary containing all game inputs (PC keyboard/mouse, PC gamepad, PlayStation, Xbox) so custom keybindings work cleanly, and make sure on-foot jumping actually triggers.
   - Log all parameters and rewards per step to a CSV so you can graph how `ep_rew_mean` and metrics change over time (e.g., dipping to `-50` then climbing positive).
5. **Playstyle Objectives (`calm` vs. `rogue` vs. `balanced`) & Multipliers**
   - **Calm / Roam Mode:** Get into a vehicle, roam around calmly staying on the road, dodge vehicles, and enjoy driving **without hitting any vehicles or pedestrians**.
   - **Rogue / Mayhem Mode:** Go rogue and hunt/kill more people — more hits and kills give progressively more points.
   - **Police Escape Multiplier:** Dodging/escaping police when chased awards a **`5×` score burst** at once.
   - **Continuous Forward Driving Streak:** While in a vehicle driving forward, higher speed and longer continuous non-stop duration earn higher points.
   - **Undamaged Vehicle Endurance:** Keeping your vehicle undamaged earns tiered milestones over time (`10 mins -> 1×`, `20 mins -> 2×`, `30 mins -> 3×`, ...).
   - **Vehicle Variety & Usage vs. Frequent Switching:**
     - Driving more different vehicles earns more points, scaled by how hard you used the previous car before switching (switching after `< 200` damage -> `1×`, `-400` damage -> `2×`, `-600` damage -> `3×`).
     - Frequent switching loses points: changing in `1 min -> -10×`, `2 mins -> -9×`, `3 mins -> -8×`, ..., and after `10 mins` switch points start increasing **linearly**.
   - **Water / Swimming vs. Boats:** Falling into water / swimming loses progressively more points the longer the player swims; using a boat gives progressively more points the longer boat time continues.
6. **Unified On-Foot Play & Third-Person Camera Rules**
   - Avoid trapping balanced training in scripted recovery loops: let the player walk, sprint (`Shift` instead of random jumping while moving forward), fight/kill NPCs, and enter vehicles directly in RL.
   - On foot, killing NPCs gives points, quicker entry into a vehicle earns more points, and staying on foot longer reduces points (creating natural urgency to fight NPCs or find a car).
   - **Mouse + `W` Camera-Behind-Back Rule:** Move forward with `W` + steer with mouse rotation (reserving `A`/`D`/`S` for wall unsticking), and rotate the camera behind the character's back (`180°` on `S`, `±90°` on `A`/`D`, leveling downward top-down pitch) so you always see the player's back and everything ahead for the CNN — never staring at the player's face or top-down head.


### V2.3 On-foot budget (10 minutes of game time)
`--on-foot-limit-min 10` (default). Inside the budget on-foot time costs only -0.01/step, the pull toward cars is gentle (0.20x) and boarding pays +15. After 10 min the penalty escalates (-0.30 -> about -1.05/step over ~3 min), the pull toward cars returns to full strength and boarding grows to +35 (+0.2 per overdue second). The agent still enters cars through the server's `F` tap near a healthy car; it learns *when to head for one* from these rewards. This replaces the old 15-second grace period.


---

## V3 Task commands, shooting and police dilemma (needs Game PC update)

**Before running: copy these from `game_computer\` to the Game PC and restart `run_rl_server.bat`, then press `Insert` in GTA V to reload scripts:**
`RLTelemetry.cs`, `game_connector\rl_server.py`, `shared\rl_protocol.py` (the trainer's `shared\rl_protocol.py` is the same file).
Old checkpoints are incompatible again (action space 3 -> 4, observation vector 12 -> 24): run once with
`.\run_rl_train.bat --fresh --transfer-from models\rl_checkpoints\gtav_sac_driving_latest.zip` (keeps the vision CNN).

### What the agent can now do
- **Shoot.** 4th action output `fire` (>0.5). The in-game script gives the player a pistol + SMG with infinite clips and fires an auto-aimed shot at the best target (nearest NPC in front of the camera with a clear line of sight within 45 m, **police first while wanted**). The policy decides *when* to shoot; targeting is assisted. On-foot only (no drive-by).
- **Police dilemma.** Wanted stars come up (e.g. after killing NPCs). The agent can shoot cops (points, but they shoot back: `-0.03` per health point lost, plus a per-star "wanted tax"), run, hide until the stars go off (hiding earns `+0.35`/step, not penalised as stalling), or take a car and drive away. Fleeing (increasing distance to the nearest cop) is rewarded. Killing cops never lowers the stars; it only scores.
- **New telemetry** (RLTelemetry.cs): `cops_nearby`, `nearest_cop_dist/angle`, `cops_hit`, `cops_killed`, `has_gun`, `is_shooting`, `fire_target_dist`, and `stars_flashing` now also on foot.
- **Command channel** Python server -> in-game script on UDP `5557` (`fire=1;wanted=3`), used for firing and for the training "wanted level injector".

### Task commands (goal-conditioned control)
| `--task` | What the agent does | Reward / game changes |
|---|---|---|
| `free` | Play like a human: drive, roam, fight, shoot police or flee. Style from `--objective`. | Old rewards + police dilemma |
| `drive` | Take a car, drive on the road, hit no vehicle / pedestrian / cop | calm rewards, on foot = `-0.3`/step immediately |
| `foot` | Stay on foot: explore, fight / shoot NPCs and police | rogue rewards, no on-foot time penalty, car = `-0.5`/step, auto-boarding disabled, game asked to exit the car |
| `evade` | Stars on: ditch the police (flee, hide, steal a car) | no points for fighting, `-3` per cop hit, bigger wanted tax; the trainer injects 2-3 stars at start and again 20 s after each escape |

- **Training** (`run_rl_train.bat`): `--task random` is the default. Each episode and every `--task-switch-sec` (240 s) of game time a task is drawn (free 40%, drive 25%, foot 20%, evade 15%) and fed to the policy as a one-hot, so ONE model learns to obey every command.
- **Playing** (`run_rl_play.bat`): `--task drive` (fixed) or the default `--task file` and edit `models\rl_checkpoints\task.json` live, e.g. `{"task": "evade"}`.
- **Check obedience:** `python -m compute_brain.train_rl --mode eval --task all --eval-episodes 5` benchmarks every task (return, crash rate, police escapes, cop kills, driving share) and writes `eval_report_<task>.json`.
- Driving and on-foot are still two specialist agents (see V2.2); the task one-hot is an input to both.

### Limits (honest)
- Aiming is assisted (the script picks the target), not mouse aiming. No drive-by shooting.
- The agent does not choose to *leave* a car by itself in `free`/`drive`; it enters cars by walking up to them (auto-`F` assist) and leaves when wrecked or when the `foot` task asks.
- No aircraft yet (no telemetry flag).
- The C# was syntax-checked with the C# 5 compiler against stub GTA types, but not run inside GTA V: if SHVDN reports an error on `Insert`, send me the log line.


### V3.1 Network resilience and automatic Game PC discovery
- **Auto discovery (no IP needed).** `--host auto` (or `GAME_HOST=auto` in `.env`) finds the Game PC by (1) its UDP beacon on port 5558 (sent by the updated `rl_server.py`, disable with `--no-beacon`), then (2) a TCP scan of your local /24 for port 5555. Each candidate is verified with a real protocol reply. If the IP in `.env` does not answer, discovery runs automatically; the last working host is cached in `.last_game_host`.
- **If the network drops during training:** the trainer saves both agents plus their replay buffers right away (no crash), then waits and reconnects (backoff 2-15 s), re-running discovery in case the Game PC got a new IP (hotspot / DHCP change). It then ends the interrupted episode and continues training where it left off. `--reconnect-timeout-min N` gives up after N minutes (default 0 = wait forever; Ctrl+C still saves and exits).
- The Game PC server now detects a vanished trainer (TCP keepalive) and always serves the newest connection, so a reconnect is never stuck behind a dead one.
- Update the Game PC files again (`rl_server.py`) to get the beacon, keepalive and newest-connection-wins behaviour. Discovery by scan also works with the old server.


### V3.2 No-progress (stall) rule: wall-wiggling is no longer "moving"
Old rule: displacement over the last 20 steps >= 0.8 m counted as progress (+0.10), so wiggling along a wall was rewarded and the stuck counter never reached its limit. New rule (on foot AND in vehicles, `reward_engine.py`):
- If the player stays inside a `stall_radius_m = 4 m` area for a whole `stall_window_steps = 80` window (~6.4 s game time) with no hits/kills, it is **stalled**: penalty `-0.3` growing to `-1.8` per step, and after `stall_terminate_steps = 60` more steps the episode ends with an extra `-8` (game reset: the server steps back and turns the camera ~120 degrees away from the wall).
- **Not stalled:** hiding from police (stars flashing), hitting / killing NPCs or cops (resets the clock), entering a vehicle, boats / water.
- Wiggling no longer earns the +0.10 displacement reward while stalled; hits and kills also stop the old stuck counter.
- Game PC: a 12-step window now also triggers the A/D/S unstick keys when the character only slides along a wall (update `rl_server.py`).


### V3.3 Real-time clock, heavier stall rule, visible score
- **Game clock = real play time.** `LocalRewardEngine(step_dt=None)` (default) advances by a smoothed measurement of the real time per step, clamped so a lag spike / checkpoint save / GPU pause counts at most ~1 s. So "10 minutes on foot", "5 seconds in one spot" and the clean-drive milestones mean real minutes at your real FPS (before: a fixed 0.08 s/step, wrong whenever FPS was not 12.5).
- **Stall rule (on foot and in vehicles):** inside a 3 m radius for 5 s with no hits/kills = stalled. Penalty `-1.0` per step immediately, growing to `-5.0` per step after 12 s; after 6 more seconds the episode ends (`-8`) and the game PC turns the character away from the wall. Exempt: hiding from police (stars flashing), hitting/killing NPCs or cops, entering a car, boats/water. Tune: `stall_window_sec`, `stall_radius_m`, `stall_terminate_sec`.
- **Scoreboard.** Points are the unscaled rewards (the learner sees them x `--reward-scale`, so SB3/CSV `ep_rew_mean` looks 10x smaller). Console lines now show `PTS ep=... total=...`; episode lines show `points=`. Live files (update every ~2 s, totals survive restarts):
  - `models/rl_checkpoints/scoreboard.txt` (open it, or add it as an OBS text source)
  - `models/rl_checkpoints/scoreboard.json`
  Shows total points, this/last/best episode (with task), episodes, steps, play time, kills, cop kills, police escapes, cars used, points by task and by mode (driving / on foot). `--mode eval` / `play` write `scoreboard_eval.*` / `scoreboard_play.*` so they never mix into the training total. CSV has `points_episode`, `points_total`.


### V3.4 Damage dealt / taken and kill detection
- **Getting hit:** `-0.15` points per player health point lost (was `-0.03`), plus a decaying "recently hurt" signal in the observation (vec[23], replaces the old `entering_vehicle` input; layout size unchanged).
- **Hits you give:** every NPC health point lost while you are its last damager is rewarded (`+0.08`/HP balanced, `+0.12` rogue/foot task, `-0.10` calm/drive, `0` evade) - not only the first hit on each NPC. Telemetry: `damage_dealt`, `hit_events`.
- **Kill detection (RLTelemetry.cs):** a kill now counts if (1) you were the last damager, (2) `GET_PED_SOURCE_OF_DEATH` is you, or (3) the NPC died within 12 m of you within 2.5 s of you shooting / fighting. `dead_seen` counts every NPC seen dying nearby, whoever killed it. Console/CSV show `Kills`, `Hits`, `Dealt`, `Lost`, `DeadSeen`:
  - `DeadSeen` rises but `Kills` does not -> attribution still failing (tell me the situation: gun / punch / car).
  - Neither rises -> the script is not seeing the NPC (distance, despawn).
- Needs the updated `RLTelemetry.cs` **and** `rl_server.py` on the Game PC (press `Insert` in GTA V to reload scripts).


### V3.5 Rich telemetry, body-part scoring, custom rules, crash recovery
- **Everything the Game PC can send is documented in `game_computer/TELEMETRY.md`** (about 100 fields: player state, vehicle state, traffic and pedestrians ahead, police search area, zone, weapon, shots, headshots, per-body-part hits, aircraft class, busted, script health). Unknown fields pass through `rl_server.py` automatically, and `game_computer/telemetry_extra.txt` lets you ask the game for any other native by hash with no recompiling (`python tools/native_lookup.py <name>` finds the hash).
- **Body-part scoring:** `LocalRewardEngine.HIT_REGION_POINTS` (head 2.0, neck 1.5, torso 0.5, arms 0.3, legs 0.3) per damaging hit in fighting modes, plus +3 for a head kill.
- **Other new rules:** busted -25 (episode ends), on fire -1/step, ragdoll -0.2, flipped car -1, new city district +3 (once per session), flee the police search area +0.05/m, careful-driving penalties (sliding, tailgating, pedestrian near-miss) in calm / drive, aircraft not supported yet (the agent bails out after 40 steps).
- **`models/rl_checkpoints/custom_rewards.json`:** your own rules on any telemetry field (`delta`, `neg_delta`, `level`, `flag`, optional `tasks`, `objectives`, `max_per_step`), hot-reloaded, so reward changes never need a code edit.
- **Crash recovery everywhere:** in-game script (soft recovery), Game PC server (per-request protection + automatic rebuild/restart, `run_rl_server.bat` loop), trainer (`--max-restarts`, resumes from the latest checkpoint; `--fresh` / `--transfer-from` apply only to the first start).


### V3.6 Reward parity: walking and driving pay the same for the same effort
The agent must not prefer a mode just because it pays more. In `reward_engine.py`:
- **Movement:** `PROGRESS_RATE = 2.0` points per second at full effort in BOTH modes (running 6 m/s = `FOOT_FULL_SPEED`, driving 15 m/s = `CAR_FULL_SPEED`); slower movement pays proportionally less in both; +up to 50% after 30 s of non-stop movement; +33% while the police can see you. Measured: equal effort pays within ~10% (25% effort: ~1.3x; 100% effort: ~1.1x - the remainder is the deliberate -0.01/step on-foot time cost).
- **New ground:** `NEW_CELL_POINTS` per 10 m cell on foot, scaled per metre for cars so points per second match.
- **Same penalties in both modes:** stuck / stall / camping (the larger one applies, they no longer add up), damage taken (-0.15 per HP), wanted tax, ragdoll, fire. A stuck car costs about what standing still on foot costs, so leaving the car is never an escape.
- **Driving fixes:** either lane direction pays the same (the opposite lane used to cost -3 per step), reversing earns no movement pay, slow driving below ~14 km/h no longer loses its reward (camping is now measured in seconds, not steps), waiting in a red-light queue is free for 40 s, and the trainer-commanded exit for the `foot` task is no longer charged the -25 early-exit penalty.
- **Deliberate asymmetries that remain (yours):** the 10-minute on-foot budget (`--on-foot-limit-min`), boarding bonus and early-exit penalty, task rules (`drive` / `foot` / `evade`). Tune `PROGRESS_RATE`, `FOOT_FULL_SPEED`, `CAR_FULL_SPEED` to move the whole scale.


### V3.7 Getting out of vehicles: the exit action and its incentives
The agent now has a 5th action output, **exit** (needs to stay above 0.5 for 3 steps in a row, then 25 steps cooldown; in the `drive` task it only works when the car is smoking). Boarding stays automatic (walk up to a healthy car). The only things that make leaving good or bad are the rewards below (all constants at the top of `LocalRewardEngine`):

| Situation | Rule |
|---|---|
| On foot beyond the free budget (`--on-foot-limit-min`, default **5**) | linear penalty per step: `0.5/300 s` per second over the budget (0.5 per step after 5 more minutes), capped at 3.0. Boarding a vehicle resets it. |
| Leave a **healthy** vehicle | `EXIT_PENALTY_MAX = 25` right after boarding, shrinking linearly to 0 over `EXIT_PENALTY_DECAY_SEC = 180` s spent in the car. |
| Leave a **smoking** vehicle (engine or body health < `SMOKE_HEALTH = 400`) | **bonus** +10 .. +25 (worse state = bigger), no penalty. |
| Vehicle hits | `-0.05` per vehicle health point lost, `-2` extra per crash; a crash or wreck no longer ends the episode (the agent must climb out itself). |
| Smoking | `-0.5` growing to `-2.5` per step; on fire / engine dead `-3` per step. |
| Death (e.g. the car burns) | `-50`, episode ends. |
| Swapping to another car because the old one is damaged | not counted as "frequent switching". |

What the agent can see to make this decision (observation vector, now 29 values): vehicle damage, **smoke level**, crashes in this vehicle, what leaving would still cost, time on foot vs the budget, recent damage taken, plus the camera image. Logs/CSV show `vehicle_danger`, `veh_crashes`, `veh_punishment` (damage punishment taken in this car), `exit_out`, `exit_penalty`, `escaped_damaged_vehicle`.
Old checkpoints are converted automatically (new action / observation size; vision weights are kept). GTA smokes at roughly 400 engine health (my assumption: check in game and adjust `SMOKE_HEALTH`).


### V4.0 Scoring spec (default) and automatic clean-up
**The reward system is now exactly the points-per-second spec below and is the default** (`run_rl_train.bat` uses it; `--legacy-rewards` brings back the old per-step shaping). All numbers are constants `SPEC_*` at the top of `LocalRewardEngine` in `compute_brain/reward_engine.py`.

| Situation | Points |
|---|---|
| On foot | **-1 per second**; at 5 min **-100**, then **-100 every further minute** (boarding a vehicle stops it); **-30** if nobody was hit for 30 s |
| Moving (**walking and driving identical**) | each second of a burst costs **-1** for its first 5 s (a burst shorter than 2 s costs at least **-2**); every **extra second beyond 5 s of continuous movement pays +1** |
| Standing still in a vehicle | -1 per second (on foot the -1/s above already covers it) |
| Hitting a person (on foot, with a gun or with a vehicle) | **+30**; the hit that **kills +90** (calm / drive task: negative; evade task: 0) |
| Leaving a vehicle | **-200** right away, **-100** after 2.5 min, **0** after 5 min, then **+1 per second** stayed beyond 5 min; leaving a *smoking* vehicle pays **+100 .. +250** |
| Every hit on the vehicle | **-10** (a minor tap -2); smoking -2..-5 per second; burning -8 per second |
| Player dies (burned in the vehicle, or killed on foot) | **-500** |
| Episode ended because stuck / stalled | -10; busted -100 |

Interpretation choices: the first 5 s of a burst are charged as they happen (-1 each) and are not refunded when the run continues; a "hit that kills" pays 90 instead of 30 + 90. Other extras from earlier versions (police escape +100, new city district +3, body-part and headshot bonuses, wanted tax, custom rules) are unchanged.

**Automatic clean-up** (`compute_brain/cleanup.py`, runs when training starts, after every replay save and at the end; `--keep-checkpoints N` default 3, `--no-cleanup` to disable, manual: `python -m compute_brain.cleanup --dry-run`): keeps the newest 3 periodic checkpoints / converted-agent saves / old logs; deletes unusable old replay buffers (about 2 GB each) and the unused single-policy replay buffer. Never touches the current agents, current replay buffers, scoreboard or json settings, `--transfer-from` / `--model-path` files, or anything modified in the last minute.

## V5.0 (v1 build) - activities, long holds, unit rewards

Everything about the v1 build (what it does, which files go to which PC, how to teach an activity with F11, flags, what is verified) is in
`V1_RUNBOOK.md` at the project root; design reasons are in `BRAINSTORM.md`. Short version: the agent has a 6th output (hold time 0.1-4 s, cut short
by interrupts), activities are chosen on the Game PC (F11 + numpad) and synced here, rewards are +1 / -1 per component (`--reward-mode points` for the
old sizes), constraints (`constraints.json`) shield / penalise, the critic gets the privileged telemetry array, and old checkpoints / demonstrations are converted.

## V5.1 Reward matrix (default reward system)

`models/rl_checkpoints/reward_matrix.csv`: rows = every telemetry value + derived quantities, columns = activity profiles + `ALL`, cell = signed weight; reward = sum(weight x value).
Open it in Excel, edit, save: it is re-read while training runs. `REWARD_MATRIX.md` (project root) shows it in readable form; `V1_RUNBOOK.md` section 5f explains the row kinds
(level / flag / up / down / edge / duration / event), the `ALL` column, context gates and how a new activity gets its own column. `--reward-system spec` restores the hand-written rules.
