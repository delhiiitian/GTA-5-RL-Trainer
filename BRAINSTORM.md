# GTA V "plays like a human" - design brainstorm and decisions

Living document. Written so that someone who was not in the conversation can understand **what we built, why, what is
verified, and what comes next.** Newest decisions are at the bottom of each section. Code references are paths in this repo.

---------------------------------------------------------------------------------------------------------------------

## 1. Objective and hard limits

**Objective:** a computer plays GTA V the way a person does: it looks at the screen, uses only keyboard and mouse, runs
and drives in long smooth stretches (not twitchy steps), shoots and fights, avoids or provokes police, enters and leaves
vehicles, and can be taught new activities by a human playing them once.

**Hard limits (do not exceed):**
| resource | limit | how we stay inside |
|---|---|---|
| Trainer PC GPU | RTX 5050 laptop, 8 GB VRAM | small CNN (Nature-CNN, 84x160 grey, 4-frame stack), batch 512, one update burst per *decision* |
| Trainer PC RAM | 31.7 GB, page file 6 GB | replay buffers are memory-mapped files on disk (`mmap_buffer.py`), demos on disk (`demo_store.py`); never hold 2 GB arrays in RAM |
| Disk | keep it small | automatic clean-up keeps newest 3 checkpoints (`cleanup.py`) |
| Input | keyboard + mouse only (no gamepad) | everything is expressed as key holds and mouse movement |

---------------------------------------------------------------------------------------------------------------------

## 2. What exists today (as of this document)

**Two PCs.** Game PC runs GTA V + `RLTelemetry.cs` (ScriptHookVDotNet script) + `rl_server.py`; trainer PC runs
`train_rl.py`. Lockstep TCP between them; UDP telemetry inside the Game PC; LAN discovery beacon so the trainer finds the
Game PC by itself.

**Agents.** Two SAC specialists trained in one session: `driving` and `on_foot` (own replay buffers, shared training loop,
`multi_policy.py`). Observation = image stack (4x84x160) + 29-number vector. Action = 5 numbers
`[steer, throttle, pitch-or-handbrake, fire, exit-or-jump]`.

**Input mapping on the Game PC** (`rl_server.py`): on foot, throttle > 0.12 holds W, > 0.35 adds Shift (sprint); steer moves the
mouse left/right; the 3rd output sets the camera pitch (look up/down, needed for aiming); fire holds right mouse (aim) and
left-clicks (shot goes along the crosshair); the 5th output is jump. In a car: A/D, W/S, Space handbrake, F exit.

**Rewards** (`reward_engine.py`, points per second, the "spec"): on foot -1/s, -100 lump at 5 min then every minute, -30 if
nobody hit for 30 s; movement bursts -1/s for the first 5 s then +1/s while it continues (same for walking and driving);
hit a person +30, kill +90; vehicle hit -10; leaving a car -200 -> -100 at 2.5 min -> 0 at 5 min -> +1/s beyond; death -500.
Tasks: free / drive / evade (random training), plus a **foot-only command that is never rolled at random** (it forces the
player out of cars, so it must be asked for explicitly).

**Human teaching ("demo mode").** Press **F11** in the game: the server stops sending the agent's inputs, you play, and every step
is recorded as the agent's own action vector (`human_input.py`: key state + raw mouse). Recorded steps go to the replay
buffer and to a behaviour-cloning loss (`--bc-weight`). They are stored per agent in `models/rl_checkpoints/demos_<agent>/`.

**Resilience.** Save-and-reconnect on network loss, supervisor restarts, atomic checkpoint writes, corrupt-checkpoint
recovery (new agent borrows vision weights), game-script soft recovery, automatic stale-model clean-up.

**Telemetry.** ~110 fields (see `game_computer/TELEMETRY.md`): vehicle state, body-part hits, police, surroundings, weapons.
New values can be added through `telemetry_extra.txt` without recompiling the game script.

---------------------------------------------------------------------------------------------------------------------

## 3. Problems found, and what each taught us

| symptom | real cause | fix / status |
|---|---|---|
| "model is not learning" | only ~26k steps ever, ~3 steps/s; episodes ended (stall reset) before big rewards could occur | more data, demos, longer holds (see section 5) |
| 1-step episodes at -500 | the dead player is "dead" on every reset, so death was charged each time | death charged once per life |
| random jumping | the old handbrake-as-action-button jumped whenever it was held | jump is now its own, rate-limited output |
| gun pointing down | camera pitch locked and shots fired by script | agent controls pitch; right-mouse aim + real crosshair shots |
| driving "penalised" while playing | log showed `Task=foot`: the foot-only command was in the random rotation and forced the player out of cars | foot-only no longer rolled at random |
| MemoryError / CUDA error | 2 GB replay buffers per agent reserved up front + demo loader kept ~20 GB (my bug: every step held a full-size copy) | mmap buffers, on-disk chunked demo store |
| corrupt checkpoint loop | save interrupted by the crash | atomic saves; corrupt file moved aside, vision weights borrowed |
| stop-start movement | per-step noise flipped W on/off; each step was only 35 ms of keys | action repeat; see section 5 for the real fix |

Lesson: most "AI is bad" symptoms were **data volume, step timing, reward plumbing and memory**, not the network.

---------------------------------------------------------------------------------------------------------------------

## 4. Ideas discussed and the verdict on each

| idea | verdict |
|---|---|
| Train small skills separately (shoot, fight, run, jump-and-survive, drive...) | **Yes.** Faster (dense reward, short episodes). Keep each skill separate so nothing is forgotten. |
| "One big matrix, only the used part updates" | Not how neural nets work (shared weights change on every update). The right form: **shared vision network + one small head per activity + a selector** (mixture of experts / skill library). |
| Combine separate skills into one model later | **Policy distillation** (copy the specialists' behaviour into one network, then fine-tune). Do not average weights. Optional - the specialists remain the source of truth. |
| Add a new activity later | Easy with separate heads on a shared (frozen) vision net: train, register, done. Needs controls mapping, telemetry, reward, start scene. |
| Use pretrained vision models | Possible (needs colour, bigger frames, slower). Test A/B later; speed and data come first. |
| LSTM / long memory | Real need ("run until I reach the car"), but the practical route is **long-held actions with interrupts** (section 5), not a recurrent policy rewrite. |
| Gamepad analog | Not available (keyboard + mouse only). Smoothness comes from holding, not from analog values. |

---------------------------------------------------------------------------------------------------------------------

## 5. Step length and smoothness: the real problem

Today one decision is held for 3 game ticks (~0.1 s). A person sprints for seconds and walks 20-30 m before deciding
anything. Wanted: **one decision can move the player from a few steps up to 5-6 car lengths (~25-30 m, ~4-5 s of sprint).**

Decision: **the agent chooses how long to hold, and events can interrupt the hold.**
- New action output `hold` (log scale, e.g. 0.1 s ... 4 s on foot, 0.1 ... 1 s driving; per-activity maximum).
- The Game PC keeps the keys down (and the mouse look going) for that long without any gap.
- **Interrupts end the hold early**: stuck against an obstacle, damage taken, new person/car/cop within range, vehicle near, death,
  cut-scene, a wanted-level change. The agent then decides again with a fresh view. This is the "run until something shows up".
- Fewer decisions per game minute means **less GPU work** (good for the compute limit) and rewards that are already summed per decision.
- Long holds make exploration coherent (no W flicker). Short holds remain for aiming and driving corrections.
- Checkpoint impact: one extra action output -> one-time conversion (vision weights are kept).

Memory beyond holds: add last action, time since last stop/jump/look to the vector observation (cheap) when needed.

---------------------------------------------------------------------------------------------------------------------

## 6. Telemetry as an ordered array + schema (proposal)

The game script can send everything ScriptHookV exposes. Today it is JSON (name -> value). Proposal:
- The script sends a **fixed ordered float32 array**; the order is defined by a **schema** (`telemetry_schema.json`: index, name, type, unit, version).
- The schema is sent once on connect and cached by the trainer; a version number detects mismatches.
- New fields are **appended** (never reordered), so old recordings and checkpoints stay valid.
- The trainer builds the observation vector and every reward rule **by name** from the schema, so the reward function can use anything.
- JSON stays as a fallback for ad-hoc extras (`telemetry_extra.txt`).
- Benefit: smaller packets, no parsing errors from strings, recordings of whole sessions as a table (useful for analysis and for training rewards offline).

---------------------------------------------------------------------------------------------------------------------

## 7. Activity selection by the human (the user's proposal) - evaluation

**Proposal:** a single key interrupts the game; the Game PC terminal asks "which activity?" (e.g. `11` = driving); the choice is
sent to the trainer so every recorded step carries an activity label. Pressing the key again hands control back to the agent.
The menu has an **"other"** entry to create a new activity, saved on the Game PC and synced to the trainer.

**Verdict: good, and it is the right foundation.** Labelled demonstrations are what make per-activity training possible.

What to keep as proposed:
- One key toggles human/agent (already works: **F11**, set by `"agent_takeover"` in `keybindings.json` or `--demo-key`; H is the headlight key in GTA V, so it is not used).
- An **activity registry** (`activities.json`): id, name, which agent/head it trains, controls mapping, reward profile, scenario,
  maximum hold. The Game PC holds the master copy; the trainer receives it on connect, so both are always in sync.
- "Other" creates a new registry entry. A new activity with no reward is **imitation-only** (copy the human); give it a reward
  profile later to improve it by RL.

Improvements I recommend:
1. **Where you pick the activity.** A terminal prompt means leaving the game window (alt-tab) while the world keeps running.
   Better: an **in-game on-screen menu** drawn by the script when you press F11, choose with the numpad digits (they are free except in aircraft/submarines; the number row would change weapons), and the terminal
   only for creating new activities. Fallback if that is too much work: choose in the terminal *before* you start playing (the
   server asks once; the choice stays until you press F11 again to change it).
2. **Mark noise automatically, don't rely on you.** Steps are tagged `valid=false` and excluded from imitation when: the player is dead,
   a cut-scene or fade is playing, the respawn/hospital sequence is running, loading, being arrested, or for N seconds after any of those. Telemetry
   for this exists (`is_dead`, `is_busted`) or is easy to add (cut-scene / screen-fade natives).
3. **The "in between" part is not pure noise.** After a vehicle blows up you have to find a new vehicle - that is a real skill
   ("find a vehicle"). Recommended: treat it as its **own activity** (selectable) and keep it out of "drive" data. While you are
   in a session, if the situation no longer fits the activity (you are on foot but the activity is *driving*), the step is tagged
   `off_activity` and ignored for that activity's training.
4. **Fixed number of activity slots.** The observation carries the activity as a one-hot. Reserve e.g. 32 slots now, so adding an
   activity never changes the observation size and never breaks checkpoints.
5. **Segment markers.** Every recording is a list of segments `(activity, start, end, valid)`, so you can re-label or discard a bad
   session afterwards without playing again.

---------------------------------------------------------------------------------------------------------------------

## 8. Version 5 - the approach we are converging on

1. **Activity registry + human-session flow** (section 7): F11 toggles, you choose the activity, steps are labelled and validated.
2. **Variable hold duration with interrupts** (section 5).
3. **Telemetry array + schema** (section 6); reward rules written against field names.
4. **Per-activity heads on a shared, frozen vision network**; selector = the activity you choose or the command you give.
5. **Teach by demonstration first, then RL**: imitation (BC) on the labelled demos -> RL fine-tune with the activity's reward.
6. **Later (optional):** distill all heads into one model; pretrained vision encoder A/B test; learned selector.

Suggested order of work (each step is usable on its own): 2 -> 1 -> 4 (+ demos) -> 3 -> 6.

**Open questions for the user**
- Is an on-screen in-game menu acceptable, or must it be the terminal?
- First activities to define (names + reward in one line each).
- Maximum hold per activity (on foot 4 s? driving 1 s?).
- Which things must *never* be learned (e.g. shooting police when `calm`)?

---------------------------------------------------------------------------------------------------------------------

## 8b. Decisions added after review (user answers)

**Driving also uses long holds.** In a car the agent keeps W down continuously, steers about once a second when needed (hold up to ~1-2 s,
cut short by obstacles/traffic/damage), and uses S to reverse when stuck. "Stuck" is an interrupt event that triggers a reverse manoeuvre
(first as a simple assist rule, later learned from demonstrations). On-screen in-game menu is accepted for choosing the activity.

**"Never do this" rules are NOT activities - they are constraints.** An activity says what to do; a constraint says what is forbidden or
must be recovered from, and it applies across activities. Stored in one registry (`constraints.json`), hot-reloaded, synced like activities.
Each constraint has: a condition on telemetry (e.g. `target_is_cop and fire`, `in_water and in_vehicle`), a scope (which activities),
and an enforcement level:
1. *Shield (hard)* - the Game PC server blocks the action before it reaches the game (e.g. the left click is dropped when the crosshair is on a cop under
   a "no violence to police" constraint). The agent can never do it, so it does not have to be punished into avoiding it by trial and error.
2. *Penalty (soft)* - a reward rule (like `custom_rewards.json`): the agent learns to avoid it, but it may try it a few times first.
3. *Data filter* - steps that violate the constraint are never recorded as demonstrations.
Use shield + penalty together for anything dangerous; penalty alone is fine for mild things.

**Accidents vs. choices (the water example).** Two different rules:
- *Do not choose it:* penalty/shield on the **transition** (driving into water); steer-away assist near water in vehicles.
- *If it happens, recover:* a recovery behaviour (get out, swim to shore, find a new vehicle) is rewarded (+ for leaving the water, + for reaching land),
  with **no extra penalty for being in water** so the agent is not discouraged from trying to escape. In practice an `in_water` event interrupts any hold and
  switches to a `recover_water` activity/behaviour until it is out. The same pattern is used for "vehicle destroyed -> find a vehicle" and "knocked down -> get up".

## 8c. Using the telemetry array as extra training input without depending on it

Goal: the exact same agent should still play when no game data is available (another game, no ScriptHookV), and the telemetry should still make
training faster here. Three techniques, strongest first:
1. **Privileged critic (asymmetric actor-critic):** the *critic* (value network, training only) sees pixels **and** the telemetry array; the *actor*
   (the part that plays) sees pixels only (plus the activity command). The critic learns values far faster with exact speed, distances and health,
   and the actor it teaches runs without any game data. This is the standard way to use simulator information without depending on it.
2. **Auxiliary prediction heads:** the vision network is also trained to *predict* telemetry from the picture (speed, road distance, nearest person distance,
   in-water, health). The vision features become meaningful much sooner. At play time the heads are simply ignored.
3. **Telemetry-input dropout (optional "GTA mode"):** if we also want the actor to use telemetry when it exists, train with the telemetry block randomly
   hidden (zeroed + a "missing" flag) a large share of the time. The agent then works with or without it, and is better with it.
Pretrained weights that travel to another game: the vision network and the pixel-only actor. Game-specific parts: telemetry readers, reward rules,
activity registry, controls mapping.
Implementation note: stable-baselines3 SAC keeps separate actor/critic feature extractors, so (1) needs a small custom policy class, not a rewrite.

---------------------------------------------------------------------------------------------------------------------

## 8d. The reward matrix (design decision after the demo-2 review)

**Problem found:** the exact "spec" rules replaced the older shaping, so nothing rewarded being on the road, driving along the lane or driving fast; only a movement streak was
paid. Patching one term at a time would not scale: the game gives ~100 values and every activity cares about a different subset.

**Decision:** one table. Rows = every telemetry value + derived quantities (127 rows, all 104 array values included), columns = activity profiles + `ALL`, cell = signed weight.
Reward = sum of weight x value. Properties that make it safe:
1. *Dot matrix per activity:* calm driving switches on only the driving rows; combat / exploration rows are 0 there. Rogue driving switches on speed + hurting people and ignores the road.
2. *`ALL` column* for what must always hold (death, fire, health loss, police stars, water, never hurt police). A filled activity cell (even 0) overrides it, blank inherits.
3. *Context gates:* vehicle rows only in a vehicle, foot rows only on foot (road distance must never pay while walking).
4. *Row shapes:* level (linear, e.g. km/h / 100), flag, up / down (events), edges, **duration (grows the longer it lasts)**, `inv` (closer = more). Caps stop any rate from exploding.
5. *Bias control:* nothing is worth 90 points any more; weights are on the same +-1 scale, kills +1, a hit +0.3..0.6, a second of good driving about +1. One decision is clipped to +-5.
6. *Editable by a non-programmer:* a CSV (Excel), hot-reloaded; new rows for any `x_...` value, new columns for new activities (created automatically as a copy of the profile you pick).
7. *Judgement calls recorded:* swimming and police stars are negative and grow with time (stars also with their number); leaving a car right after boarding costs, after 5 minutes it is free;
   sprinting while swimming must still be net negative; hurting police is always negative; `info` rows (coordinates, ids) can never be rewarded (no memorising places).

**Not changed:** episode termination (death, stuck, stall) is still decided by the engine; the matrix only prices what happens. The earlier spec rules remain behind `--reward-system spec`.

---------------------------------------------------------------------------------------------------------------------

## 9. Honest status

- **Verified by tests (139 passing):** reward spec numbers, clean-up, demo store, memory-mapped buffer, action repeat, corrupt-checkpoint recovery.
- **Not verified in the running game:** crosshair aiming and pitch control, the F11 takeover end-to-end, jump output, body-part and kill telemetry,
  the new action-repeat feel. These need a play session after copying the updated files to the Game PC (`rl_server.py`, `human_input.py`,
  `RLTelemetry.cs`) and restarting both sides.
- **Known weak spots:** very little training data so far; old replay data has old reward scale; the Windows page file is small.

---------------------------------------------------------------------------------------------------------------------

## 9b. v1 build - what was actually built (see `V1_RUNBOOK.md` to run it)

Built and unit/integration tested: variable hold with interrupts (server side) and a 6th action output; activity registry + F11 menu with
numpad selection, on-screen overlay and console, new-activity creation synced to the trainer; activity one-hot (32 slots) + previous action in
the observation; demonstration windows (one human decision = until they change what they do), validity / noise filter, off-activity filter;
constraints (shield, edge penalty, demo filter) in `constraints.json`; unit (+-1) rewards as the default; privileged critic with an
actor that never sees the telemetry array plus modality dropout; ordered telemetry schema (104 fields, 160 slots); automatic conversion of
old checkpoints and padding of old demonstrations; memory-mapped replay and demonstration stores.

Also built in the final pass (everything that had been deferred): per-activity skill agents (own agent / replay / demos, created on demand), memory
(GRU over the last 8 decisions, instead of a recurrent replay buffer), optional frozen ImageNet ResNet-18 branch, auxiliary telemetry-prediction head,
distillation of all agents into one unified model, a learned activity selector with hysteresis, and a pre-flight doctor. Picture: grey (default) or colour,
chosen with FRAME_COLOR / FRAME_SIZE in the trainer's .env; the Game PC follows through protocol v4.

Not verified in the running game yet: everything that needs GTA V (F11 takeover, overlay, long holds with real interrupts, aiming, cut-scene fields).

---------------------------------------------------------------------------------------------------------------------

## 10. Change log of this document
- Initial version: objective, current system, lessons, idea verdicts, hold-with-interrupts design, telemetry array proposal,
  activity-selection evaluation, v5 plan.
- Takeover key changed from H (headlights) to F11: checked against every PC binding in `keybindings.json`; F4 is the ScriptHookVDotNet console and Insert reloads scripts, so those are avoided.
- Review 1: driving uses long holds + reverse-when-stuck; on-screen menu accepted; constraints (never-do rules, accident recovery) as a separate
  registry from activities; privileged critic / auxiliary heads / telemetry dropout so the agent works with or without game data.
- v1 build: implemented sections 5-8 (holds with interrupts, activities, constraints, privileged critic, schema, unit rewards); see 9b and V1_RUNBOOK.md.
- Final pass: skill agents, memory, pretrained vision option, auxiliary head, distillation, learned selector, doctor (see V1_RUNBOOK.md section 5b).
- Picture modes: grey default, colour via `.env` (FRAME_COLOR / FRAME_SIZE), switched on the Game PC by the trainer's request (V1_RUNBOOK.md section 5c).
- Reward matrix (section 8d): rows = all telemetry values + derived, columns = activity profiles + ALL, cells = signed weights; CSV, hot reload, REWARD_MATRIX.md.
- Shooting accuracy: a shot that hurts nothing is a penalty, a shot that hurts a person or a vehicle is a reward (rows shots_missed / shots_on_target / veh_hit_events; new telemetry veh_hit_events, veh_damage_dealt).
- Swings: melee swings / punches counted from the attack button (agent + human, one per animation, melee or bare-hand weapon only); a swing that hurts nothing is a penalty, one that lands is a reward (rows swings / swings_missed / swings_on_target).
- Reward additions: forward-only speed + free-reverse penalty, crash chains, camping square (growing penalty without stars), dry-spell penalty; live statistics HUD on the Game PC (UDP 5559) for videos.
- Driving: crash gaps (closer = more penalty, 1 minute or more = none), crash-free reward growing linearly after 1 minute, slow-driving penalty (<35 km/h for >10 s, growing) and a linear reward above 35 km/h.
