
## Fix batch (server v5.3-2026-11-30)
- Demonstrations are no longer copied into a resumed replay buffer (they were duplicated with tele = 0 at every start). Clean old buffers once with `run_clean_replay.bat` (trainer stopped, ~2.2 GB free needed).
- The auxiliary vision task is OFF by default (`--aux-weight 0`); when on, it ignores rows without critic data.
- Shoot / fight steps taken in a vehicle go to the driving agent. Calm focus still lets the on-foot agent learn while it looks for a vehicle.
- Braking (S) works while the car rolls forward; the key really pressed is reported to the trainer when the server changes it.
- Coach: the road direction now comes from the script while driving (nearest_road_dist / nearest_road_angle, needs the new RLTelemetry.cs); its self-check survives block ends.
- lane_align pays only while driving on a road; shoot practice no longer pays a police-star tax.
- The trainer warns loudly when the drive has under 3 GB free; `reset_actor` / `clean_replay` refuse to run without space.
