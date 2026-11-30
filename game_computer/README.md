# Game Laptop (`game_computer`)

Copy this entire `game_computer` folder onto the laptop running GTA 5.

## 1. Install Dependencies & Open Port 8765
```powershell
.\scripts\setup_game_laptop.ps1
```
(Or manually: `python -m pip install -r requirements.txt` and allow TCP port `8765` on Private Wi-Fi.)

## 2. Launch GTA 5 & Start Connector
1. Open GTA 5 in **Windowed Borderless** mode (`1280x720` or `1920x1080`).
2. Under **Settings -> Keyboard / Mouse -> Mouse Input Method**, set **DirectInput** or **Windows**.
3. Run from inside `game_computer`:
```powershell
python -m game_connector.server --token change-me-gta-secret --fps 18
```
Use the printed IPv4 address as `GAME_HOST` in `this_computer\.env`.

---

## 3. Phase 2 Lockstep RL Server (`run_rl_server.bat`)
Streams `84×160` grayscale frames + `RLTelemetry.cs` UDP telemetry (`127.0.0.1:5556`) over TCP `5555` (`35 ms` step tick) and drives GTA V using [`keybindings.json`](keybindings.json).

- **Game PC files to keep synced after server/sensor updates:**
  - `RLTelemetry.cs` (also copied automatically by `run_rl_server.bat` to standard GTA V `scripts\` folders; copy manually if using a custom install path and reload ScriptHookVDotNet with `Insert`)
  - `game_connector\rl_server.py`
  - `shared\rl_protocol.py`
  - `keybindings.json`
- **Unified Vehicle + On-Foot Control:** Default mode lets the RL policy control both driving (`reset_vehicle` 4-way unstick cycle) and on-foot navigation (`Mouse + W` with `cam_player_angle` / `cam_pitch` closed-loop camera alignment; `A`/`D`/`S` unlocked only during wall unstick; `F` debounced with GTA V `entering_vehicle` guard). Pass `--auto-recover` only if you want the legacy scripted carjack bot instead.
- See `this_computer\README.md` (bottom section) for the complete reward ground truth, objective modes (`balanced` | `calm` | `rogue`), and CSV telemetry reference.

## 4. V3 update (shooting, police telemetry, task commands)
Copy `RLTelemetry.cs`, `game_connector\rl_server.py` and `shared\rl_protocol.py` again, restart `run_rl_server.bat`, press `Insert` in GTA V.
The script now listens on UDP `5557` for `fire=1;wanted=N` commands, gives the player a pistol + SMG with infinite ammo, and reports police/combat telemetry. See `this_computer\README.md` (section V3).
