@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo V2 run: separate folder models\v2 (the V1 run in models\rl_checkpoints is never touched).
echo   * the agent also sees the per-group reward of its last decision (--reward-vector)
echo   * vision stays the plain CNN; each specialist starts with the CNN weights of its V1 checkpoint
echo     (copied into models\v2 once; the new network layout makes the trainer keep them as .old_* and reuse only the CNN)
echo   * own reward_matrix.csv, telemetry_log.csv, hourly_progress*.csv and replay buffers in models\v2
echo.

if not exist "models\v2" mkdir "models\v2"
for %%F in (reward_matrix.csv constraints.json custom_rewards.json objective.json gtav_sac_driving_latest.zip gtav_sac_on_foot_latest.zip gtav_sac_fight_latest.zip gtav_sac_shoot_latest.zip) do (
    if not exist "models\v2\%%F" if exist "models\rl_checkpoints\%%F" copy /y "models\rl_checkpoints\%%F" "models\v2\%%F" >nul
)

where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_rl --mode train --algo sac --batch-size 256 --gradient-steps 4 --buffer-size 20000 --learning-starts 256 --bc-weight 0.25 --aux-weight 0.1 --shift-pad 2 --device cuda --save-dir models/v2 --reward-vector --coach 0.3 --shoot-drill --vision cnn %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_rl --mode train --algo sac --batch-size 256 --gradient-steps 4 --buffer-size 20000 --learning-starts 256 --bc-weight 0.25 --aux-weight 0.1 --shift-pad 2 --device cuda --save-dir models/v2 --reward-vector --coach 0.3 --shoot-drill --vision cnn %*
    goto :done
)
echo [ERROR] Python was not found in PATH.
:done
echo.
pause
endlocal
