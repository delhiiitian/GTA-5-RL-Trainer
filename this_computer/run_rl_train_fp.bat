@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo FIRST-PERSON run: folder models\fp  (V1 and V2 are never touched)
echo   * set the game camera to FIRST PERSON once (V key / camera setting) and keep it that way
echo   * bigger picture: --frame-profile quality = 128x224 colour, 3 frames (the Game PC follows automatically)
echo   * the CNN starts from the V2 agents' vision weights (edge filters copied from grey to colour)
echo   * the learning report for this run:  run_verify_report_fp.bat
echo   * you can switch to a bigger picture with:  run_rl_train_fp.bat --frame-profile hd   (heavier)
echo.

if not exist "models\fp" mkdir "models\fp"
set SRC=models\v2
if not exist "%SRC%\gtav_sac_driving_latest.zip" set SRC=models\rl_checkpoints
for %%F in (reward_matrix.csv constraints.json custom_rewards.json objective.json gtav_sac_driving_latest.zip gtav_sac_on_foot_latest.zip gtav_sac_fight_latest.zip gtav_sac_shoot_latest.zip) do (
    if not exist "models\fp\%%F" if exist "%SRC%\%%F" copy /y "%SRC%\%%F" "models\fp\%%F" >nul
)

where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_rl --mode train --algo sac --batch-size 512 --gradient-steps 8 --buffer-size 20000 --learning-starts 256 --device cuda --save-dir models/fp --frame-profile quality --reward-vector --coach 0.3 --shoot-drill --vision cnn %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_rl --mode train --algo sac --batch-size 512 --gradient-steps 8 --buffer-size 20000 --learning-starts 256 --device cuda --save-dir models/fp --frame-profile quality --reward-vector --coach 0.3 --shoot-drill --vision cnn %*
    goto :done
)
echo [ERROR] Python was not found in PATH.
:done
echo.
pause
endlocal
