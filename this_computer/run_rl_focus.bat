@echo off
setlocal EnableExtensions
cd /d "%~dp0"
rem  Train ONE thing only.   run_rl_focus.bat calm      (also: rogue | shoot | fight | explore | vehicle)
rem  The activity is locked (the Game PC menu cannot change it), only the matching agent learns, the others keep their weights.
rem  Uses the V2 folder (models\v2). Extra flags can follow, e.g. run_rl_focus.bat calm --host auto
set FOCUS=%1
if "%FOCUS%"=="" set FOCUS=calm
shift
echo Focus run: %FOCUS%   (folder models\v2, reward vector on, coach 30%% of the driving time)
echo.
if not exist "models\v2" mkdir "models\v2"
for %%F in (reward_matrix.csv constraints.json custom_rewards.json objective.json) do (
    if not exist "models\v2\%%F" if exist "models\rl_checkpoints\%%F" copy /y "models\rl_checkpoints\%%F" "models\v2\%%F" >nul
)
where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_rl --mode train --algo sac --batch-size 512 --gradient-steps 4 --buffer-size 20000 --learning-starts 256 --device cuda --save-dir models/v2 --reward-vector --coach 0.3 --vision cnn --focus %FOCUS% %1 %2 %3 %4 %5 %6 %7 %8 %9
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_rl --mode train --algo sac --batch-size 512 --gradient-steps 4 --buffer-size 20000 --learning-starts 256 --device cuda --save-dir models/v2 --reward-vector --coach 0.3 --vision cnn --focus %FOCUS% %1 %2 %3 %4 %5 %6 %7 %8 %9
    goto :done
)
echo [ERROR] Python was not found in PATH.
:done
echo.
pause
endlocal
