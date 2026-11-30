@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Offline imitation training on ALL your recordings (models\v2 + the older run in models\rl_checkpoints).
echo STOP THE TRAINER FIRST. You can run this as often as you like: every run continues from the saved agent, measures itself on recordings
echo it did not train on, and only saves if it really got better (a backup of the previous agent is kept).
echo.
echo   run_train_on_demos.bat                 -^> ALL agents (driving, on_foot, shoot, fight, ...), 20 passes each
echo   run_train_on_demos.bat --reset-head    -^> first reset each collapsed output head, then train
echo   run_train_on_demos.bat --mode shoot    -^> only one specific agent (driving / on_foot / shoot / fight)
echo.
set KMP_DUPLICATE_LIB_OK=TRUE
where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_on_demos --run models/v2 --extra models/rl_checkpoints --epochs 80 %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_on_demos --run models/v2 --extra models/rl_checkpoints --epochs 80 %*
    goto :done
)
echo [ERROR] Python was not found in PATH.
:done
echo.
pause
endlocal
