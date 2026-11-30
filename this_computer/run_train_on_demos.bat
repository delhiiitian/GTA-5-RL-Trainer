@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Offline imitation training on ALL your recordings (models\v2 + the older run in models\rl_checkpoints).
echo STOP THE TRAINER FIRST. You can run this as often as you like: every run continues from the saved agent, measures itself on recordings
echo it did not train on, and only saves if it really got better (a backup of the previous agent is kept).
echo.
echo   run_train_on_demos.bat                 -^> driving agent, 12 passes over the data
echo   run_train_on_demos.bat --reset-head    -^> first reset the collapsed steering output, then train
echo   run_train_on_demos.bat --mode on_foot  -^> another agent (on_foot / shoot / fight)
echo.
set KMP_DUPLICATE_LIB_OK=TRUE
set "ARGS=%*"
echo %ARGS% | find "--mode" >nul
if %errorlevel%==0 (
    python -m compute_brain.train_on_demos --run models/v2 --extra models/rl_checkpoints --epochs 12 %*
) else (
    python -m compute_brain.train_on_demos --run models/v2 --mode driving --extra models/rl_checkpoints --epochs 12 %*
)
echo.
pause
endlocal
