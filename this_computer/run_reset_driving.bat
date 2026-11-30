@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Resets the steering/throttle output of the DRIVING agent of models\v2 (it collapsed to "always D").
echo Keeps its vision, memory and your recorded driving; right after the reset the agent COPIES your driving (800 steps), so it starts as you.
echo STOP THE TRAINER FIRST (close its window), then press a key.
pause
set KMP_DUPLICATE_LIB_OK=TRUE
where python >nul 2>&1
if %errorlevel%==0 ( python -m compute_brain.reset_actor --run models/v2 --mode driving %* & goto :done )
py -3 -m compute_brain.reset_actor --run models/v2 --mode driving %*
:done
pause
endlocal
