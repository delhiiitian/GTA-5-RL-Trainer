@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Live All-Agent Vitals Spider Chart (updates every 1 min; faded rings: Now 100%%, mid 60%%, old 30%%).
echo Safe to run while run_rl_train_v2.bat is running!
echo.
echo   run_live_vitals.bat                      -^> ALL agents, 0 / 15 / 30 min rings, 60s refresh
echo   run_live_vitals.bat --slices 0,30,60     -^> 0 min / 30 min / 60 min comparison rings
echo   run_live_vitals.bat --mode driving       -^> zoom spider onto driving vitals only
echo   run_live_vitals.bat --mode shoot         -^> zoom spider onto shoot / foot combat vitals
echo   run_live_vitals.bat --refresh 15         -^> custom refresh interval in seconds
echo   run_live_vitals.bat --once               -^> print full breakdown, save PNG, and exit
echo.
set KMP_DUPLICATE_LIB_OK=TRUE
where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.live_vitals --run models/v2 %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.live_vitals --run models/v2 %*
    goto :done
)
echo [ERROR] Python was not found in PATH.
:done
pause
endlocal
