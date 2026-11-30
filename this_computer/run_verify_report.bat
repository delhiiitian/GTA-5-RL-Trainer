@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Making the learning report (graphs of accuracy, crashes, deaths, speed, reward ...).
echo Output: verification\^<run name^>\index.html  (opens in the browser)
echo Pass --run models\v2 to make only one run, --bucket-min 10 for a point every 10 minutes.
echo.

where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.verify_report --open %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.verify_report --open %*
    goto :done
)
echo [ERROR] Python was not found in PATH.

:done
echo.
pause
endlocal
