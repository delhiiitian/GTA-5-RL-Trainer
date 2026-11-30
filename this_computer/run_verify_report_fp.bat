@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Learning report for the FIRST-PERSON run (models\fp) -^> verification\fp\index.html
echo.
where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.verify_report --run models/fp --open %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.verify_report --run models/fp --open %*
    goto :done
)
echo [ERROR] Python was not found in PATH.
:done
echo.
pause
endlocal
