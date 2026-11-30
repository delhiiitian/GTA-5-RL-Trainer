@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Pre-flight check: machine, saved models, Game PC (run run_rl_server.bat there first).
python -m compute_brain.doctor %*
echo.
pause
endlocal
