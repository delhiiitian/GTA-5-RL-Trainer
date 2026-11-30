@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Running 100-step random-action lockstep test against System A...
echo (Uses GAME_HOST from .env, or pass --host ^<IP^> to override.)
echo.

where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_rl --mode test --steps 100 %*
    goto :done
)

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_rl --mode test --steps 100 %*
    goto :done
)

echo [ERROR] Python was not found in PATH.

:done
echo.
pause
endlocal
