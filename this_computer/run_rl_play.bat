@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Playing with the trained driving + on-foot agents (deterministic, no learning).
echo Pick what the agent does with --task:
echo    --task free     play like a human (drive / roam / fight / shoot police or flee)
echo    --task drive    take a car, drive on the road, hit nothing and nobody
echo    --task foot     stay on foot: explore, fight, shoot NPCs
echo    --task evade    police stars on: ditch the police
echo    --task file     change the task LIVE by editing models\rl_checkpoints\task.json  {"task": "evade"}
echo (Ctrl+C to stop.)
echo.

where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_rl --mode play --task file --device cuda %*
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_rl --mode play --task file --device cuda %*
    goto :done
)
echo [ERROR] Python was not found in PATH.

:done
echo.
pause
endlocal
