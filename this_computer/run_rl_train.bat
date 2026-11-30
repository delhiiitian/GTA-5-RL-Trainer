@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Starting GPU-accelerated split-policy RL training (driving + on-foot specialists, SAC)...
echo Auto-resumes from latest checkpoint in models\rl_checkpoints unless --fresh is passed.
echo (Pass --host auto, --fresh, --reward-mode points, --bc-weight N as needed.)
echo Teach it: press F11 in the game, pick an activity with the numpad, play, press F11 again.
echo See V1_RUNBOOK.md in the project root.
echo.

where python >nul 2>&1
if %errorlevel%==0 (
    python -m compute_brain.train_rl --mode train --algo sac --batch-size 512 --gradient-steps 4 --buffer-size 20000 --learning-starts 256 --device cuda %*
    goto :done
)

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -m compute_brain.train_rl --mode train --algo sac --batch-size 512 --gradient-steps 4 --buffer-size 20000 --learning-starts 256 --device cuda %*
    goto :done
)

echo [ERROR] Python was not found in PATH.

:done
echo.
pause
endlocal
