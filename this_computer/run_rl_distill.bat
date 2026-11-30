@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Merging all trained agents into ONE unified model (no game needed): models\rl_checkpoints\gtav_sac_unified_latest.zip
python -m compute_brain.train_rl --mode distill --device cuda %*
echo.
echo Play with it:  run_rl_play.bat --unified
pause
endlocal
