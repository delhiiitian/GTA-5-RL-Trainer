@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Training the activity selector from everything recorded with an activity chosen (needs >= 2 different activities).
python -m compute_brain.train_rl --mode selector --device cuda %*
echo.
echo Use it:  run_rl_play.bat --auto-activity
pause
endlocal
