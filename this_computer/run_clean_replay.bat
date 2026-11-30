@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Removes the DUPLICATED demonstration copies (tele = 0) from the replay buffers of models\v2 (old versions copied the demos in again at every start).
echo STOP THE TRAINER FIRST. Needs free disk space of about the size of one buffer (about 2.2 GB for driving). The old buffer stays as replay_^<mode^>.before_clean.
pause
for %%M in (driving shoot on_foot) do (
    echo.
    echo === %%M ===
    python -m compute_brain.clean_replay --run models/v2 --mode %%M
)
echo.
pause
endlocal
