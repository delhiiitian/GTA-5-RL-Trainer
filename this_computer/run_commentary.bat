@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Live voice commentator for the stream (separate light process: it only READS the training log, so it can never disturb training).
echo   run_commentary.bat                     follows the newest run, speaks on this PC's default speakers
echo   run_commentary.bat --dry-run           only prints the lines
echo   run_commentary.bat --voice en-US-GuyNeural --quiet --rate +12%%
echo   run_commentary.bat --list-voices
echo Vision: Ollama model qwen2.5vl:3b comments on the live picture (--vlm "" = off, --vlm-cpu = keep the GPU free). Needs internet for the natural voice.
echo.
where python >nul 2>&1
if %errorlevel%==0 ( python -m compute_brain.commentator %* & goto :done )
where py >nul 2>&1
if %errorlevel%==0 ( py -3 -m compute_brain.commentator %* & goto :done )
echo [ERROR] Python was not found in PATH.
:done
pause
endlocal
