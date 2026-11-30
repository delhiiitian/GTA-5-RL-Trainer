@echo off
setlocal EnableExtensions
cd /d "%~dp0"

for %%D in (
    "C:\Program Files (x86)\Steam\steamapps\common\Grand Theft Auto V"
    "C:\Program Files (x86)\Steam\steamapps\common\Grand Theft Auto V Enhanced"
    "C:\Program Files\Rockstar Games\Grand Theft Auto V"
    "C:\Program Files\Rockstar Games\Grand Theft Auto V Enhanced"
    "C:\Program Files\Epic Games\GTAV"
    "D:\Games\Grand Theft Auto V"
    "D:\SteamLibrary\steamapps\common\Grand Theft Auto V"
) do (
    if exist "%%~D\scripts\" (
        copy /y "%~dp0RLTelemetry.cs" "%%~D\scripts\RLTelemetry.cs" >nul 2>&1
        REM telemetry_extra.txt is only copied when missing, so edits made in the scripts folder are never overwritten
        if not exist "%%~D\scripts\telemetry_extra.txt" if exist "%~dp0telemetry_extra.txt" copy "%~dp0telemetry_extra.txt" "%%~D\scripts\telemetry_extra.txt" >nul 2>&1
    )
)

echo Starting System A Lockstep RL Server on tcp://0.0.0.0:5555 ...
echo Listening for RLTelemetry.cs UDP packets on 127.0.0.1:5556 ...
echo Make sure GTA V Story Mode is running (BattlEye disabled).
echo The server restarts itself automatically if it ever crashes (Ctrl+C to quit).
echo F11 in the game = take over and teach the agent (numpad picks the activity, Num0 = new). Use GTA borderless/windowed for the overlay.
echo.

set "PYCMD="
where python >nul 2>&1
if %errorlevel%==0 set "PYCMD=python"
if not defined PYCMD (
    where py >nul 2>&1
    if %errorlevel%==0 set "PYCMD=py -3"
)
if not defined PYCMD (
    echo [ERROR] Python was not found in PATH.
    goto :done
)

:run
%PYCMD% -m game_connector.rl_server %*
if errorlevel 1 (
    echo.
    echo [WARN] The RL server process exited with an error - restarting in 3 seconds. Ctrl+C to quit.
    timeout /t 3 /nobreak >nul
    goto :run
)

:done
echo.
pause
endlocal
