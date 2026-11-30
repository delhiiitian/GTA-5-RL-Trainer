@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "GTAV_DIR=%~1"
if defined GTAV_DIR set "GTAV_DIR=%GTAV_DIR:"=%"

if not defined GTAV_DIR (
    for %%D in (
        "C:\Program Files (x86)\Steam\steamapps\common\Grand Theft Auto V"
        "C:\Program Files (x86)\Steam\steamapps\common\Grand Theft Auto V Enhanced"
        "C:\Program Files\Rockstar Games\Grand Theft Auto V"
        "C:\Program Files\Rockstar Games\Grand Theft Auto V Enhanced"
        "C:\Program Files\Epic Games\GTAV"
        "D:\Games\Grand Theft Auto V"
        "D:\SteamLibrary\steamapps\common\Grand Theft Auto V"
    ) do (
        if not defined GTAV_DIR if exist "%%~D\GTA5.exe" set "GTAV_DIR=%%~D"
        if not defined GTAV_DIR if exist "%%~D\GTA5_Enhanced.exe" set "GTAV_DIR=%%~D"
    )
)

if not defined GTAV_DIR (
    echo Could not auto-detect your GTA V folder.
    set /p "GTAV_DIR=Enter GTA V folder path (or press Enter to skip copying RLTelemetry.cs): "
    if defined GTAV_DIR set "GTAV_DIR=%GTAV_DIR:"=%"
)

if defined GTAV_DIR (
    if exist "%GTAV_DIR%\" (
        if not exist "%GTAV_DIR%\scripts" mkdir "%GTAV_DIR%\scripts"
        copy /y "%~dp0RLTelemetry.cs" "%GTAV_DIR%\scripts\RLTelemetry.cs" >nul
        if errorlevel 1 (
            echo [WARN] Failed to copy RLTelemetry.cs to "%GTAV_DIR%\scripts\RLTelemetry.cs".
        ) else (
            echo [OK] Copied RLTelemetry.cs to "%GTAV_DIR%\scripts\RLTelemetry.cs".
        )
        if not exist "%GTAV_DIR%\ScriptHookV.dll" (
            echo [WARN] ScriptHookV.dll not found in "%GTAV_DIR%".
        )
        if not exist "%GTAV_DIR%\ScriptHookVDotNet.asi" (
            echo [WARN] ScriptHookVDotNet.asi not found in "%GTAV_DIR%".
        )
        if exist "%GTAV_DIR%\ScriptHookVDotNet.log" (
            echo [INFO] Found ScriptHookVDotNet.log in "%GTAV_DIR%". Check it if no packets arrive.
        )
        findstr /i "ReloadKeyBinding=None" "%GTAV_DIR%\ScriptHookVDotNet.ini" >nul 2>&1
        if not errorlevel 1 (
            echo [WARN] ScriptHookVDotNet.ini has ReloadKeyBinding=None ^(Insert will do nothing unless changed to ReloadKeyBinding=Insert^).
        )
    ) else (
        echo [WARN] Folder not found: "%GTAV_DIR%"
    )
) else (
    echo [INFO] Skipped copying RLTelemetry.cs. Make sure it is inside ^<GTA V^>\scripts\.
)

echo.
echo Starting test_telemetry.py on 127.0.0.1:5556 (press Ctrl+C to stop)...
echo Make sure GTA V Story Mode is running (BattlEye disabled). Press Insert in-game to reload scripts.
echo.

where python >nul 2>&1
if %errorlevel%==0 (
    python "%~dp0test_telemetry.py"
    goto :done
)

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 "%~dp0test_telemetry.py"
    goto :done
)

echo [ERROR] Python was not found in PATH.

:done
echo.
pause
endlocal
