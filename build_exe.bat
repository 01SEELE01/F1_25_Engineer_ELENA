@echo off
setlocal
title Build Elena_PitWall.exe v0.2.5 (Early Beta)
cd /d "%~dp0"

set "ZIP_NAME=F1_25_Engineer_ELENA_v0.2.5_Windows.zip"
set "DIST_DIR=dist\Elena_PitWall"
set "TMP_WORK=%TEMP%\elena_pyi_build"
set "TMP_DIST=%TEMP%\elena_pyi_dist"
set "TMP_BUNDLE=%TMP_DIST%\Elena_PitWall"

if exist ".build_venv\Scripts\python.exe" goto :install_deps

set "PY_CMD="
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :create_build_venv

py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto :create_build_venv

echo.
echo ERROR: Python 3.11+ was not found on this PC.
echo Download Python 3.11+ from https://www.python.org/downloads/ and check "Add python.exe to PATH".
echo.
if not "%NO_PAUSE%"=="1" pause
exit /b 1

:create_build_venv
echo [1/5] Creating isolated .build_venv using %PY_CMD%...
%PY_CMD% -m venv .build_venv
if errorlevel 1 (
    echo Failed to create .build_venv.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

:install_deps
echo [2/5] Verifying runtime dependencies + PyInstaller in .build_venv...
".build_venv\Scripts\pip.exe" install -q -r requirements.txt pyinstaller
if errorlevel 1 (
    echo Dependency installation failed.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

echo [3/5] Cleaning previous build artifacts and running PyInstaller (temp staging avoids OneDrive locks)...
if exist "%TMP_WORK%" rmdir /s /q "%TMP_WORK%"
if exist "%TMP_DIST%" rmdir /s /q "%TMP_DIST%"
if exist "build" rmdir /s /q "build"
if exist "%DIST_DIR%" rmdir /s /q "%DIST_DIR%"
if exist "%ZIP_NAME%" del /f /q "%ZIP_NAME%"

".build_venv\Scripts\pyinstaller.exe" ^
    --noconfirm --clean --onedir --noconsole ^
    --name Elena_PitWall ^
    --workpath "%TMP_WORK%" ^
    --distpath "%TMP_DIST%" ^
    --collect-all sounddevice ^
    --collect-all _sounddevice_data ^
    --collect-all pynput ^
    --collect-all mss ^
    --collect-all google.genai ^
    --collect-all certifi ^
    --hidden-import sounddevice ^
    --hidden-import _sounddevice_data ^
    --hidden-import pynput.keyboard._win32 ^
    --hidden-import pynput.mouse._win32 ^
    --hidden-import mss ^
    --hidden-import mss.windows ^
    --hidden-import PIL ^
    --hidden-import PIL.Image ^
    --hidden-import google.genai ^
    --hidden-import numpy ^
    --hidden-import httpx ^
    --hidden-import dotenv ^
    main.py
if errorlevel 1 (
    echo PyInstaller build failed.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

echo [4/5] Copying clean .env.example, persona.md, and optional assets next to Elena_PitWall.exe...
copy /y ".env.example" "%TMP_BUNDLE%\.env.example" >nul
copy /y "persona.md" "%TMP_BUNDLE%\persona.md" >nul
if exist "assets" (
    xcopy /e /i /y "assets" "%TMP_BUNDLE%\assets" >nul
)

REM Explicit safety check: ensure zero personal files or secrets exist inside the bundle
for %%F in (".env" "persona.proposed.md" "driver_memory.json" "track_pbs.json" "factory_queue.json" "ui_state.json") do (
    if exist "%TMP_BUNDLE%\%%~F" (
        echo ERROR: Personal file %%~F found in %TMP_BUNDLE%! Aborting package.
        if not "%NO_PAUSE%"=="1" pause
        exit /b 1
    )
)
if exist "%TMP_BUNDLE%\logs" (
    echo ERROR: logs\ directory found in %TMP_BUNDLE%! Aborting package.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

echo [5/5] Creating %ZIP_NAME% and staging %DIST_DIR%...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Compress-Archive -Path '%TMP_BUNDLE%\*' -DestinationPath '%ZIP_NAME%' -Force"
if errorlevel 1 (
    echo Compress-Archive failed.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

xcopy /e /i /y /q "%TMP_BUNDLE%" "%DIST_DIR%" >nul
if exist "%TMP_WORK%" rmdir /s /q "%TMP_WORK%"
if exist "%TMP_DIST%" rmdir /s /q "%TMP_DIST%"

echo.
echo ========================================================================
echo  BUILD COMPLETE: %ZIP_NAME%
echo  Bundle folder : %DIST_DIR%\Elena_PitWall.exe
echo ========================================================================
echo.
if not "%NO_PAUSE%"=="1" pause
exit /b 0
