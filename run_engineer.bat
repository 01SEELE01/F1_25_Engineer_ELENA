@echo off
setlocal
title F1 25 Pit-Wall v0.2.4 (Early Beta) - Elena + Marco
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :check_deps

set "PY_CMD="
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :create_venv

py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto :create_venv

echo.
echo ========================================================================
echo  Python 3.11+ was not found on this PC.
echo  Download Python 3.11+ from: https://www.python.org/downloads/
echo  IMPORTANT: Check "Add python.exe to PATH" during installation!
echo ========================================================================
echo.
if not "%NO_PAUSE%"=="1" pause
exit /b 1

:create_venv
echo Creating Python virtual environment using %PY_CMD%...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo Failed to create .venv. Make sure Python 3.11+ is installed cleanly.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)
echo Installing lightweight dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)
goto :launch_app

:check_deps
".venv\Scripts\python.exe" -c "import mss, PIL" >nul 2>&1
if errorlevel 1 (
    echo Syncing newly added lightweight dependencies: mss and Pillow...
    ".venv\Scripts\pip.exe" install -r requirements.txt
)

:launch_app
echo.
echo Starting F1 25 Pit-Wall Control Window v0.2.4 (Early Beta) - Elena and Marco...
echo Flags: --headless, --test, --udp-test, --factory, --rollback, --learn, --debrief "..."
echo.
".venv\Scripts\python.exe" main.py %*
set EXIT_CODE=%ERRORLEVEL%
if not "%NO_PAUSE%"=="1" pause
exit /b %EXIT_CODE%
