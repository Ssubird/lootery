@echo off
setlocal
title LotteryGPT Console
cd /d "%~dp0"

set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
set "DEPS_CHECK=import fastapi, uvicorn, jinja2, sklearn, numpy"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Project virtual environment is missing: %PYTHON_EXE%
  echo Run this once from PowerShell:
  echo     powershell -ExecutionPolicy Bypass -File scripts\setup_project_env.ps1
  pause
  exit /b 1
)

"%PYTHON_EXE%" -c "%DEPS_CHECK%" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Webapp dependencies are missing for the selected Python:
  "%PYTHON_EXE%" -c "import sys; print(sys.executable)"
  echo.
  echo Repair the project environment, then rerun:
  echo     powershell -ExecutionPolicy Bypass -File scripts\setup_project_env.ps1
  pause
  exit /b 1
)

REM 0) clean up any leftover from a previous session
"%PYTHON_EXE%" -m webapp.stop --quiet
if errorlevel 1 (
  echo [WARN] Previous-session cleanup reported an error. Continuing startup so the real server error is visible.
)

echo.
echo ============================================================
echo   LotteryGPT Console
echo   URL: http://127.0.0.1:8765/
echo   Python: %PYTHON_EXE%
echo.
echo   How to stop:
echo     1) Press Ctrl+C in this window  (recommended)
echo     2) Or double-click stop.bat
echo     3) Or just close the window (X) - next start auto-cleans
echo ============================================================
echo.

REM browser auto-opened by `python -m webapp.run` once the server is ready
"%PYTHON_EXE%" -m webapp.run
set "APP_EXIT=%ERRORLEVEL%"

REM 2) on exit, clean up worker / orphan
echo.
echo [CLEANUP] removing leftover worker ...
"%PYTHON_EXE%" -m webapp.stop --quiet

echo.
if not "%APP_EXIT%"=="0" (
  echo [ERROR] LotteryGPT Console exited with code %APP_EXIT%.
) else (
  echo [INFO] LotteryGPT Console has stopped.
)
echo.
echo This window is kept open so startup errors are visible.
pause

endlocal & exit /b %APP_EXIT%
