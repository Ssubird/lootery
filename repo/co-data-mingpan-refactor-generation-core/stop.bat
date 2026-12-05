@echo off
title Stop LotteryGPT Console
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found. Install Python 3.11+ first.
  pause
  exit /b 1
)

python -m webapp.stop
echo.
echo Closing in 3s ...
timeout /t 3 /nobreak >nul
exit /b 0
