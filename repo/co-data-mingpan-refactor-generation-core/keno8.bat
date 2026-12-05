@echo off
setlocal EnableExtensions
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Project virtual environment is missing: %PYTHON_EXE%
  echo Run: powershell -ExecutionPolicy Bypass -File scripts\setup_project_env.ps1
  exit /b 1
)

if "%~1"=="" goto help
if /I "%~1"=="help" goto help
if "%~1"=="--help" goto help
if "%~1"=="-h" goto help

set CMD=%~1
shift /1
set REST=

:collect_args
if "%~1"=="" goto run_command
set REST=%REST% %1
shift /1
goto collect_args

:run_command
"%PYTHON_EXE%" -m co_data_mingpan.cli %CMD% --game keno8 %REST%
exit /b %ERRORLEVEL%

:help
echo co-data-mingpan Keno8 unified entry
echo.
echo Usage:
echo   keno8.bat integrated [--import-legacy] [--skip-charts]
echo   keno8.bat daily
echo   keno8.bat backtest [--window 40]
echo   keno8.bat doctor
echo   keno8.bat import-legacy [--dry-run]
echo   keno8.bat merge
echo   keno8.bat update-history
echo   keno8.bat charts --mode validate^|next^|full [--limit N]
echo.
echo Examples:
echo   keno8.bat integrated --skip-charts
echo   keno8.bat daily
echo   keno8.bat backtest --window 40
exit /b 0
