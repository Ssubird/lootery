@echo off
setlocal EnableExtensions
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
cd /d "%~dp0"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Project virtual environment is missing: %PYTHON_EXE%
  echo Run: powershell -ExecutionPolicy Bypass -File scripts\setup_project_env.ps1
  exit /b 1
)

echo ============================================================
echo co-data-mingpan focused Keno8 pipeline
echo Default: charts + merge + daily + residual + source backtest
echo Use --import-legacy to refresh local inputs from the configured old repos.
echo ============================================================
echo.

"%PYTHON_EXE%" scripts\run_integrated_keno8.py %*
exit /b %ERRORLEVEL%
