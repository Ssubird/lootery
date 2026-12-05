@echo off
setlocal
set "PY=D:\lootery\work\.venv\Scripts\python.exe"
set "SCRIPT=D:\lootery\repo\co-data-mingpan-refactor-generation-core\scripts\open_telemetry_console.py"
if not exist "%PY%" (
    echo [ERROR] Python venv not found: %PY%
    pause
    exit /b 1
)
"%PY%" "%SCRIPT%" %*
if errorlevel 1 (
    echo [ERROR] Failed to launch OneMaster Telemetry Console.
    pause
    exit /b 1
)
exit /b 0
