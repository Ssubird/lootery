@echo off
chcp 65001 >nul
title OneMaster 遥测控制台
set "REPO=D:\lootery\repo\co-data-mingpan-refactor-generation-core"
set "PY=D:\lootery\work\.venv\Scripts\python.exe"
set "URL=http://127.0.0.1:8765/telemetry/"

echo [1/2] 正在检查本地服务状态...
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8765/telemetry/' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel% neq 0 (
    echo [2/2] 正在后台启动 OneMaster 本地遥测服务...
    start "OneMasterServer" /min cmd /c "cd /d %REPO% && %PY% -m uvicorn webapp.server:app --host 127.0.0.1 --port 8765"
    timeout /t 2 /nobreak >nul
) else (
    echo [2/2] 本地服务已在运行，直接打开控制台...
)

start "" "%URL%"
exit /b 0
