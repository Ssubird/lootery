"""FastAPI app entry (claude_方案 v7 §3).

Run:
    uvicorn webapp.server:app --host 127.0.0.1 --port 8765 --reload

Worker is NOT auto-started here unless ``WEBAPP_RUN_WORKER=1`` is set.
Default deployment: run ``python -m webapp.worker`` separately.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from webapp.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ROOT,
    RUN_WORKER_IN_SERVER,
    STATIC_DIR,
    TEMPLATES_DIR,
    ensure_runtime_dirs,
)
from webapp.routes import (
    api,
    analysis,
    bets,
    forward_rule_pipeline,
    model,
    multi_lottery,
    predictions,
    reconciliation,
    ssq,
    tasks,
)
from webapp.services import i18n, task_queue

log = logging.getLogger("webapp.server")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    ensure_runtime_dirs()
    if RUN_WORKER_IN_SERVER:
        log.warning(
            "WEBAPP_RUN_WORKER=1 — starting in-process worker thread. "
            "DO NOT use this with `uvicorn --reload` (pro §2)."
        )
        thread = threading.Thread(target=_inprocess_worker_loop, daemon=True)
        thread.start()
    yield


app = FastAPI(title="LotteryGPT Console", version="v8.2", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if (ROOT / "docs").exists():
    app.mount("/telemetry", StaticFiles(directory=str(ROOT / "docs"), html=True), name="telemetry")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app.include_router(analysis.router)
app.include_router(forward_rule_pipeline.router)
app.include_router(predictions.router)
app.include_router(bets.router)
app.include_router(model.router)
app.include_router(tasks.router)
app.include_router(api.router)
app.include_router(multi_lottery.router)
app.include_router(reconciliation.router)
app.include_router(ssq.router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/analysis", status_code=303)


@app.post("/api/telemetry/refresh")
def telemetry_refresh() -> dict[str, object]:
    """Run the pure-data OneMaster daily telemetry pipeline on demand from the local UI."""
    import subprocess
    import sys

    script = ROOT / "scripts" / "daily_telemetry_pipeline.py"
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=90)
    return {
        "ok": proc.returncode == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _inprocess_worker_loop() -> None:
    """Opt-in dev mode only. Production uses `python -m webapp.worker`."""
    from webapp.worker import loop_once

    while True:
        loop_once()
        time.sleep(5)


def main() -> None:
    import uvicorn

    uvicorn.run(
        "webapp.server:app",
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
