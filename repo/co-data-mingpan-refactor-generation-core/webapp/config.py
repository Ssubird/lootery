"""Webapp configuration constants (claude_方案 v7 §3)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Runtime data lives outside git (see .gitignore)
RUNTIME_DIR = ROOT / "data" / "runtime"
PREDICTIONS_LOG = RUNTIME_DIR / "predictions.jsonl"
USER_BETS_LOG = RUNTIME_DIR / "user_bets.jsonl"
MODEL_STATE = RUNTIME_DIR / "model_state.json"
USER_PREFS = RUNTIME_DIR / "user_prefs.json"
TASK_QUEUE_DIR = RUNTIME_DIR / "task_queue"
RUNS_DIR = RUNTIME_DIR / "runs"
WORKER_HEARTBEAT = RUNTIME_DIR / "worker_heartbeat.json"
SERVER_PID = RUNTIME_DIR / "server.pid"
WORKER_PID = RUNTIME_DIR / "worker.pid"

# Existing reports + raw data
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
EXPERIMENTS_DIR = ROOT / "reports" / "experiments"

# Server defaults
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# Bet enrichment: user requested 30 periods of join history
BET_OUTCOME_JOIN_PERIODS = 30

# Background worker is opt-in (pro §2)
RUN_WORKER_IN_SERVER = os.environ.get("WEBAPP_RUN_WORKER") == "1"

# Templates and static
TEMPLATES_DIR = ROOT / "webapp" / "templates"
STATIC_DIR = ROOT / "webapp" / "static"


def ensure_runtime_dirs() -> None:
    """Idempotent setup."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for state in ("pending", "running", "done"):
        (TASK_QUEUE_DIR / state).mkdir(parents=True, exist_ok=True)
    # Touch log files
    for path in (PREDICTIONS_LOG, USER_BETS_LOG):
        path.touch(exist_ok=True)
