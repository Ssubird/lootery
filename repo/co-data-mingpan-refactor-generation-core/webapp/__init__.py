"""LotteryGPT Console — FastAPI webapp (claude_方案 v7).

Single-user web console: see predictions, log bets, trigger runs, view model health.
Worker is NOT started here; run `python -m webapp.worker` separately (pro §2).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure local src/ is preferred over any sibling editable install of co_data_mingpan.
_LOCAL_SRC = Path(__file__).resolve().parents[1] / "src"
_LOCAL_SRC_STR = str(_LOCAL_SRC)
if _LOCAL_SRC_STR not in sys.path:
    sys.path.insert(0, _LOCAL_SRC_STR)
