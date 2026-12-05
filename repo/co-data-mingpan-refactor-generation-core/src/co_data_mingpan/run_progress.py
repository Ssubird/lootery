"""Write ``progress.json`` into a task's output dir (改造计划 A2).

The webapp worker-status strip reads this file to show "第 N/total 步 · <label>"
while a long script runs. Single writer here; the webapp only reads. Honest by
construction — it records the step actually entered, never a fabricated percentage
(诚实红线 G8：不伪造进度).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

PROGRESS_FILENAME = "progress.json"


def write_progress(
    output_dir: Path,
    *,
    step: int,
    total: int,
    label: str,
    phase: str = "running",
) -> None:
    """Overwrite ``<output_dir>/progress.json`` with the current step.

    ``step`` is 1-based (the step about to run / just finished); ``total`` is the
    step count; ``phase`` ∈ {``running``, ``done``, ``failed``}.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "total": int(total),
        "label": label,
        "phase": phase,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / PROGRESS_FILENAME).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
