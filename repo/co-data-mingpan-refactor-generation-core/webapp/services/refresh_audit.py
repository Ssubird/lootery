"""Current refresh audit view model."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webapp.config import ROOT

REPORT_PATH = ROOT / "reports" / "daily_keno8" / "refresh_audit.json"


def build(path: Path = REPORT_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "state": "missing", "reason": "暂无刷新审计记录"}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"refresh audit must be an object: {path}")
    return {"exists": True, **payload}
