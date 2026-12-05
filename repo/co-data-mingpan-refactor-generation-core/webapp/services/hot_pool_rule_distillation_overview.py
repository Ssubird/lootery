"""View model for Stage154 hot-pool rule distillation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from webapp.config import ROOT

STAGE_DIR = ROOT / "experiments" / "stage154_hot_pool_rule_distillation"
RUN_SCRIPT = STAGE_DIR / "run.py"
REPORT_PATH = STAGE_DIR / "hot_pool_rule_distillation.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"
TOP_RULE_LIMIT = 8
FIRED_RULE_LIMIT = 8
FEATURE_ORDER = (
    ("union_size", "union 宽度"),
    ("intersection_size", "融合残差交集"),
    ("union_prev_overlap", "上期重叠"),
    ("fusion_prev_overlap", "融合上期重叠"),
    ("residual_prev_overlap", "残差上期重叠"),
    ("prev_repeat", "上期连重"),
    ("line_jaccard", "线间 Jaccard"),
    ("low_in_union", "union 低号数"),
    ("prev_low_count", "上期低号数"),
)


def build() -> dict[str, Any]:
    if not REPORT_PATH.exists():
        return {
            "exists": False,
            "report_path": _relative(REPORT_PATH),
            "run_script": _relative(RUN_SCRIPT),
        }
    payload = _load_report()
    current = payload.get("current") or {}
    return {
        "exists": True,
        "report_path": _relative(REPORT_PATH),
        "summary_path": _relative(SUMMARY_PATH) if SUMMARY_PATH.exists() else "",
        "run_script": _relative(RUN_SCRIPT),
        "updated_at": _mtime(REPORT_PATH),
        "periods": payload.get("periods") or [],
        "selector_audit": _selector_rows(payload.get("selector_audit")),
        "top_rules": _rule_rows(payload.get("top_rule_cards"), TOP_RULE_LIMIT),
        "walk_forward": payload.get("walk_forward") or {},
        "target": current.get("target") or "",
        "latest_settled": current.get("latest_settled") or "",
        "chosen_rule": current.get("chosen_rule") or {},
        "fired_rules": _rule_rows(current.get("fired_rules"), FIRED_RULE_LIMIT),
        "features": _feature_rows(current.get("features")),
        "pool12": _ticket_view(current.get("pool12")),
    }


def _load_report() -> dict[str, Any]:
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _selector_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    rows = []
    for name, summary in payload.items():
        if isinstance(summary, dict):
            row = dict(summary)
            row["name"] = str(name)
            rows.append(row)
    return rows


def _rule_rows(payload: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    return [row for row in payload[:limit] if isinstance(row, dict)]


def _feature_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    return [
        {"key": key, "label": label, "value": payload.get(key)}
        for key, label in FEATURE_ORDER
        if key in payload
    ]


def _ticket_view(numbers: Any) -> dict[str, Any]:
    values = _number_strings(numbers)
    return {"numbers": _number_cells(values), "copy_text": " ".join(values), "size": len(values)}


def _number_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [f"{int(value):02d}" for value in values]


def _number_cells(numbers: list[str]) -> list[dict[str, Any]]:
    return [{"value": number, "hit": False} for number in numbers]
