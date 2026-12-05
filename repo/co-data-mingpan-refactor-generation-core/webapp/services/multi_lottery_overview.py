"""View models backed only by the active multi-lottery refresh outputs."""

from __future__ import annotations

import json
from typing import Any

from webapp.config import ROOT

REPORT_PATH = ROOT / "reports" / "multi_lottery" / "multi_lottery_report.json"
FREQUENCY_COST_REPORT_PATH = (
    ROOT
    / "reports"
    / "experiments"
    / "multi_lottery_evidence"
    / "multi_lottery_frequency_cost.json"
)
PREDICTION_LOG = ROOT / "reports" / "multi_lottery" / "prediction_log.jsonl"
HISTORY_ROOT = ROOT / "data" / "raw" / "multi_lottery"
PREDICTION_LIMIT = 40
DETAIL_LIMIT = 10
LOTTERY_NAMES = {"ssq": "双色球", "3d": "福彩3D", "sh15x5": "15选5"}

# The set of games this build understands. Listed unconditionally so the page stays a
# usable navigation hub even before any report has been generated -- previously a missing
# report made the whole page render an empty shell with no lottery names at all.
LOTTERY_CATALOGUE: tuple[tuple[str, str], ...] = (
    ("ssq", "双色球"),
    ("3d", "福彩3D"),
    ("qlc", "七乐彩"),
    ("dlt", "超级大乐透"),
    ("pl3", "排列三"),
    ("pl5", "排列五"),
    ("sh15x5", "15选5"),
)
DETAIL_KEYS = {"ssq", "3d", "sh15x5"}


def build_multi_lottery_overview() -> dict[str, Any]:
    return {
        "report": _load_report(),
        "frequency_cost": _load_frequency_cost_report(),
        "predictions": _prediction_view(_prediction_rows()),
        "catalogue": [
            {"key": key, "name": name, "has_detail": key in DETAIL_KEYS}
            for key, name in LOTTERY_CATALOGUE
        ],
    }


def _load_frequency_cost_report() -> dict[str, Any]:
    if not FREQUENCY_COST_REPORT_PATH.exists():
        return {
            "exists": False,
            "report_path": str(FREQUENCY_COST_REPORT_PATH),
            "lotteries": [],
        }
    payload = json.loads(FREQUENCY_COST_REPORT_PATH.read_text(encoding="utf-8"))
    lotteries = [
        _shape_frequency_lottery(row) for row in payload.get("lotteries") or []
    ]
    return {
        "exists": True,
        "generated_at": payload.get("generated_at"),
        "windows": payload.get("windows") or [],
        "lotteries": lotteries,
        "decision": payload.get("decision") or "",
    }


def _shape_frequency_lottery(row: dict[str, Any]) -> dict[str, Any]:
    windows = row.get("windows") or {}
    frozen_metrics = row.get("frozen_plan_metrics") or {}
    selected_window = str(row.get("frozen_plan_window") or 300)
    selected_metrics = (
        frozen_metrics.get(selected_window) or frozen_metrics.get("300") or {}
    )
    three_hundred = windows.get("300") or {}
    configs = three_hundred.get("configs") or []
    high_frequency = next(
        (
            item
            for item in configs
            if item.get("play") == three_hundred.get("highest_frequency")
        ),
        {},
    )
    return {
        "lottery": row.get("lottery") or "",
        "lottery_name": row.get("lottery_name") or row.get("lottery") or "",
        "reference_plan": row.get("frozen_plan") or "",
        "reference_metrics": selected_metrics,
        "windows": frozen_metrics,
        "high_frequency": high_frequency,
        "frontier": three_hundred.get("pareto_frontier") or [],
        "null_gate": row.get("null_gate") or {},
    }


def build_lottery_detail(key: str) -> dict[str, Any]:
    report = _load_report()
    lottery = next(
        (row for row in report.get("lotteries", []) if row.get("key") == key), {}
    )
    predictions = [row for row in _prediction_rows() if row.get("lottery") == key]
    history = _history_rows(key)
    latest = history[-1] if history else {}
    return {
        "key": key,
        "name": lottery.get("lottery_name") or _lottery_name(predictions, key),
        "report": lottery,
        "latest_draw": latest,
        "predictions": _prediction_view(predictions[:DETAIL_LIMIT]),
    }


def _load_report() -> dict[str, Any]:
    if not REPORT_PATH.exists():
        return {"exists": False, "report_path": str(REPORT_PATH), "lotteries": []}
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {
        "exists": True,
        "generated_at": payload.get("generated_at"),
        "honest_disclosure": payload.get("honest_disclosure"),
        "lotteries": [_shape_lottery(row) for row in payload.get("lotteries") or []],
    }


def _shape_lottery(row: dict[str, Any]) -> dict[str, Any]:
    expected = row.get("random_ticket_ev") or {}
    ev_lines = (
        [f"random ROI {expected['expected_roi'] * 100:+.1f}%"]
        if "expected_roi" in expected
        else [
            f"{name} {value['expected_roi'] * 100:+.1f}%"
            for name, value in expected.items()
        ]
    )
    return {
        **row,
        "key": row.get("lottery"),
        "ev_lines": ev_lines,
        "configs": row.get("configs") or [],
    }


def _prediction_rows() -> list[dict[str, Any]]:
    if not PREDICTION_LOG.exists():
        return []
    rows = [
        json.loads(line)
        for line in PREDICTION_LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sorted(
        rows,
        key=lambda row: (str(row.get("target_period")), str(row.get("logged_at"))),
        reverse=True,
    )


def _prediction_view(rows: list[dict[str, Any]]) -> dict[str, Any]:
    selected = rows[:PREDICTION_LIMIT]
    settled = [row for row in selected if row.get("actual_main") is not None]
    return {
        "exists": bool(selected),
        "total": len(selected),
        "pending": len(selected) - len(settled),
        "settled": len(settled),
        "rows": selected,
    }


def _history_rows(key: str) -> list[dict[str, Any]]:
    path = HISTORY_ROOT / f"{key}_history.json"
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    return sorted(rows, key=lambda row: int(str(row.get("period") or 0)))


def _lottery_name(rows: list[dict[str, Any]], fallback: str) -> str:
    if rows:
        return str(rows[0].get("lottery_name") or LOTTERY_NAMES.get(fallback, fallback))
    return LOTTERY_NAMES.get(fallback, fallback)
