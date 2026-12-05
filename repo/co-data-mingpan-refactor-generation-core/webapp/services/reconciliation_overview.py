"""Reconciliation report loader for the dashboard.

Reads the most recent ``reports/archive/<period>/reconciliation.json`` so the
webapp can show "上一期开奖对账" alongside today's prediction.

The reconciliation file is produced by ``scripts/run_reconciliation.py`` —
either manually via the dashboard button or auto-triggered after
``data_update`` / ``full_refresh`` / ``predict`` tasks complete (see
``webapp/worker.py``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webapp.config import ROOT

ARCHIVE_DIR = ROOT / "reports" / "archive"
LOG_PATH = ROOT / "reports" / "reconciliation_log.jsonl"


def latest_reconciliation() -> dict[str, Any] | None:
    """Return the most recent period's reconciliation payload, or None if absent."""
    if not ARCHIVE_DIR.exists():
        return None
    periods = sorted(
        (p for p in ARCHIVE_DIR.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
        reverse=True,
    )
    for period_dir in periods:
        path = period_dir / "reconciliation.json"
        if path.exists():
            try:
                return _normalize_payload(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
    return None


def history_log(limit: int = 30) -> list[dict[str, Any]]:
    """Return the most recent ``limit`` reconciliation log lines, newest first."""
    if not LOG_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    with LOG_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(_normalize_log_row(json.loads(line)))
            except json.JSONDecodeError:
                continue
    rows.sort(key=lambda row: str(row.get("period", "")), reverse=True)
    return rows[:limit]


def dashboard_summary() -> dict[str, Any] | None:
    """Compact summary for dashboard cards: unified best, live GBM best, user net."""
    payload = latest_reconciliation()
    if not payload:
        return None
    artifacts = payload.get("prediction_artifacts") or {}
    live_gbm = payload.get("live_gbm_forecast") or {}
    main_rows = live_gbm.get("main") or [] if live_gbm.get("available") else []
    best_main = max(main_rows, key=lambda row: row.get("hits", 0), default=None) if main_rows else None
    stage57 = payload.get("stage57") or {}
    recs = stage57.get("recommendations") or [] if stage57.get("available") else []
    best_stage57 = max(recs, key=lambda row: row.get("actual_net_rmb", 0), default=None) if recs else None
    user = payload.get("user_purchases") or {}
    fusion = payload.get("fusion_lines") or {}
    # 四线命中:原样列出每条线的 pick5/pool12 命中,NOT ranked by hits — 挑"最准的线"
    # 是 small-sample 错觉,踩 G1/G5。仅留痕供用户自己核对。
    fusion_lines = (
        [
            {
                "line": row.get("line"),
                "pick5_hits": row.get("pick5_hits"),
                "pool12_hits": row.get("pool12_hits"),
            }
            for row in (fusion.get("lines") or [])
        ]
        if fusion.get("available")
        else None
    )
    return {
        "period": payload.get("period"),
        "generated_at": payload.get("generated_at"),
        "actual_numbers": payload.get("actual_numbers", []),
        "prediction_best": _compact_prediction_row(artifacts.get("best") or {}),
        "prediction_row_count": artifacts.get("row_count"),
        "prediction_ge4_count": artifacts.get("ge4_count"),
        "fusion_lines": fusion_lines,
        "live_gbm_best": (
            {
                "ticket": best_main.get("ticket"),
                "hits": best_main.get("hits"),
                "source_layer": best_main.get("source_layer"),
            }
            if best_main
            else None
        ),
        "stage57_best": (
            {
                "label": best_stage57.get("label"),
                "play": best_stage57.get("play"),
                "mode": best_stage57.get("mode"),
                "stake_rmb": best_stage57.get("stake_rmb"),
                "actual_payout_rmb": best_stage57.get("actual_payout_rmb"),
                "actual_net_rmb": best_stage57.get("actual_net_rmb"),
                "actual_roi": best_stage57.get("actual_roi"),
            }
            if best_stage57
            else None
        ),
        "user": (
            {
                "ticket_count": len(user.get("tickets") or []),
                "total_stake": user.get("total_stake"),
                "total_payout": user.get("total_payout"),
                "total_net": user.get("total_net"),
                "roi": user.get("roi"),
            }
            if user.get("available")
            else None
        ),
    }


def _compact_prediction_row(row: dict[str, Any]) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "ticket": row.get("ticket"),
        "hits": row.get("hits"),
        "size": row.get("size"),
        "source": row.get("source"),
        "bucket": row.get("bucket"),
        "label": row.get("label"),
        "hit_numbers": row.get("hit_numbers") or [],
    }


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if "live_gbm_forecast" in payload or "stage52" not in payload:
        return payload
    return {
        **payload,
        "live_gbm_forecast": payload["stage52"],
        "legacy_schema": "reconciliation_stage52_v0",
    }


def _normalize_log_row(row: dict[str, Any]) -> dict[str, Any]:
    if "live_gbm_main_max_hits" in row or "stage52_main_max_hits" not in row:
        return row
    return {
        **row,
        "live_gbm_main_max_hits": row["stage52_main_max_hits"],
        "legacy_schema": "reconciliation_log_stage52_v0",
    }
