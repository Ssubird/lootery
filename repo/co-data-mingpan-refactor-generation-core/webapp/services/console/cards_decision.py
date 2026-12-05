"""Decision-side cards: three lines, last draw, live GBM/live forecast and daily hero
(改造计划 C1, split from console_overview).

Pure transforms over already-loaded report payloads — no file IO except
``last_draw_card`` reading the shared history file. The hero-selection predicates and
the three decision-card variants live here; ``production_router`` composes them and adds
the G6 guard.
"""
from __future__ import annotations

import json
from typing import Any

from webapp.config import HISTORY_PATH


# ---------- lines (mingpan / data / fusion + residual) ----------

def line_cards(daily: dict[str, Any]) -> list[dict[str, Any]]:
    cards = [_three_line_card(line) for line in daily.get("three_lines") or []]
    residual = _residual_line_card(daily)
    if residual is not None:
        cards.append(residual)
    return cards


def _three_line_card(line: dict[str, Any]) -> dict[str, Any]:
    calibration = line.get("calibration") or {}
    return {
        "key": line.get("key"),
        "label": line.get("label") or line.get("key"),
        "pool12": line.get("pool12") or [],
        "pick5": line.get("pick5") or [],
        "validation": _metric_slice(line.get("validation") or {}),
        "calibration": _metric_slice(calibration),
        "train_ece": calibration.get("train_ece"),
        "holdout_ece": calibration.get("holdout_ece"),
        "method": line.get("method"),
        "source": line.get("source"),
        "config": line.get("config"),
        "kind": "three_line",
    }


def _residual_line_card(daily: dict[str, Any]) -> dict[str, Any] | None:
    for entry in daily.get("experiment_lines") or []:
        if entry.get("source") != "residual_attention":
            continue
        ticket = entry.get("ticket") or {}
        metric = entry.get("pool12_metric") or {}
        return {
            "key": "residual",
            "label": "残差线",
            "pool12": ticket.get("pool12") or [],
            "pick5": ticket.get("pick5") or [],
            "validation": _metric_slice(metric),
            "calibration": {},
            "train_ece": None,
            "holdout_ece": None,
            "method": entry.get("source_note") or "residual_attention_ml",
            "source": "experiment_lines.residual_attention",
            "config": {
                "feature_shape": (entry.get("feature_matrix") or {}).get("feature_shape"),
                "period_count": (entry.get("feature_matrix") or {}).get("period_count"),
            },
            "kind": "residual",
        }
    return None


def _metric_slice(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": metrics.get("n"),
        "avg": metrics.get("avg"),
        "ge3": metrics.get("ge3"),
        "ge4": metrics.get("ge4"),
        "ge5": metrics.get("ge5"),
        "zero": metrics.get("zero"),
        "all_hit": metrics.get("all_hit"),
        "exact": metrics.get("exact") or {},
    }


# ---------- last opened draw (对照上期开奖) ----------

def last_draw_card(daily: dict[str, Any], main_ticket: list[int]) -> dict[str, Any]:
    """Return last settled period in history so dashboard can show
    上期开奖对照. History file is sorted descending by period (verified)."""
    if not HISTORY_PATH.exists():
        return {"exists": False, "reason": f"no history at {HISTORY_PATH}"}
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    if not rows:
        return {"exists": False, "reason": "history file empty"}
    latest = max(rows, key=lambda r: str(r.get("period") or ""))
    target_period = str((daily.get("target") or {}).get("period") or "")
    numbers = list(latest.get("numbers") or [])
    overlap = sorted(set(numbers) & set(main_ticket or []))
    return {
        "exists": True,
        "period": str(latest.get("period") or ""),
        "timestamp": latest.get("timestamp"),
        "numbers": numbers,
        "overlap_with_main": overlap,
        "overlap_count": len(overlap),
        "main_ticket": list(main_ticket or []),
        "target_period": target_period,
        "is_immediate_prev": _is_immediate_prev(str(latest.get("period") or ""), target_period),
    }


def _is_immediate_prev(prev_period: str, target_period: str) -> bool:
    try:
        return int(prev_period) + 1 == int(target_period)
    except (ValueError, TypeError):
        return False


# ---------- live forecast (target period 对齐) ----------

def live_forecast_card(live: dict[str, Any], daily: dict[str, Any]) -> dict[str, Any]:
    target_period = str((daily.get("target") or {}).get("period") or "")
    live_period = str(live.get("period") or "")
    aligned = bool(target_period) and target_period == live_period
    return {
        "exists": bool(live),
        "period": live_period,
        "target_period": target_period,
        "aligned_with_daily": aligned,
        "generated_at": live.get("generated_at"),
        "candidate_pool_size": live.get("candidate_pool_size") or 0,
        "lines_used": live.get("lines_used") or [],
        "top_k": live.get("top_k") or [],
        "main": live.get("main") or [],
        "exploration": live.get("exploration") or [],
        "methodology": live.get("methodology") or {},
    }


def live_forecast_is_current(live: dict[str, Any], daily: dict[str, Any]) -> bool:
    target_period = str((daily.get("target") or {}).get("period") or "")
    live_period = str(live.get("period") or "")
    return bool(target_period) and live_period == target_period


def live_gbm_is_current(decision: dict[str, Any], target_period: str) -> bool:
    return bool(target_period) and str(decision.get("target_period") or decision.get("period") or "") == target_period


def live_gbm_decision_card(decision: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    diagnostics = decision.get("diagnostics") or {}
    diagnostics_out = dict(diagnostics)
    diagnostics_out.setdefault("source", "live_gbm_forecast")
    if report:
        diagnostics_out.setdefault("candidate_pool_size", report.get("candidate_pool_size"))
        diagnostics_out.setdefault("live_gbm_training_seconds", report.get("training_seconds"))
        diagnostics_out.setdefault("live_gbm_training_periods", report.get("training_periods"))
    return {
        "period": decision.get("target_period") or decision.get("period"),
        "abstain": bool(decision.get("abstain")),
        "abstain_reason": decision.get("abstain_reason"),
        "main": decision.get("portfolio", {}).get("main") or decision.get("main") or {},
        "exploration": decision.get("portfolio", {}).get("exploration") or decision.get("exploration") or [],
        "diagnostics": diagnostics_out,
        "metrics": {},
        "calibration_state": None,
        "source": "live_gbm_forecast",
    }


def live_forecast_decision_card(live: dict[str, Any]) -> dict[str, Any]:
    main_rows = [row for row in live.get("main", []) if isinstance(row, dict)]
    exploration_rows = [row for row in live.get("exploration", []) if isinstance(row, dict)]
    main = _live_ticket_payload(main_rows[0]) if main_rows else {}
    exploration = [_live_ticket_payload(row) for row in [*main_rows[1:], *exploration_rows]]
    return {
        "period": live.get("period"),
        "abstain": False,
        "abstain_reason": None,
        "main": main,
        "exploration": exploration,
        "diagnostics": {
            "candidate_pool_size": live.get("candidate_pool_size"),
            "verifier_top1_score": main.get("verifier_score"),
            "verifier_score_distribution_median": None,
            "calibration_state": None,
            "portfolio_avg_shared_numbers": None,
            "source": "live_forecast_current",
        },
        "metrics": {},
        "calibration_state": None,
    }


def _live_ticket_payload(row: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "ticket": row.get("ticket") or [],
        "source_layer": row.get("source_layer") or "live_forecast",
        "rationale": row.get("rationale") or "current live forecast",
    }
    if row.get("score") is not None:
        payload["verifier_score"] = float(row["score"])
    return payload


# ---------- promoted production decision artifact ----------

def promoted_decision_card(report: dict[str, Any]) -> dict[str, Any]:
    decision = report.get("daily_decision") or {}
    diagnostics = decision.get("diagnostics") or {}
    return {
        "period": decision.get("period"),
        "abstain": bool(decision.get("abstain")),
        "abstain_reason": decision.get("abstain_reason"),
        "main": decision.get("main") or {},
        "exploration": decision.get("exploration") or [],
        "diagnostics": diagnostics,
        "metrics": report.get("metrics") or {},
        "calibration_state": report.get("stage37_calibration_state") or diagnostics.get("stage37_calibration_state"),
    }
