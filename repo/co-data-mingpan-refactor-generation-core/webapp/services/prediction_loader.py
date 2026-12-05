"""Read currently promoted daily decision via artifact registry (pro §1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan import registry

from webapp.config import RUNS_DIR
from webapp.services import report_paths

DAILY_REPORT = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
LIVE_FORECAST = ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json"
DAILY_FORECAST_DECISION = report_paths.LIVE_FORECAST_DIR / "daily_forecast.json"


def load_latest_daily_decision() -> dict[str, Any]:
    """Return the decision aligned with the open target period, or empty dict.

    改造计划 bug③: prefer the period-aligned live GBM forecast, then the period-aligned
    live forecast, ONLY THEN the registry-promoted artifact. The registry promotion is
    a manual gate (G3) that lags the open period (e.g. stuck at an old 2026128), so it
    must be the last resort — never the silent default that passes an old period off as
    today's recommendation (G8).
    """
    live_gbm = _current_live_gbm_decision()
    if live_gbm is not None:
        return live_gbm
    live = _current_live_forecast_decision()
    if live is not None:
        return live
    artifact = registry.get_promoted("daily_decision")
    if artifact is None:
        return {}
    path_str = artifact.paths.get("daily_decision")
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def latest_artifact_summary() -> dict[str, Any]:
    """Return summary info for dashboard health card."""
    live_gbm = _current_live_gbm_decision()
    if live_gbm is not None:
        diag = live_gbm.get("diagnostics") or {}
        return {
            "artifact_id": "live_gbm_forecast",
            "stage": "live_gbm_forecast",
            "channel": "daily_decision",
            "promotion_status": "runtime_current",
            "target_period": live_gbm.get("period"),
            "metrics": {"candidate_pool_size": diag.get("candidate_pool_size")},
            "commit_sha": None,
            "note": "current live GBM forecast aligned with daily target",
        }
    live = _current_live_forecast_decision()
    if live is not None:
        return {
            "artifact_id": "daily_keno8/keno8_live_forecast",
            "stage": "live_forecast",
            "channel": "daily_decision",
            "promotion_status": "runtime_current",
            "target_period": live.get("period"),
            "metrics": {"candidate_pool_size": live.get("diagnostics", {}).get("candidate_pool_size")},
            "commit_sha": None,
            "note": "current live forecast aligned with daily target",
        }
    artifact = registry.get_promoted("daily_decision")
    if artifact is None:
        return {"artifact_id": None}
    return {
        "artifact_id": artifact.artifact_id,
        "stage": artifact.stage,
        "channel": artifact.channel,
        "promotion_status": artifact.promotion_status,
        "target_period": artifact.target_period,
        "metrics": dict(artifact.metrics),
        "commit_sha": artifact.commit_sha,
        "note": artifact.note,
    }


def load_run_decision(task_id: str) -> dict[str, Any] | None:
    """Read a webapp-triggered predict run's daily_decision."""
    run_dir = RUNS_DIR / task_id
    candidate = run_dir / "daily_forecast.json"
    if candidate.exists():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return None


def _current_live_forecast_decision() -> dict[str, Any] | None:
    if not LIVE_FORECAST.exists() or not DAILY_REPORT.exists():
        return None
    live = _read_json(LIVE_FORECAST)
    daily = _read_json(DAILY_REPORT)
    target_period = str((daily.get("target") or {}).get("period") or "")
    live_period = str(live.get("period") or "")
    if not target_period or live_period != target_period:
        return None
    return _live_forecast_to_decision(live)


def _current_live_gbm_decision() -> dict[str, Any] | None:
    if not DAILY_FORECAST_DECISION.exists() or not DAILY_REPORT.exists():
        return None
    decision = _read_json(DAILY_FORECAST_DECISION)
    daily = _read_json(DAILY_REPORT)
    target_period = str((daily.get("target") or {}).get("period") or "")
    decision_period = str(decision.get("period") or "")
    if not target_period or decision_period != target_period:
        return None
    return decision


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def _live_forecast_to_decision(live: Mapping[str, Any]) -> dict[str, Any]:
    main_rows = [row for row in live.get("main", []) if isinstance(row, Mapping)]
    exploration_rows = [row for row in live.get("exploration", []) if isinstance(row, Mapping)]
    main = _ticket_payload(main_rows[0]) if main_rows else None
    exploration = [_ticket_payload(row) for row in [*main_rows[1:], *exploration_rows]]
    return {
        "schema_version": "1.0",
        "period": str(live.get("period") or ""),
        "decision_time": live.get("generated_at"),
        "abstain": False,
        "abstain_reason": None,
        "main": main,
        "exploration": exploration,
        "diagnostics": {
            "candidate_pool_size": live.get("candidate_pool_size"),
            "portfolio_avg_shared_numbers": None,
            "stage37_calibration_state": None,
            "verifier_score_distribution_median": None,
            "verifier_top1_score": main.get("verifier_score") if main else None,
            "source": "live_forecast_current",
        },
    }


def _ticket_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    score = row.get("score")
    payload = {
        "ticket": [int(number) for number in row.get("ticket", [])],
        "source_layer": str(row.get("source_layer") or "live_forecast"),
        "rationale": str(row.get("rationale") or "current live forecast"),
    }
    if score is not None:
        payload["verifier_score"] = float(score)
    return payload
