"""Refresh input/output fingerprints and explicit no-op diagnostics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HASH_CHUNK_SIZE = 1024 * 1024


def snapshot(root: Path) -> dict[str, Any]:
    history_path = root / "data" / "raw" / "keno8_history.json"
    predict_path = root / "data" / "predict" / "keno8_predict_data.json"
    next_chart_path = root / "data" / "predict" / "keno8_next_chart.json"
    daily_path = root / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
    heuristic_path = root / "reports" / "daily_keno8" / "keno8_live_forecast.json"
    daily_forecast_path = root / "reports" / "experiments" / "live_forecast" / "daily_forecast.json"
    gbm_path = root / "reports" / "experiments" / "live_forecast" / "live_forecast.json"
    pointer_dir = root / "reports" / "experiments" / "pointers"
    model_path = root / "models" / "verifier" / "verifier_gbm.joblib"
    artifacts = {
        "daily_report": _artifact(daily_path),
        "heuristic_forecast": _artifact(heuristic_path),
        "daily_forecast": _artifact(daily_forecast_path),
        "live_gbm_forecast": _artifact(gbm_path),
        "next_chart": _artifact(next_chart_path),
    }
    target_period = _first_period(
        artifacts["live_gbm_forecast"],
        artifacts["daily_forecast"],
        artifacts["heuristic_forecast"],
        artifacts["daily_report"],
    )
    artifacts["kill_source"] = _artifact(
        root / "reports" / "archive" / target_period / "live_forecast.json"
    )
    predict_data = {
        "sha256": _sha256(predict_path),
        "settled_max_period": _settled_max_period(predict_path),
        "pending_target_period": _predict_target_period(predict_path),
    }
    latest_settled_period = _history_max_period(history_path)
    return {
        "history": {
            "sha256": _sha256(history_path),
            "max_period": latest_settled_period,
        },
        "predict_data": predict_data,
        "inputs": {
            "base_events": _pointer_signature(pointer_dir / "base_events.json"),
            "residual_memory": _pointer_signature(pointer_dir / "residual_memory.json"),
            "policy_rows": _pointer_signature(pointer_dir / "policy_rows.json"),
            "verifier_model": _sha256(model_path),
        },
        "expected_target_period": _predict_target_period(predict_path),
        "latest_settled_period": latest_settled_period,
        "expected_next_period": _next_period(latest_settled_period),
        "target_period": target_period,
        "decision_ticket": _decision_ticket(artifacts["live_gbm_forecast"], artifacts["daily_forecast"]),
        "artifacts": artifacts,
    }


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_history = before.get("history") or {}
    after_history = after.get("history") or {}
    input_changed = (
        before_history.get("sha256") != after_history.get("sha256")
        or before.get("target_period") != after.get("target_period")
        or before.get("expected_target_period") != after.get("expected_target_period")
        or before.get("latest_settled_period") != after.get("latest_settled_period")
        or before.get("expected_next_period") != after.get("expected_next_period")
        or before.get("predict_data") != after.get("predict_data")
        or before.get("inputs") != after.get("inputs")
    )
    before_artifacts = before.get("artifacts") or {}
    after_artifacts = after.get("artifacts") or {}
    artifact_names = sorted(set(before_artifacts) | set(after_artifacts))
    changed_artifacts = [
        name
        for name in artifact_names
        if (before_artifacts.get(name) or {}).get("sha256")
        != (after_artifacts.get(name) or {}).get("sha256")
    ]
    artifact_changed = bool(changed_artifacts)
    number_changed = before.get("decision_ticket") != after.get("decision_ticket")
    after_target = str(after.get("target_period") or "")
    expected_target = str(after.get("expected_target_period") or "")
    expected_next = str(after.get("expected_next_period") or "")
    target_aligned = bool(after_target and expected_target == after_target)
    next_period_aligned = not expected_next or expected_target == expected_next
    artifact_targets_aligned = bool(after_artifacts) and all(
        bool((payload or {}).get("exists"))
        and str((payload or {}).get("target_period") or "") == after_target
        for payload in after_artifacts.values()
    )
    if not target_aligned or not next_period_aligned or not artifact_targets_aligned:
        state = "stale"
        reason = "目标期或刷新产物期次不一致，拒绝把旧号码标记为已更新"
    elif not before_artifacts or not before.get("target_period"):
        state = "updated"
        reason = "首次记录刷新产物"
    elif input_changed and not artifact_changed:
        state = "stale"
        reason = "输入或目标期已变化，但刷新产物指纹没有变化"
    elif input_changed and number_changed:
        state = "updated"
        reason = "输入已变化，方案号码已更新"
    elif input_changed:
        state = "same_numbers_new_input"
        reason = "输入已变化，模型重新计算但方案号码恰好保持不变"
    elif artifact_changed and number_changed:
        state = "recomputed"
        reason = "输入未变化，但刷新产生了新的方案版本"
    elif artifact_changed:
        state = "recomputed_same_numbers"
        reason = "输入未变化，确定性模型重新计算后号码保持不变"
    else:
        state = "unchanged_inputs"
        reason = "输入、目标期和方案产物均未变化"
    return {
        "state": state,
        "reason": reason,
        "input_changed": input_changed,
        "artifact_changed": artifact_changed,
        "number_changed": number_changed,
        "changed_artifacts": changed_artifacts,
        "before_target_period": before.get("target_period") or "",
        "target_period": after_target,
        "expected_target_period": expected_target,
        "latest_settled_period": after.get("latest_settled_period") or "",
        "expected_next_period": expected_next,
        "target_aligned": target_aligned,
        "next_period_aligned": next_period_aligned,
        "artifact_targets_aligned": artifact_targets_aligned,
        "decision_before": before.get("decision_ticket") or [],
        "decision_after": after.get("decision_ticket") or [],
    }


def _artifact(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    return {
        "path": str(path),
        "exists": path.is_file(),
        "sha256": _sha256(path),
        "target_period": _payload_period(payload),
        "generated_at": _payload_value(payload, "generated_at", "decision_time"),
        "generation_id": _payload_value(payload, "generation_id"),
        "ticket": _ticket_from_payload(payload),
    }


def _decision_ticket(*payloads: dict[str, Any]) -> list[int]:
    for payload in payloads:
        ticket = payload.get("ticket") or _ticket_from_payload(payload)
        if ticket:
            return [int(value) for value in ticket]
    return []


def _ticket_from_payload(payload: dict[str, Any]) -> list[int]:
    portfolio = payload.get("portfolio") or {}
    rows = portfolio.get("main") or payload.get("main") or []
    if isinstance(rows, dict):
        rows = [rows]
    if not rows or not isinstance(rows[0], dict):
        return []
    return [int(value) for value in rows[0].get("ticket") or []]


def _first_period(*artifacts: dict[str, Any]) -> str:
    for artifact in artifacts:
        value = str(artifact.get("target_period") or "")
        if value:
            return value
    return ""


def _payload_period(payload: dict[str, Any]) -> str:
    target = payload.get("target")
    if isinstance(target, dict) and target.get("period"):
        return str(target["period"])
    return str(payload.get("target_period") or payload.get("period") or "")


def _payload_value(payload: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    return ""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return payload if isinstance(payload, dict) else {}


def _history_max_period(path: Path) -> str:
    if not path.is_file():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    periods = [
        str(row.get("period") or "")
        for row in payload
        if isinstance(row, dict) and row.get("period")
    ]
    return max(periods, key=int) if periods else ""


def _settled_max_period(path: Path) -> str:
    if not path.is_file():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    periods = [
        str(row.get("period") or "")
        for row in payload
        if isinstance(row, dict) and row.get("period") and row.get("numbers")
    ]
    return max(periods, key=int) if periods else ""


def _sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pointer_signature(path: Path) -> dict[str, str]:
    payload = _read_json(path)
    return {
        "content_sha": str(payload.get("content_sha") or ""),
        "trained_through": str(payload.get("trained_through") or ""),
    }


def _predict_target_period(path: Path) -> str:
    if not path.is_file():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    pending = [
        str(row.get("period") or "")
        for row in payload
        if isinstance(row, dict) and row.get("period") and not row.get("numbers")
    ]
    return max(pending, key=int) if pending else ""


def _next_period(period: str) -> str:
    if not period or not period.isdigit():
        return ""
    return str(int(period) + 1)
