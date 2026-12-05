"""View model for repeat/offset dual-channel rule reports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from webapp.config import ROOT

STAGE162_DIR = ROOT / "experiments" / "stage162_repeat_offset_dual_channel"
STAGE163_DIR = ROOT / "experiments" / "stage163_dual_channel_sensitivity"
STAGE164_DIR = ROOT / "experiments" / "stage164_rolling_param_consensus"
STAGE165_DIR = ROOT / "experiments" / "stage165_neighbor_chase_recovery_gate"
STAGE166_DIR = ROOT / "experiments" / "stage166_neighbor_offset_sixcode_sweep"
STAGE162_REPORT = STAGE162_DIR / "repeat_offset_dual_channel.json"
STAGE163_REPORT = STAGE163_DIR / "dual_channel_sensitivity.json"
STAGE164_REPORT = STAGE164_DIR / "rolling_param_consensus.json"
STAGE165_REPORT = STAGE165_DIR / "neighbor_chase_recovery_gate.json"
STAGE166_REPORT = STAGE166_DIR / "neighbor_offset_sixcode_sweep.json"
STAGE164_RUN = STAGE164_DIR / "run.py"
OVERLAP_BUCKET_LIMIT = 6
LATEST_CANDIDATE_LIMIT = 10
NEXT_SIX_LIMIT = 6


def build() -> dict[str, Any]:
    stage162 = _load_optional(STAGE162_REPORT)
    stage163 = _load_optional(STAGE163_REPORT)
    stage164 = _load_optional(STAGE164_REPORT)
    stage165 = _load_optional(STAGE165_REPORT)
    stage166 = _load_optional(STAGE166_REPORT)
    exists = bool(stage162 and stage164)
    if not exists:
        return {
            "exists": False,
            "report_path": _relative(STAGE164_REPORT),
            "run_script": _relative(STAGE164_RUN),
        }
    return {
        "exists": True,
        "report_path": _relative(STAGE164_REPORT),
        "run_script": _relative(STAGE164_RUN),
        "updated_at": _latest_mtime((STAGE164_REPORT, STAGE165_REPORT, STAGE166_REPORT)),
        "latest_period": _latest_period(stage164),
        "config_count": stage164.get("config_count") or 0,
        "cards": _strategy_cards(stage164),
        "stability": _stability(stage163),
        "recovery_gate": _recovery_gate(stage165),
        "neighbor_six": _neighbor_six(stage166),
        "overlap_buckets": _bucket_rows(stage162.get("ticket_prev_overlap_buckets")),
        "latest_candidates": _latest_candidate_rows(stage162.get("latest_interesting")),
    }


def _load_optional(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _latest_mtime(paths: tuple[Path, ...]) -> str:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return ""
    return _mtime(max(existing, key=lambda path: path.stat().st_mtime))


def _latest_period(payload: dict[str, Any]) -> str:
    periods = payload.get("test_periods") or payload.get("periods") or []
    return str(periods[-1]) if periods else ""


def _strategy_cards(payload: dict[str, Any]) -> list[dict[str, Any]]:
    specs = (
        ("top50_consensus", "参数共识 top50"),
        ("fixed_stage162", "固定双通道"),
        ("avg_base_top2", "avg 原票基线"),
    )
    strategies = payload.get("strategies") or {}
    return [
        _strategy_card(name, label, strategies.get(name) or {})
        for name, label in specs
        if isinstance(strategies.get(name), dict)
    ]


def _strategy_card(name: str, label: str, payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload.get("rows") or []
    latest = rows[-1] if rows else {}
    return {
        "name": name,
        "label": label,
        "summary": payload.get("summary") or {},
        "latest": {
            "period": latest.get("period") or "",
            "max_hits": latest.get("max_hits"),
            "tickets": _ticket_rows(latest.get("tickets")),
        },
    }


def _ticket_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    return [_ticket_row(row) for row in payload if isinstance(row, dict)]


def _ticket_row(row: dict[str, Any]) -> dict[str, Any]:
    copy_text = row.get("copy_text") or _copy_text(row.get("numbers"))
    numbers = _number_strings(copy_text.split()) if copy_text else []
    return {
        "source": row.get("source") or "",
        "variant": row.get("variant") or "",
        "copy_text": copy_text,
        "hits": row.get("hits"),
        "votes": row.get("votes"),
        "prev_overlap": row.get("ticket_prev_overlap"),
        "prev_neighbor": row.get("ticket_prev_neighbor"),
        "numbers": _number_cells(numbers),
    }


def _stability(payload: dict[str, Any]) -> dict[str, Any]:
    robust = payload.get("robustness") or {}
    count = int(robust.get("config_count") or 0)
    both = int(robust.get("latest_both_ge4_count") or 0)
    max4 = int(robust.get("latest_max_ge4_count") or 0)
    return {
        "config_count": count,
        "latest_both_ge4_count": both,
        "latest_max_ge4_count": max4,
        "both_rate": both / count if count else 0.0,
        "max4_rate": max4 / count if count else 0.0,
    }


def _recovery_gate(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload:
        return {}
    choice = _choice_by_name(payload, "post_miss_avg_gate")
    latest = (choice.get("rows") or [{}])[-1]
    summary = choice.get("summary") or {}
    limit = payload.get("miss_hit_limit")
    return {
        "generated_at": payload.get("generated_at") or "",
        "summary": summary,
        "rule_text": f"上一期 fixed 双通道 max<={limit} 时切到 avg_base_top2",
        "period_label": _period_label(payload.get("periods")),
        "latest": {
            "period": latest.get("period") or "",
            "selected": latest.get("selected") or "",
            "tickets": _ticket_rows(latest.get("tickets")),
        },
        "user_ticket_audit": _user_ticket_audit(payload.get("user_ticket_audit")),
    }


def _choice_by_name(payload: dict[str, Any], name: str) -> dict[str, Any]:
    for row in payload.get("choices") or []:
        if isinstance(row, dict) and row.get("name") == name:
            return row
    return {}


def _user_ticket_audit(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    return [_user_ticket_row(row) for row in payload if isinstance(row, dict)]


def _user_ticket_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": row.get("label") or "",
        "ticket": row.get("ticket") or "",
        "exact": row.get("exact_hits"),
        "soft1": row.get("soft1_hits"),
        "soft2": row.get("soft2_hits"),
        "nearest": _nearest_text(row.get("nearest")),
    }


def _nearest_text(payload: Any) -> str:
    if not isinstance(payload, list):
        return ""
    return " ".join(
        f"{row.get('number')}→{row.get('nearest')}({row.get('distance')})"
        for row in payload
        if isinstance(row, dict)
    )


def _neighbor_six(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload:
        return {}
    top = (payload.get("top_results") or [{}])[0]
    latest = (top.get("rows") or [{}])[-1]
    return {
        "generated_at": payload.get("generated_at") or "",
        "future_period": payload.get("future_period") or "",
        "config_count": payload.get("config_count") or 0,
        "historical_label": _period_label(payload.get("historical_periods")),
        "random_expectation": payload.get("random_expectation") or 0,
        "top_name": top.get("name") or "",
        "top_summary": top.get("summary") or {},
        "latest": _six_row(latest),
        "next_predictions": _six_rows(payload.get("next_predictions")),
    }


def _six_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    return [_six_row(row) for row in payload[:NEXT_SIX_LIMIT] if isinstance(row, dict)]


def _six_row(row: dict[str, Any]) -> dict[str, Any]:
    numbers = _number_strings(row.get("ticket"))
    source_tickets = _source_ticket_rows(row.get("source_tickets"))
    return {
        "name": row.get("name") or "",
        "period": row.get("period") or "",
        "copy_text": row.get("copy_text") or " ".join(numbers),
        "numbers": _number_cells(numbers),
        "hits": row.get("hits"),
        "summary": row.get("train_summary") or {},
        "source_tickets": source_tickets,
        "source_text": " / ".join(f"{item['source']}:{item['variant']} {item['copy_text']}" for item in source_tickets),
    }


def _source_ticket_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    rows = []
    for row in payload:
        if isinstance(row, dict):
            rows.append({"source": row.get("source") or "", "variant": row.get("variant") or "", "copy_text": row.get("copy_text") or ""})
    return rows


def _period_label(payload: Any) -> str:
    if not isinstance(payload, list) or not payload:
        return ""
    return f"{payload[0]}..{payload[-1]} / {len(payload)}期"


def _bucket_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    return [row for row in payload[:OVERLAP_BUCKET_LIMIT] if isinstance(row, dict)]


def _latest_candidate_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    return [_candidate_row(row) for row in payload[:LATEST_CANDIDATE_LIMIT] if isinstance(row, dict)]


def _candidate_row(row: dict[str, Any]) -> dict[str, Any]:
    numbers = _number_strings(row.get("numbers"))
    return {
        "source": row.get("source") or "",
        "variant": row.get("variant") or "",
        "hits": row.get("hits"),
        "prev_overlap": row.get("ticket_prev_overlap"),
        "prev_neighbor": row.get("ticket_prev_neighbor"),
        "copy_text": " ".join(numbers),
        "numbers": _number_cells(numbers),
    }


def _copy_text(values: Any) -> str:
    return " ".join(_number_strings(values))


def _number_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [f"{int(value):02d}" for value in values]


def _number_cells(numbers: list[str]) -> list[dict[str, Any]]:
    return [{"value": number, "hit": False} for number in numbers]
