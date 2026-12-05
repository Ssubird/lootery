"""Ticket-policy shadow evidence view model."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from webapp.config import ROOT

REPORT_DIR = ROOT / "reports" / "shadow_evidence"
REPORT_PATH = REPORT_DIR / "shadow_evidence_report.json"
MD_PATH = REPORT_DIR / "shadow_evidence_report.md"
SCRIPT_PATH = ROOT / "scripts" / "run_shadow_evidence.py"
LEGACY_REPORT_PATH = (
    ROOT / "reports" / "stage193_anchor_deep_compressor" / "stage193_anchor_deep_compressor.json"
)


def build() -> dict[str, Any]:
    report_path, historical = _report_source()
    if report_path is None:
        return view_model({}, exists=False)
    payload = json.loads(report_path.read_text(encoding="utf-8-sig"))
    return view_model(payload, report_path=report_path, historical=historical)


def view_model(
    payload: dict[str, Any],
    *,
    exists: bool = True,
    report_path: Path = REPORT_PATH,
    historical: bool = False,
) -> dict[str, Any]:
    current = payload.get("current") or {}
    summary = payload.get("summary") or {}
    flow = current.get("user_flow") or {}
    evidence = payload.get("evidence") or {}
    gate = payload.get("gate_periods") or {}
    return {
        "exists": exists,
        "generated_at": payload.get("generated_at") or "",
        "updated_at": _mtime(report_path) if exists else "",
        "runtime_seconds": payload.get("runtime_seconds"),
        "path": _relative(report_path),
        "md_path": _relative(MD_PATH),
        "script": _relative(SCRIPT_PATH),
        "historical": historical,
        "scope": payload.get("data_scope") or {},
        "evidence_status": payload.get("evidence_status") or "shadow",
        "ticket_mode": payload.get("ticket_mode") or "observation_only",
        "forward_periods_completed": int(payload.get("forward_periods_completed") or 0),
        **_evidence_view(evidence, gate),
        **_flow_view(flow),
        **_current_view(current),
        "base_rank_audit": _rank_audit_view(payload.get("base_rank_audit") or {}),
        "summary": _summary_view(summary),
    }


def _report_source() -> tuple[Path | None, bool]:
    if REPORT_PATH.is_file():
        return REPORT_PATH, False
    if LEGACY_REPORT_PATH.is_file():
        return LEGACY_REPORT_PATH, True
    return None, False


def _evidence_view(evidence: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    return {
        "forward_periods_required": int(evidence.get("forward_periods_required") or 120),
        "null_id": evidence.get("null_id") or "not-recorded",
        "candidate_count": int(evidence.get("candidate_count") or 0),
        "development_periods": int(evidence.get("development_periods") or 0),
        "holdout_periods": int(evidence.get("holdout_periods") or 0),
        "evidence_checks": evidence.get("checks") or {},
        "evidence_failed_checks": evidence.get("failed_checks") or [],
        "gate_failed_checks": gate.get("failed_checks") or [],
    }


def _flow_view(flow: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed_ticket": _number_cells(flow.get("seed_ticket") or [], flow.get("seed_hit_numbers") or []),
        "seed_copy_text": _copy_text(flow.get("seed_ticket") or []),
        "transformed_ticket": _number_cells(
            flow.get("transformed_ticket") or [],
            flow.get("transformed_hit_numbers") or [],
        ),
        "transformed_copy_text": _copy_text(flow.get("transformed_ticket") or []),
        "seed_supplement": f"{int(flow.get('seed_supplement') or 0):02d}",
        "seed_supplement_reason": flow.get("seed_supplement_reason") or "",
        "cold50_top5": _number_cells(flow.get("cold50_top5") or []),
        "retained_seed": f"{int(flow.get('retained_seed') or 0):02d}",
        "dropped_seed": f"{int(flow.get('dropped_seed') or 0):02d}",
        "shifts": _shift_rows(flow.get("shifts") or []),
        "negative_pool": _number_cells(flow.get("negative_pool") or []),
        "kill_ring_distance": int(flow.get("kill_ring_distance") or 0),
        "kill_ring_candidates": _number_cells(flow.get("kill_ring_candidates") or []),
        "kill_supplement": f"{int(flow.get('kill_supplement') or 0):02d}",
        "current_seed_hits": flow.get("seed_hits"),
        "current_transformed_hits": flow.get("transformed_hits"),
    }


def _current_view(current: dict[str, Any]) -> dict[str, Any]:
    primary_hits = current.get("primary_hit_numbers") or []
    confirmations = current.get("confirmations") or []
    return {
        "primary_ticket": _number_cells(current.get("primary_ticket") or [], current.get("primary_hit_numbers") or []),
        "primary_copy_text": _copy_text(current.get("primary_ticket") or []),
        "hedge_ticket": _number_cells(current.get("hedge_ticket") or [], current.get("hedge_hit_numbers") or []),
        "hedge_copy_text": _copy_text(current.get("hedge_ticket") or []),
        "anchors": _number_cells(current.get("anchors") or []),
        "anchor_band": _number_cells(current.get("anchor_band") or []),
        "confirmations": confirmation_rows(confirmations),
        "high_confidence_band": _number_cells(_high_confidence_band(confirmations)),
        "fusion_pool12": _number_cells(current.get("fusion_pool12") or [], primary_hits),
        "deep_candidates": candidate_rows(current.get("deep_candidates") or [], primary_hits),
        "current_primary_hits": current.get("primary_hits"),
        "current_hedge_hits": current.get("hedge_hits"),
        "current_pair_best_hits": current.get("pair_best_hits"),
        "current_pair_union_hits": current.get("pair_union_hits"),
        "current_anchor_region_hits": current.get("anchor_region_hits"),
        "current_fusion_pool_hits": current.get("fusion_pool_hits"),
    }


def _rank_audit_view(rank_audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": int(rank_audit.get("n") or 0),
        "period_range": rank_audit.get("period_range") or [],
        "top1_avg_hits": _float(rank_audit.get("top1_avg_hits")),
        "top5_ticket_avg_hits": _float(rank_audit.get("top5_ticket_avg_hits")),
        "bottom5_ticket_avg_hits": _float(rank_audit.get("bottom5_ticket_avg_hits")),
        "avg_score_hit_correlation": _float(rank_audit.get("avg_score_hit_correlation")),
        "random_pick5_expected": _float(rank_audit.get("random_pick5_expected")),
        "production_role": rank_audit.get("production_role") or "",
    }


def _summary_view(summary: dict[str, Any]) -> dict[str, Any]:
    flow = summary.get("user_flow") or {}
    return {
        "n": int(summary.get("n") or 0),
        "avg_primary_hits": _float(summary.get("avg_primary_hits")),
        "avg_hedge_hits": _float(summary.get("avg_hedge_hits")),
        "avg_pair_ticket_hits": _float(summary.get("avg_pair_ticket_hits")),
        "avg_pair_union_hits": _float(summary.get("avg_pair_union_hits")),
        "avg_anchor_region_hits": _float(summary.get("avg_anchor_region_hits")),
        "ge3_primary": int(summary.get("ge3_primary") or 0),
        "ge3_hedge": int(summary.get("ge3_hedge") or 0),
        "ge3_any": int(summary.get("ge3_any") or 0),
        "ge4_any": int(summary.get("ge4_any") or 0),
        "ge5_any": int(summary.get("ge5_any") or 0),
        "zero_primary": int(summary.get("zero_primary") or 0),
        "last6_primary_hits": summary.get("last6_primary_hits") or [],
        "last6_hedge_hits": summary.get("last6_hedge_hits") or [],
        "user_flow": _flow_summary_view(flow),
    }


def _flow_summary_view(flow: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": int(flow.get("n") or 0),
        "random_expected_hits": _float(flow.get("random_expected_hits")),
        "avg_seed_hits": _float(flow.get("avg_seed_hits")),
        "avg_transformed_hits": _float(flow.get("avg_transformed_hits")),
        "transformed_lift_vs_random": _float(flow.get("transformed_lift_vs_random")),
        "ge3_transformed": int(flow.get("ge3_transformed") or 0),
        "ge4_transformed": int(flow.get("ge4_transformed") or 0),
        "ge5_transformed": int(flow.get("ge5_transformed") or 0),
        "zero_transformed": int(flow.get("zero_transformed") or 0),
        "dev": flow.get("dev") or {},
        "held_out": flow.get("held_out") or {},
        "last6_transformed_hits": flow.get("last6_transformed_hits") or [],
    }


def _shift_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "from": f"{int(row.get('from') or 0):02d}",
            "to": f"{int(row.get('to') or 0):02d}",
            "offset": int(row.get("offset") or 0),
        }
        for row in rows
    ]


def candidate_rows(rows: list[dict[str, Any]], hits: list[int]) -> list[dict[str, Any]]:
    hit_set = {int(value) for value in hits}
    output = []
    for row in rows:
        number = int(row.get("number") or 0)
        labels = []
        if row.get("selected"):
            labels.append("选中")
        if row.get("data"):
            labels.append("data")
        if row.get("residual"):
            labels.append("residual")
        output.append({
            "number": f"{number:02d}",
            "position": int(row.get("position") or 0),
            "selected": bool(row.get("selected")),
            "hit": number in hit_set,
            "support": int(row.get("support") or 0),
            "labels": labels,
        })
    return output


def confirmation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = {"high": "双线确认", "medium": "单线确认", "low": "未确认"}
    return [
        {
            "anchor": f"{int(row.get('anchor') or 0):02d}",
            "band": _number_cells(row.get("band") or []),
            "level": str(row.get("level") or "low"),
            "level_label": labels.get(str(row.get("level") or "low"), "未确认"),
            "fusion_zone": bool(row.get("fusion_zone")),
            "residual_zone": bool(row.get("residual_zone")),
            "fusion_exact": bool(row.get("fusion_exact")),
            "residual_exact": bool(row.get("residual_exact")),
            "hedge_number": f"{int(row.get('hedge_number') or 0):02d}",
            "hedge_score": _float(row.get("hedge_score")),
        }
        for row in rows
    ]


def _high_confidence_band(rows: list[dict[str, Any]]) -> list[int]:
    return sorted({int(number) for row in rows if row.get("level") == "high" for number in row.get("band") or []})


def _float(value: Any) -> float:
    return float(value or 0.0)


def _number_cells(values: Any, hits: Any = ()) -> list[dict[str, Any]]:
    hit_set = {int(value) for value in hits} if hits else set()
    if not isinstance(values, list):
        return []
    return [{"value": f"{int(value):02d}", "hit": int(value) in hit_set} for value in values]


def _copy_text(values: Any) -> str:
    if not isinstance(values, list):
        return ""
    return " ".join(f"{int(value):02d}" for value in values)


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
