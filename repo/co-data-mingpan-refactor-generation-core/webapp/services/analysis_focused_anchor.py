"""Focused anchor model view model."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from webapp.config import ROOT

REPORT_DIR = ROOT / "reports" / "focused_anchor_model"
REPORT_PATH = REPORT_DIR / "focused_anchor_model.json"
MD_PATH = REPORT_DIR / "focused_anchor_model.md"
SCRIPT_PATH = ROOT / "scripts" / "run_focused_anchor_model.py"
LEGACY_REPORT_PATH = ROOT / "reports" / "stage192_focused_anchor_model" / "stage192_focused_anchor_model.json"
COMPRESSION_PATH = ROOT / "reports" / "anchor_compression" / "report.json"
DEEP_RESIDUAL_PATH = ROOT / "reports" / "deep_anchor_residual" / "report.json"
ADAPTIVE_PATH = ROOT / "reports" / "adaptive_anchor_system" / "report.json"
ADAPTIVE_VALIDATION_PATH = ROOT / "reports" / "adaptive_anchor_validation" / "report.json"
ADAPTIVE_PORTFOLIO_PATH = ROOT / "reports" / "adaptive_anchor_portfolio" / "report.json"


def build() -> dict[str, Any]:
    report_path, historical = _report_source()
    if report_path is None:
        return {"exists": False, "path": _relative(REPORT_PATH), "script": _relative(SCRIPT_PATH)}
    payload = json.loads(report_path.read_text(encoding="utf-8-sig"))
    view = view_model(payload, report_path=report_path, historical=historical)
    view["compression"] = compression_view()
    view["deep_residual"] = deep_residual_view()
    view["adaptive"] = adaptive_view()
    return view


def view_model(
    payload: dict[str, Any],
    *,
    report_path: Path = REPORT_PATH,
    historical: bool = False,
) -> dict[str, Any]:
    recommendation = payload.get("recommendation") or {}
    current = recommendation.get("best_top2_current") or {}
    ranking = recommendation.get("ranking_top2") or []
    best = ranking[0] if ranking else {}
    return {
        "exists": True,
        "generated_at": payload.get("generated_at") or "",
        "updated_at": _mtime(report_path),
        "runtime_seconds": payload.get("runtime_seconds"),
        "path": _relative(report_path),
        "md_path": _relative(MD_PATH),
        "script": _relative(SCRIPT_PATH),
        "historical": historical,
        "scope": payload.get("data_scope") or {},
        "strategy": recommendation.get("best_top2_strategy") or "",
        "anchors": _number_cells(current.get("anchors") or []),
        "band": _number_cells(current.get("band") or []),
        "copy_text": _copy_text(current.get("anchors") or []),
        "band_copy_text": _copy_text(current.get("band") or []),
        "metric": metric_view(best),
        "details": detail_view(current.get("anchor_details") or []),
    }


def _report_source() -> tuple[Path | None, bool]:
    if REPORT_PATH.is_file():
        return REPORT_PATH, False
    if LEGACY_REPORT_PATH.is_file():
        return LEGACY_REPORT_PATH, True
    return None, False


def metric_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "periods": int(row.get("periods") or 0),
        "avg_anchor_hits": _float(row.get("avg_anchor_hits")),
        "recent_avg_anchor_hits": _float(row.get("recent_avg_anchor_hits")),
        "avg_anchor_lift": _float(row.get("avg_anchor_lift")),
        "avg_band_lift": _float(row.get("avg_band_lift")),
        "zero_anchor": int(row.get("zero_anchor") or 0),
        "last6_anchor_hits": row.get("last6_anchor_hits") or [],
    }


def detail_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows[:2]:
        output.append({
            "number": f"{int(row.get('number') or 0):02d}",
            "band": _number_cells(row.get("band") or []),
            "labels": [str(label) for label in row.get("labels") or []][:6],
        })
    return output


def compression_view() -> dict[str, Any]:
    if not COMPRESSION_PATH.exists():
        return {"exists": False}
    payload = json.loads(COMPRESSION_PATH.read_text(encoding="utf-8-sig"))
    current = payload.get("current") or {}
    best = (payload.get("leaderboard") or [{}])[0]
    return {
        "exists": True,
        "anchors": _number_cells(current.get("anchors") or []),
        "ticket": _number_cells(current.get("ticket6") or []),
        "copy_text": _copy_text(current.get("ticket6") or []),
        "supplement": (current.get("config") or {}).get("supplement") or "",
        "development_avg": _float(best.get("development_avg")),
        "held_out_avg": _float(best.get("held_out_avg")),
        "held_out_n": int(best.get("held_out_n") or 0),
        "last12_hits": best.get("last12_hits") or [],
    }


def deep_residual_view() -> dict[str, Any]:
    if not DEEP_RESIDUAL_PATH.exists():
        return {"exists": False}
    payload = json.loads(DEEP_RESIDUAL_PATH.read_text(encoding="utf-8-sig"))
    current = payload.get("current") or {}
    comparison = payload.get("deep_blend_vs_center") or {}
    summaries = payload.get("summaries") or {}
    gate = payload.get("conservative_gate") or {}
    holdout = gate.get("holdout") or {}
    holdout_candidate = holdout.get("candidate") or {}
    holdout_center = holdout.get("center") or {}
    holdout_paired = holdout.get("paired") or {}
    return {
        "exists": True,
        "ticket": _number_cells(current.get("ticket6") or []),
        "copy_text": _copy_text(current.get("ticket6") or []),
        "corrected": _number_cells(current.get("selected") or []),
        "avg": _float((summaries.get("deep_blend") or {}).get("avg_hits")),
        "center_avg": _float((summaries.get("center") or {}).get("avg_hits")),
        "periods": int(comparison.get("n") or 0),
        "p_value": _float(comparison.get("randomization_p_two_sided")),
        "wins": int(comparison.get("wins") or 0),
        "ties": int(comparison.get("ties") or 0),
        "losses": int(comparison.get("losses") or 0),
        "gate": str(gate.get("winner") or ""),
        "holdout_periods": int(holdout.get("periods") or 0),
        "holdout_avg": _float(holdout_candidate.get("avg_hits")),
        "holdout_center_avg": _float(holdout_center.get("avg_hits")),
        "holdout_wins": int(holdout_paired.get("wins") or 0),
        "holdout_ties": int(holdout_paired.get("ties") or 0),
        "holdout_losses": int(holdout_paired.get("losses") or 0),
        "holdout_p": _float(holdout_paired.get("randomization_p_two_sided")),
    }


def adaptive_view() -> dict[str, Any]:
    if not ADAPTIVE_PATH.exists():
        return {"exists": False}
    payload = json.loads(ADAPTIVE_PATH.read_text(encoding="utf-8-sig"))
    current = payload.get("current") or {}
    verdict = payload.get("verdict") or {}
    selected = payload.get("selected_on_development") or {}
    variants = payload.get("variants") or []
    winner = next((row for row in variants if _matches_config(row, selected)), {})
    holdout = winner.get("held_out") or {}
    validation = adaptive_validation_view()
    portfolio = adaptive_portfolio_view()
    return {
        "exists": True,
        "anchors": _number_cells(current.get("anchors") or []),
        "primary": portfolio.get("center") or _number_cells(current.get("primary_ticket") or []),
        "hedge": portfolio.get("offset") or _number_cells(current.get("hedge_ticket") or []),
        "primary_copy": portfolio.get("center_copy") or _copy_text(current.get("primary_ticket") or []),
        "hedge_copy": portfolio.get("offset_copy") or _copy_text(current.get("hedge_ticket") or []),
        "router": max((current.get("expert_weights") or {}).items(), key=lambda item: item[1], default=("", 0))[0],
        "region_verdict": verdict.get("anchor_replacement") or "reject",
        "ticket_verdict": verdict.get("ticket_portfolio") or "reject",
        "region_delta": _float(verdict.get("held_out_region_delta")),
        "union_avg": _float(holdout.get("avg_union_hits")),
        "union_expected": _float(holdout.get("random_expected_union_hits")),
        "union_lift": _float(holdout.get("union_lift_vs_random")),
        "holdout_n": int(holdout.get("n") or 0),
        "validation": validation,
        "portfolio": portfolio,
    }


def adaptive_validation_view() -> dict[str, Any]:
    if not ADAPTIVE_VALIDATION_PATH.exists():
        return {"exists": False}
    payload = json.loads(ADAPTIVE_VALIDATION_PATH.read_text(encoding="utf-8-sig"))
    long_rows = payload.get("long_history_falsification") or []
    longest = max(long_rows, key=lambda row: int(row.get("window") or 0), default={})
    splits = payload.get("full_fidelity") or []
    return {
        "exists": bool(longest),
        "window": int(longest.get("window") or 0),
        "lift_random": _float(longest.get("lift_vs_random")),
        "delta_hot20": _float(longest.get("delta_vs_hot20")),
        "p_hot20": _float((longest.get("paired_vs_hot20") or {}).get("p_two_sided")),
        "positive_splits": sum(float(row.get("delta") or 0) > 0 for row in splits),
        "split_count": len(splits),
    }


def adaptive_portfolio_view() -> dict[str, Any]:
    if not ADAPTIVE_PORTFOLIO_PATH.exists():
        return {"exists": False}
    payload = json.loads(ADAPTIVE_PORTFOLIO_PATH.read_text(encoding="utf-8-sig"))
    current = payload.get("current") or {}
    held_out = payload.get("held_out") or {}
    control = (payload.get("center_control") or {}).get("paired_excess") or {}
    return {
        "exists": True,
        "center": _number_cells(current.get("center_ticket") or []),
        "offset": _number_cells(current.get("offset_ticket") or []),
        "center_copy": _copy_text(current.get("center_ticket") or []),
        "offset_copy": _copy_text(current.get("offset_ticket") or []),
        "representative": (payload.get("selected_on_development") or {}).get("representative") or "",
        "union_avg": _float(held_out.get("avg_union_hits")),
        "union_expected": _float(held_out.get("random_expected_union_hits")),
        "union_lift": _float(held_out.get("avg_union_excess")),
        "p_random": _float(held_out.get("p_vs_random_two_sided")),
        "paired_delta": _float(control.get("mean_delta")),
        "paired_p": _float(control.get("p_two_sided")),
        "verdict": payload.get("verdict") or "observe",
    }


def _matches_config(row: Mapping[str, Any], selected: Mapping[str, Any]) -> bool:
    return all(row.get(key) == value for key, value in selected.items())


def _float(value: Any) -> float:
    return float(value or 0.0)


def _number_cells(values: Any) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []
    return [{"value": f"{int(value):02d}", "hit": False} for value in values]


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
