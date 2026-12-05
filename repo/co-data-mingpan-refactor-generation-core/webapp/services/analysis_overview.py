"""Compact analysis page view model."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from webapp.config import ROOT
from webapp.services import (
    analysis_source_anchor,
    analysis_focused_anchor,
    analysis_shadow_evidence,
    analysis_randomness,
    base_model_freshness,
    cold_number_overview,
    daily_comparison,
    refresh_audit,
    reconciliation_overview,
    live_gbm_evidence,
    negative_pool_overview,
    residual_contamination,
)
from webapp.services.console import cards_decision, loader, production_router

LINE_KEYS = {"fusion", "residual"}

# What each daily line is, and whether it reaches the hero ticket. Since the
# generation-core cleanup the hero is scored only from residual-memory slots,
# settled policy history and co-occurrence tables — no daily line is an input to
# it. Saying so on the page stops the four lines from reading as four rival
# recommendations.
LINE_NOTES: dict[str, dict[str, str]] = {
    "mingpan": {
        "role": "观察线",
        "how": "命盘同能量源，按当期能量结构给 80 个号码排序，取前 12 / 前 5。",
    },
    "data": {
        "role": "观察线",
        "how": "纯统计源，按近期出现频率与间隔重排 80 个号码，取前 12 / 前 5。",
    },
    "fusion": {
        "role": "观察线",
        "how": "把命盘线与数据线的排名归一化后加权合并，是日报的主展示线。",
    },
    "residual": {
        "role": "喂给主推",
        "how": "残差注意力线。它对应的产物 residual_memory 三槽是主推打分器唯一的号码来源。",
    },
}
TREND_NUMBER_RANGE = range(1, 81)
PREDICT_DATA = ROOT / "data" / "predict" / "keno8_predict_data.json"


@dataclass(frozen=True)
class _MainContext:
    """Everything ``_main5`` needs that is not one of the two decision payloads."""

    target_period: str
    hero_evidence: dict[str, Any]


def build() -> dict[str, Any]:
    reports = loader.load_reports()
    daily = reports["daily"].payload or {}
    target_period = str((daily.get("target") or {}).get("period") or "")
    production = production_router.select_hero(reports, daily, reports["live_forecast"].payload or {})
    overlay = negative_pool_overview.build(target_period)
    shadow_evidence = analysis_shadow_evidence.build()
    source_anchor = analysis_source_anchor.build()
    focused_anchor = analysis_focused_anchor.build()
    randomness = analysis_randomness.build()
    contamination = residual_contamination.build()
    rule_scope = _rule_scope(daily)
    main_context = _MainContext(
        target_period=target_period,
        hero_evidence=live_gbm_evidence.build(),
    )
    main5 = _main5(production, shadow_evidence, main_context)
    cold50 = cold_number_overview.build()
    kill = _kill_view(overlay, shadow_evidence)
    return {
        "target": daily.get("target") or {},
        "generated_at": daily.get("generated_at") or "",
        "base_model": base_model_freshness.build(),
        "refresh_audit": refresh_audit.build(),
        "rule_scope": rule_scope,
        "recent_trend": _recent_trend(),
        "main5": main5,
        "cold50": cold50,
        "auxiliary": _auxiliary_view(main5, cold50, kill, main_context.target_period),
        "daily_gate": _daily_gate_view(daily),
        "source_anchor": source_anchor,
        "focused_anchor": focused_anchor,
        "shadow_evidence": shadow_evidence,
        "randomness": randomness,
        "residual_contamination": contamination,
        "research_status": _research_status(
            target_period,
            source_anchor=source_anchor,
            focused_anchor=focused_anchor,
            shadow_evidence=shadow_evidence,
            randomness=randomness,
            contamination=contamination,
        ),
        "reconciliation": _reconciliation(),
        "daily_comparison": daily_comparison.build(),
        "lines": _two_lines(daily),
        "daily_lines": _daily_lines(daily),
        "plan": _plan_view(daily),
        "kill": kill,
        "missing_reports": loader.missing_reports(reports),
    }


def _plan_view(daily: dict[str, Any]) -> dict[str, Any]:
    """The operator's number plan and both purchase shapes, ready for the page.

    Everything here comes from the daily report's own blocks, so the page shows
    exactly what the pipeline decided and why -- no recomputation, no drift.
    """
    rule = daily.get("user_rule_selection") or {}
    plan = daily.get("purchase_plan") or {}
    regime = daily.get("regime") or {}
    menu = daily.get("purchase_menu") or {}
    kill = daily.get("kill_selection") or {}
    return {
        "period": (daily.get("target") or {}).get("period"),
        "available": bool(rule.get("numbers")),
        "numbers": rule.get("numbers") or [],
        "split": rule.get("split") or {},
        "play": rule.get("play") or "",
        "tickets": rule.get("tickets"),
        "stake": rule.get("stake"),
        "regime_mode": regime.get("mode"),
        "regime_reason": regime.get("reason"),
        "shrinkage": regime.get("shrinkage"),
        "current": plan.get("current") or {},
        "alternative": plan.get("alternative") or {},
        "ladder": plan.get("ladder") or [],
        "cost_note": plan.get("cost_note"),
        "near_miss_note": plan.get("near_miss_note"),
        "budget": menu.get("budget"),
        "menu": menu.get("entries") or [],
        "menu_note": menu.get("note"),
        "kill_numbers": kill.get("numbers") or [],
        "kill_pool": kill.get("pool") or [],
        "kill_survivors": kill.get("survivors") or [],
        "kill_reason": kill.get("reason"),
        "kill_survivor_note": kill.get("survivor_note"),
        "kill_reliability": kill.get("reliability") or {},
        "kill_signals": kill.get("signals") or {},
    }


def _auxiliary_view(
    main5: dict[str, Any],
    cold50: dict[str, Any],
    kill: dict[str, Any],
    target_period: str,
) -> dict[str, Any]:
    main_values = [int(cell["value"]) for cell in main5.get("numbers") or []]
    cold_values = [int(cell["value"]) for cell in cold50.get("items") or []]
    supplement = next((number for number in cold_values if number not in main_values), None)
    main_period = str(main5.get("target_period") or main5.get("period") or "")
    kill_period = str(kill.get("target_period") or "")
    main_current = bool(main_values and not main5.get("stale") and main_period == target_period)
    kill_current = bool(kill.get("exists") and kill_period == target_period)
    ready = bool(main_current and cold50.get("exists") and supplement is not None and kill_current)
    ticket = [*main_values, supplement] if supplement is not None else main_values
    period_range = cold50.get("period_range") or []
    return {
        "ready": ready,
        "target_period": target_period,
        "main_period": main_period,
        "kill_period": kill_period,
        "cold_through_period": str(period_range[-1]) if period_range else "",
        "numbers": _number_cells(ticket),
        "cold_supplement": f"{supplement:02d}" if supplement is not None else "",
    }


def _daily_gate_view(daily: dict[str, Any]) -> dict[str, Any]:
    gate = daily.get("decision_gate") or {}
    calibration = gate.get("calibration") or {}
    return {
        "exists": bool(gate),
        "ticket_mode": gate.get("ticket_mode") or "not-recorded",
        "allowed": bool(calibration.get("allowed")),
        "reason": calibration.get("reason") or "",
        "failed_checks": calibration.get("failed_checks") or [],
    }


def _research_status(
    target_period: str,
    *,
    source_anchor: dict[str, Any],
    focused_anchor: dict[str, Any],
    shadow_evidence: dict[str, Any],
    randomness: dict[str, Any],
    contamination: dict[str, Any],
) -> dict[str, Any]:
    rows = [
        _research_item(
            "源头锚点",
            source_anchor,
            _source_anchor_period(source_anchor),
            target_period=target_period,
            current_bound=False,
        ),
        _research_item(
            "区域选择",
            focused_anchor,
            _focused_anchor_period(focused_anchor),
            target_period=target_period,
            current_bound=False,
        ),
        _research_item(
            "方案变换",
            shadow_evidence,
            _shadow_period(shadow_evidence),
            target_period=target_period,
            current_bound=False,
        ),
        _research_item(
            "随机性检查",
            randomness,
            str(randomness.get("target_period") or ""),
            target_period=target_period,
        ),
        _research_item("污染审计", contamination, "", target_period=target_period),
    ]
    ready_count = sum(row["state"] == "ready" for row in rows)
    return {
        "ready_count": ready_count,
        "total_count": len(rows),
        "complete": ready_count == len(rows),
        "items": rows,
    }


def _research_item(
    label: str,
    payload: dict[str, Any],
    artifact_period: str,
    *,
    target_period: str,
    current_bound: bool = True,
) -> dict[str, str]:
    if not payload.get("exists"):
        return {"label": label, "state": "missing", "detail": "报告未生成"}
    if artifact_period and target_period and artifact_period != target_period:
        if not current_bound:
            return {
                "label": label,
                "state": "ready",
                "detail": f"固定证据 · 报告期 {artifact_period}",
            }
        return {
            "label": label,
            "state": "stale",
            "detail": f"报告期 {artifact_period}，当前期 {target_period}",
        }
    return {"label": label, "state": "ready", "detail": artifact_period or "已载入"}


def _source_anchor_period(payload: dict[str, Any]) -> str:
    return str((payload.get("current") or {}).get("target") or "")


def _focused_anchor_period(payload: dict[str, Any]) -> str:
    return str((payload.get("scope") or {}).get("current_target_period") or "")


def _shadow_period(payload: dict[str, Any]) -> str:
    return str((payload.get("scope") or {}).get("current_target_period") or "")


def _main5(
    production: dict[str, Any],
    shadow_evidence: dict[str, Any],
    context: "_MainContext",
) -> dict[str, Any]:
    production_abstained = bool(production.get("abstain"))
    if not production_abstained and _shadow_evidence_promotable(shadow_evidence, context.target_period):
        return _shadow_evidence_main(shadow_evidence, context.target_period, status="实战流程", copy_enabled=True)
    main = production.get("main") or {}
    ticket = main.get("ticket") or []
    stale = bool(production.get("stale"))
    evidence = context.hero_evidence
    return {
        "period": production.get("period") or "",
        "target_period": production.get("target_period") or "",
        "stale": stale,
        "label": "主推5号",
        "status": "未对齐" if stale else _hero_status(evidence),
        "evidence_status": evidence["status"],
        "evidence": evidence,
        "numbers": _number_cells(ticket),
        "copy_text": _copy_text(ticket),
        "source_layer": main.get("source_layer") or "",
        "score": main.get("verifier_score"),
        "rationale": main.get("rationale") or "",
        "diagnostics": production.get("diagnostics") or {},
    }


def _hero_status(evidence: dict[str, Any]) -> str:
    """State the gate verdict on the badge; only a promoted hero may claim production."""
    if evidence["status"] == "promoted":
        return "当前主推"
    completed = evidence["forward_periods_completed"]
    required = evidence["forward_periods_required"]
    return f"{evidence['status']} · 前向证据 {completed}/{required}"


def _shadow_evidence_promotable(shadow_evidence: dict[str, Any], target_period: str) -> bool:
    evidence_period = str((shadow_evidence.get("scope") or {}).get("current_target_period") or "")
    return bool(
        shadow_evidence.get("exists")
        and shadow_evidence.get("seed_ticket")
        and shadow_evidence.get("evidence_status") == "promoted"
        and shadow_evidence.get("ticket_mode") == "ticket_output_enabled"
        and evidence_period == target_period
    )


def _shadow_evidence_main(
    shadow_evidence: dict[str, Any],
    target_period: str,
    *,
    status: str,
    copy_enabled: bool,
) -> dict[str, Any]:
    evidence_period = str((shadow_evidence.get("scope") or {}).get("current_target_period") or "")
    stale = evidence_period != target_period
    return {
        "period": evidence_period,
        "target_period": target_period,
        "stale": stale,
        "label": "母票6",
        "status": status,
        "numbers": shadow_evidence["seed_ticket"],
        "copy_text": (shadow_evidence.get("seed_copy_text") or "") if copy_enabled else "",
        "source_layer": "ticket_policy_seed6",
        "score": None,
        "rationale": "核心区域 + 近期补位；研究变形仅作内部校验",
        "diagnostics": {
            "candidate_pool_size": 6,
            "evidence_status": shadow_evidence.get("evidence_status") or "shadow",
            "ticket_mode": shadow_evidence.get("ticket_mode") or "observation_only",
            "forward_periods_completed": shadow_evidence.get("forward_periods_completed"),
        },
    }


def _reconciliation() -> dict[str, Any]:
    payload = reconciliation_overview.latest_reconciliation() or {}
    actual = payload.get("actual_numbers") or []
    actual_set = set(int(number) for number in actual)
    artifacts = payload.get("prediction_artifacts") or {}
    best = _best_live_gbm(payload.get("live_gbm_forecast") or {}, actual_set)
    prediction_best = _best_prediction_artifact(artifacts, actual_set)
    user = payload.get("user_purchases") or {}
    return {
        "exists": bool(payload),
        "period": payload.get("period") or "",
        "generated_at": payload.get("generated_at") or "",
        "actual_numbers": _number_cells(actual, actual),
        "actual_copy_text": _copy_text(actual),
        "prediction_best": prediction_best,
        "prediction_row_count": artifacts.get("row_count"),
        "prediction_ge4_count": artifacts.get("ge4_count"),
        "live_gbm_best": best,
        "user_summary": _user_summary(user),
    }


def _best_live_gbm(live_gbm: dict[str, Any], actual: set[int]) -> dict[str, Any]:
    rows = live_gbm.get("main") or [] if live_gbm.get("available") else []
    best = max(rows, key=lambda row: int(row.get("hits") or 0), default={})
    ticket = best.get("ticket") or []
    return {
        "exists": bool(best),
        "ticket": _number_cells(ticket, actual),
        "copy_text": _copy_text(ticket),
        "hits": best.get("hits"),
        "source_layer": best.get("source_layer") or "",
        "score": best.get("verifier_score"),
    }


def _best_prediction_artifact(artifacts: dict[str, Any], actual: set[int]) -> dict[str, Any]:
    best = artifacts.get("best") or {}
    if not artifacts.get("available"):
        best = {}
    ticket = best.get("ticket") or []
    return {
        "exists": bool(best),
        "ticket": _number_cells(ticket, actual),
        "copy_text": _copy_text(ticket),
        "hits": best.get("hits"),
        "size": best.get("size"),
        "source": best.get("source") or "",
        "bucket": best.get("bucket") or "",
        "label": best.get("label") or "",
    }


def _user_summary(user: dict[str, Any]) -> dict[str, Any]:
    if not user.get("available"):
        return {"available": False, "path": user.get("path") or ""}
    return {
        "available": True,
        "ticket_count": len(user.get("tickets") or []),
        "total_stake": user.get("total_stake"),
        "total_payout": user.get("total_payout"),
        "total_net": user.get("total_net"),
        "roi": user.get("roi"),
    }


def _daily_lines(daily: dict[str, Any]) -> dict[str, Any]:
    """All four daily lines plus what each one is for."""
    rows = [_daily_line_row(card) for card in cards_decision.line_cards(daily)]
    return {
        "rows": rows,
        "feeds_hero": [row["label"] for row in rows if row["role"] == "喂给主推"],
    }


def _daily_line_row(card: dict[str, Any]) -> dict[str, Any]:
    key = str(card.get("key") or "")
    note = LINE_NOTES.get(key, {"role": "观察线", "how": ""})
    return {
        "key": key,
        "label": card.get("label") or key,
        "method": card.get("method") or "",
        "role": note["role"],
        "how": note["how"],
        "pick5": _number_cells(card.get("pick5") or []),
        "pool12": _number_cells(card.get("pool12") or []),
        "metric_text": _metric_text(card.get("validation") or {}),
    }


def _two_lines(daily: dict[str, Any]) -> list[dict[str, Any]]:
    cards = cards_decision.line_cards(daily)
    rows = [_line_card(row) for row in cards if str(row.get("key")) in LINE_KEYS]
    return sorted(rows, key=lambda row: row["sort"])


def _line_card(row: dict[str, Any]) -> dict[str, Any]:
    key = str(row.get("key") or "")
    metric = row.get("validation") or {}
    return {
        "sort": 0 if key == "fusion" else 1,
        "key": key,
        "label": row.get("label") or key,
        "method": row.get("method") or "",
        "pick5": _number_cells(row.get("pick5") or []),
        "pool12": _number_cells(row.get("pool12") or []),
        "pick5_copy_text": _copy_text(row.get("pick5") or []),
        "pool12_copy_text": _copy_text(row.get("pool12") or []),
        "metric": metric,
        "metric_text": _metric_text(metric),
    }


def _kill_view(overlay: dict[str, Any], shadow_evidence: dict[str, Any]) -> dict[str, Any]:
    stats = overlay.get("negative_gate_stats") or {}
    current = overlay.get("current_overlay") or {}
    pool = current.get("negative_pool") or []
    pool_set = {int(number) for number in pool}
    outer = sorted(
        {candidate for number in pool_set for candidate in (number - 1, number + 1) if 1 <= candidate <= 80}
        - pool_set
    )
    high_band = {int(cell["value"]) for cell in shadow_evidence.get("high_confidence_band") or []}
    confirmed_outer = sorted(set(outer) & high_band)
    return {
        "exists": bool(overlay.get("exists") and pool),
        "target_period": current.get("target_period") or "",
        "numbers": _number_cells(pool),
        "copy_text": _copy_text(pool),
        "outer_edges": _number_cells(outer),
        "outer_copy_text": _copy_text(outer),
        "confirmed_outer_edges": _number_cells(confirmed_outer),
        "stats": stats,
    }


def _rule_scope(daily: dict[str, Any]) -> dict[str, str]:
    target = daily.get("target") or {}
    latest = _latest_settled_row()
    return {
        "target_period": str(target.get("period") or ""),
        "target_date": str(target.get("date") or ""),
        "latest_settled_period": str(latest.get("period") or ""),
        "latest_settled_date": str(latest.get("date") or ""),
    }


def _latest_settled_row() -> dict[str, Any]:
    if not PREDICT_DATA.exists():
        return {}
    rows = json.loads(PREDICT_DATA.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        return {}
    settled = [row for row in rows if isinstance(row, dict) and row.get("numbers")]
    return settled[-1] if settled else {}


def _recent_trend(limit: int = 5) -> dict[str, Any]:
    rows = _predict_rows()
    settled = [row for row in rows if isinstance(row, dict) and row.get("numbers")]
    selected = settled[-limit:]
    start = len(settled) - len(selected)
    trend_rows = [
        _trend_row(row, settled[start + index - 1] if start + index > 0 else {})
        for index, row in enumerate(selected)
    ]
    hot = _trend_hot_numbers(selected)
    return {
        "exists": bool(trend_rows),
        "rows": trend_rows,
        "hot_numbers": hot,
        "period_range": [trend_rows[0]["period"], trend_rows[-1]["period"]] if trend_rows else [],
    }


def _predict_rows() -> list[dict[str, Any]]:
    if not PREDICT_DATA.exists():
        return []
    rows = json.loads(PREDICT_DATA.read_text(encoding="utf-8"))
    return rows if isinstance(rows, list) else []


def _trend_row(row: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    numbers = [int(value) for value in row.get("numbers") or []]
    previous_set = {int(value) for value in previous.get("numbers") or []}
    odd_count = sum(value % 2 for value in numbers)
    low_count = sum(value <= 40 for value in numbers)
    repeat_numbers = sorted(set(numbers) & previous_set)
    repeat_set = set(repeat_numbers)
    number_set = set(numbers)
    return {
        "period": str(row.get("period") or ""),
        "date": str(row.get("date") or ""),
        "numbers": _number_cells(numbers, repeat_numbers),
        "grid_cells": [
            {"value": f"{value:02d}", "hit": value in number_set, "repeat": value in repeat_set}
            for value in TREND_NUMBER_RANGE
        ],
        "repeat_numbers": _number_cells(repeat_numbers),
        "repeat_count": len(repeat_numbers),
        "odd_even": f"{odd_count}:{len(numbers) - odd_count}",
        "low_high": f"{low_count}:{len(numbers) - low_count}",
        "sum": sum(numbers),
    }


def _trend_hot_numbers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[int, int] = {}
    for row in rows:
        for value in row.get("numbers") or []:
            number = int(value)
            counts[number] = counts.get(number, 0) + 1
    return [
        {"value": f"{number:02d}", "count": count}
        for number, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= 2
    ][:12]


def _metric_text(metric: dict[str, Any]) -> str:
    text = (
        f"avg={float(metric.get('avg') or 0):.3f} "
        f"ge5={metric.get('ge5') or 0} ge4={metric.get('ge4') or 0} ge3={metric.get('ge3') or 0}"
    )
    if "lift_vs_random" in metric:
        p_value = metric.get("p_one_sided")
        text += f" lift={float(metric.get('lift_vs_random') or 0):+.3f} p={float(p_value if p_value is not None else 1):.3f}"
    return text


def _number_cells(values: Any, hits: Any = ()) -> list[dict[str, Any]]:
    hit_set = {int(value) for value in hits} if hits else set()
    if not isinstance(values, list):
        return []
    return [{"value": f"{int(value):02d}", "hit": int(value) in hit_set} for value in values]


def _copy_text(values: Any) -> str:
    if not isinstance(values, list):
        return ""
    return " ".join(f"{int(value):02d}" for value in values)
