"""Shadow evidence for the user-shaped six-number ticket policy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline import (
    shadow_evidence_models,
    ticket_policy_domain,
    ticket_policy_flow,
    ticket_policy_rank_audit,
    ticket_policy_sources,
)
from co_data_mingpan.anchor_pipeline.shadow_evidence_models import (
    AnchorConfirmation,
    AnchorSet,
    CandidateView,
    GateContext,
    PayloadInputs,
)
from co_data_mingpan.anchor_pipeline.ticket_policy_report import write_outputs
from co_data_mingpan.anchor_pipeline.ticket_policy_domain import (
    anchor_band,
    anchor_region_hits,
    avg,
    copy_text,
    hit_count,
    normalize_ticket,
)
from co_data_mingpan.anchor_pipeline.ticket_policy_sources import (
    SourcePools,
    load_archived_pools,
    load_current_pools,
)
from co_data_mingpan.evaluation.evidence_gate import current_commit_sha
from co_data_mingpan.evaluation.lockbox_gateway import load_research_history
from co_data_mingpan.evaluation.policy_forward_registry import (
    PolicyForwardRegistry,
    fingerprint_files,
)
from co_data_mingpan.evaluation.ticket_policy_evidence import (
    POLICY_ID,
    build_ticket_evidence,
)
from co_data_mingpan.reports.daily import combine_production_gate
from co_data_mingpan.sources.negative_pool import compute_from_live

ROOT = Path(__file__).resolve().parents[3]
REPORT_BASENAME = "shadow_evidence_report"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "shadow_evidence"
DEFAULT_FOCUSED_ANCHOR = ROOT / "reports" / "focused_anchor_model" / "focused_anchor_model.json"
TICKET_SIZE = 5
ANCHOR_COUNT = 2
FUSION_DEEP_START = 5
RECENT_ROWS_LIMIT = 12
DEFAULT_LOCKBOX_AUDIT = ROOT / "reports" / "audit" / "evidence_lockbox.jsonl"
DEFAULT_FORWARD_REGISTRY_ROOT = ROOT / "reports" / "forward_registry"
RULE_MODULES = (
    sys.modules[__name__],
    shadow_evidence_models,
    ticket_policy_domain,
    ticket_policy_flow,
    ticket_policy_sources,
)
RULE_FILES = tuple(Path(module.__file__).resolve() for module in RULE_MODULES)


@dataclass(frozen=True)
class Config:
    history_path: Path
    archive_root: Path
    latest_daily: Path
    latest_residual: Path
    focused_anchor_report: Path
    output_dir: Path
    publish_fixed: bool
    archive_current: bool
    lockbox_audit: Path
    forward_registry_root: Path

def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    payload = run(config)
    write_outputs(config.output_dir, payload)
    if config.publish_fixed and config.output_dir.resolve() != DEFAULT_OUTPUT_DIR.resolve():
        write_outputs(DEFAULT_OUTPUT_DIR, payload)
    if config.archive_current:
        period = str((payload.get("current") or {}).get("period") or "")
        if not period:
            raise ValueError("ticket-policy current period is required for --archive-current")
        write_outputs(config.archive_root / period, payload)
    register_current_forecast(config, payload)
    print(json.dumps(payload["current"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Ticket-policy shadow evidence")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--latest-daily", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    parser.add_argument("--latest-residual", type=Path, default=ROOT / "reports" / "fusion_meta_experiment" / "keno8_residual_attention_model.json")
    parser.add_argument("--focused-anchor-report", type=Path, default=DEFAULT_FOCUSED_ANCHOR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--publish-fixed", action="store_true")
    parser.add_argument("--archive-current", action="store_true")
    parser.add_argument("--lockbox-audit", type=Path, default=DEFAULT_LOCKBOX_AUDIT)
    parser.add_argument("--forward-registry-root", type=Path, default=DEFAULT_FORWARD_REGISTRY_ROOT)
    args = parser.parse_args(argv)
    return Config(
        history_path=args.history,
        archive_root=args.archive_root,
        latest_daily=args.latest_daily,
        latest_residual=args.latest_residual,
        focused_anchor_report=args.focused_anchor_report,
        output_dir=args.output_dir,
        publish_fixed=bool(args.publish_fixed),
        archive_current=bool(args.archive_current),
        lockbox_audit=args.lockbox_audit,
        forward_registry_root=args.forward_registry_root,
    )


def run(config: Config) -> dict[str, Any]:
    started = time.time()
    daily = read_json(config.latest_daily)
    read_gate(daily, evidence_status="shadow", evidence_period=_daily_target_period(daily))
    research_history = load_research_history(
        config.history_path,
        experiment_id=POLICY_ID,
        audit_log=config.lockbox_audit,
    )
    actual_by_period = research_history.development_actuals()
    focused_anchor = read_json(config.focused_anchor_report)
    rows = evaluate_rows(config, actual_by_period, focused_anchor)
    current = current_view(config, focused_anchor, actual_by_period)
    flow_config = ticket_policy_flow.EnrichmentConfig(
        config.archive_root,
        actual_by_period,
        compute_from_live,
    )
    enriched = ticket_policy_flow.enrich_rows([*rows, current], flow_config)
    rows, current = enriched[:-1], enriched[-1]
    rules_fingerprint = fingerprint_files(RULE_FILES, root=ROOT)
    registry = PolicyForwardRegistry(
        root=config.forward_registry_root,
        policy_id=POLICY_ID,
        rules_fingerprint=rules_fingerprint,
        rules_frozen_at=current_commit_sha(),
    )
    registered_actuals = research_history.actuals_for_preregistered(
        registry.forecast_periods(),
        policy_id=POLICY_ID,
    )
    registry.settle(registered_actuals)
    evidence = build_ticket_evidence(
        epoch=registry.epoch,
        current_rules_fingerprint=rules_fingerprint,
        development_periods=research_history.development_periods,
        holdout_periods=research_history.locked_periods,
        settlements=registry.settled_records(),
    )
    audit = ticket_policy_rank_audit.build(config.archive_root, actual_by_period)
    gate = read_gate(
        daily,
        evidence_status=evidence.decision.status,
        evidence_period=str(current.get("period") or ""),
    )
    return build_payload(
        config,
        PayloadInputs(
            focused_anchor=focused_anchor,
            rows=rows,
            current=current,
            started=started,
            rank_audit=audit,
            gate=gate,
            evidence=evidence,
            research_history=research_history,
        ),
    )


def register_current_forecast(config: Config, payload: Mapping[str, Any]) -> None:
    rules_fingerprint = fingerprint_files(RULE_FILES, root=ROOT)
    registry = PolicyForwardRegistry(
        root=config.forward_registry_root,
        policy_id=POLICY_ID,
        rules_fingerprint=rules_fingerprint,
        rules_frozen_at=current_commit_sha(),
    )
    current = payload.get("current") or {}
    flow = current.get("user_flow") or {}
    registry.register_forecast(str(current.get("period") or ""), flow.get("seed_ticket") or [])


def _daily_target_period(daily: Mapping[str, Any]) -> str:
    target = daily.get("target") or {}
    return str(target.get("period") or "")


def evaluate_rows(
    config: Config,
    actual_by_period: Mapping[str, set[int]],
    focused_anchor: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for anchors in historical_anchors(focused_anchor):
        if anchors.period not in actual_by_period:
            continue
        pools = load_archived_pools(config.archive_root, anchors.period)
        rows.append(evaluate_period(pools, anchors, actual_by_period[anchors.period]))
    return rows


def current_view(
    config: Config,
    focused_anchor: Mapping[str, Any],
    actual_by_period: Mapping[str, set[int]],
) -> dict[str, Any]:
    pools = load_current_pools(config.latest_daily, config.latest_residual)
    anchors = current_anchors(focused_anchor)
    if anchors.period != pools.period:
        raise ValueError(f"ticket-policy target mismatch: focused_anchor={anchors.period} daily={pools.period}")
    actual = actual_by_period.get(pools.period)
    return evaluate_period(pools, anchors, actual)


def evaluate_period(pools: SourcePools, anchors: AnchorSet, actual: set[int] | None) -> dict[str, Any]:
    primary, candidates = build_primary_ticket(pools, anchors.anchors)
    confirmations = anchor_confirmations(pools, anchors.anchors, primary)
    hedge = build_hedge_ticket(primary, anchors.anchors, confirmations)
    row = {
        "period": pools.period,
        "date": pools.date,
        "source": pools.source,
        "anchors": list(anchors.anchors),
        "anchor_band": list(anchor_band(anchors.anchors)),
        "confirmations": [confirmation_payload(item) for item in confirmations],
        "primary_ticket": list(primary),
        "primary_copy_text": copy_text(primary),
        "hedge_ticket": list(hedge),
        "hedge_copy_text": copy_text(hedge),
        "fusion_pool12": list(pools.fusion_pool12),
        "fusion_pick5": list(pools.fusion_pick5),
        "mingpan_pool12": list(pools.mingpan_pool12),
        "data_pool12": list(pools.data_pool12),
        "residual_pick5": list(pools.residual_pick5),
        "residual_pool12": list(pools.residual_pool12),
        "deep_candidates": [candidate_payload(candidate) for candidate in candidates],
    }
    if actual is not None:
        row["actual"] = sorted(actual)
        row["primary_hits"] = hit_count(primary, actual)
        row["primary_hit_numbers"] = sorted(set(primary) & actual)
        row["hedge_hits"] = hit_count(hedge, actual)
        row["hedge_hit_numbers"] = sorted(set(hedge) & actual)
        row["pair_best_hits"] = max(row["primary_hits"], row["hedge_hits"])
        row["pair_union_hits"] = hit_count((*primary, *hedge), actual)
        row["anchor_region_hits"] = anchor_region_hits(anchors.anchors, actual)
        row["fusion_pool_hits"] = hit_count(pools.fusion_pool12, actual)
    return row


def build_primary_ticket(pools: SourcePools, anchors: Sequence[int]) -> tuple[tuple[int, ...], list[CandidateView]]:
    anchor_tuple = normalize_ticket(anchors, ANCHOR_COUNT, "ticket-policy anchors")
    selected = list(anchor_tuple)
    used = set(selected)
    candidates = candidate_views(pools)
    for predicate in (lambda item: item.data, lambda item: item.residual, lambda item: True):
        for item in candidates:
            if len(selected) >= TICKET_SIZE:
                break
            if item.number in used or not predicate(item):
                continue
            selected.append(item.number)
            used.add(item.number)
        if len(selected) >= TICKET_SIZE:
            break
    if len(selected) != TICKET_SIZE:
        raise ValueError(f"ticket policy could not build a {TICKET_SIZE}-number ticket from fusion deep pool")
    selected_set = set(selected)
    marked = [
        CandidateView(
            item.number,
            item.position,
            item.number in selected_set and item.number not in anchor_tuple,
            item.data,
            item.residual,
            item.support,
        )
        for item in candidates
    ]
    return tuple(sorted(selected)), marked


def candidate_views(pools: SourcePools) -> list[CandidateView]:
    data = set(pools.data_pool12)
    residual = set(pools.residual_pool12)
    pool_sets = [set(pools.fusion_pool12), set(pools.mingpan_pool12), data, residual]
    output = []
    for index, number in enumerate(pools.fusion_pool12[FUSION_DEEP_START:], start=FUSION_DEEP_START + 1):
        output.append(
            CandidateView(
                number=number,
                position=index,
                selected=False,
                data=number in data,
                residual=number in residual,
                support=sum(number in pool for pool in pool_sets),
            )
        )
    return output


def build_hedge_ticket(
    primary: Sequence[int],
    anchors: Sequence[int],
    confirmations: Sequence[AnchorConfirmation],
) -> tuple[int, ...]:
    normalize_ticket(anchors, ANCHOR_COUNT, "ticket-policy anchors")
    replacements = {item.anchor: item.hedge_number for item in confirmations}
    output = [replacements.get(number, number) for number in primary]
    if len(set(output)) != TICKET_SIZE:
        raise ValueError(f"ticket-policy hedge ticket contains duplicate numbers: {output}")
    return tuple(sorted(output))


def anchor_confirmations(
    pools: SourcePools,
    anchors: Sequence[int],
    primary: Sequence[int],
) -> tuple[AnchorConfirmation, ...]:
    anchor_tuple = normalize_ticket(anchors, ANCHOR_COUNT, "ticket-policy anchors")
    blocked = set(primary) - set(anchor_tuple)
    used: set[int] = set()
    output = []
    for anchor in anchor_tuple:
        band = anchor_band((anchor,))
        fusion_zone = bool(set(band) & set(pools.fusion_pick5))
        residual_zone = bool(set(band) & set(pools.residual_pick5))
        hedge_number, hedge_score = best_hedge_neighbor(pools, anchor, blocked | used)
        used.add(hedge_number)
        output.append(
            AnchorConfirmation(
                anchor=anchor,
                band=band,
                level=confirmation_level(fusion_zone, residual_zone),
                fusion_zone=fusion_zone,
                residual_zone=residual_zone,
                fusion_exact=anchor in pools.fusion_pick5,
                residual_exact=anchor in pools.residual_pick5,
                hedge_number=hedge_number,
                hedge_score=hedge_score,
            )
        )
    return tuple(output)


def confirmation_level(fusion_zone: bool, residual_zone: bool) -> str:
    if fusion_zone and residual_zone:
        return "high"
    if fusion_zone or residual_zone:
        return "medium"
    return "low"


def best_hedge_neighbor(pools: SourcePools, anchor: int, used: set[int]) -> tuple[int, float]:
    options = [number for number in (anchor - 1, anchor + 1) if 1 <= number <= 80 and number not in used]
    if not options:
        raise ValueError(f"ticket-policy anchor {anchor} has no available hedge neighbor")
    number = max(options, key=lambda value: (hedge_score(pools, value), -value))
    return number, round(hedge_score(pools, number), 6)


def hedge_score(pools: SourcePools, number: int) -> float:
    return (
        3.0 * rank_decay(number, pools.fusion_pick5)
        + 2.0 * rank_decay(number, pools.residual_pick5)
        + rank_decay(number, pools.fusion_pool12)
        + 0.5 * rank_decay(number, pools.residual_pool12)
    )


def rank_decay(number: int, ranking: Sequence[int]) -> float:
    if number not in ranking:
        return 0.0
    return (len(ranking) - ranking.index(number)) / float(len(ranking))


def historical_anchors(focused_anchor: Mapping[str, Any]) -> list[AnchorSet]:
    strategy = best_top2_strategy(focused_anchor)
    top2 = ((focused_anchor.get("strategies") or {}).get(strategy) or {}).get("top2") or {}
    rows = top2.get("recent_rows") or []
    anchors = []
    for row in rows[-RECENT_ROWS_LIMIT:]:
        period = str(row.get("period") or "")
        values = tuple(int(item["number"]) for item in row.get("anchors") or [])
        anchors.append(AnchorSet(period, normalize_ticket(values, ANCHOR_COUNT, f"focused anchor {period}"), strategy))
    return anchors


def current_anchors(focused_anchor: Mapping[str, Any]) -> AnchorSet:
    recommendation = focused_anchor.get("recommendation") or {}
    current = recommendation.get("best_top2_current") or {}
    period = str(((focused_anchor.get("current") or {}).get("target_period")) or "")
    values = current.get("anchors") or []
    return AnchorSet(
        period,
        normalize_ticket(values, ANCHOR_COUNT, "focused anchor current"),
        best_top2_strategy(focused_anchor),
    )


def best_top2_strategy(focused_anchor: Mapping[str, Any]) -> str:
    strategy = str((focused_anchor.get("recommendation") or {}).get("best_top2_strategy") or "")
    if not strategy:
        raise ValueError("focused-anchor report missing recommendation.best_top2_strategy")
    return strategy


def read_gate(
    daily: Mapping[str, Any],
    *,
    evidence_status: str,
    evidence_period: str,
) -> GateContext:
    gate = daily.get("decision_gate")
    if not isinstance(gate, Mapping):
        raise ValueError("daily report missing decision_gate")
    target = daily.get("target")
    if not isinstance(target, Mapping) or not target.get("period"):
        raise ValueError("daily report missing target period")
    combined = combine_production_gate(
        gate,
        evidence_status=evidence_status,
        target_period=str(target["period"]),
        evidence_period=str(evidence_period),
    )
    return GateContext(
        ticket_mode=str(combined["ticket_mode"]),
        evidence_status=str(combined["evidence_status"]),
        target_period=str(combined["target_period"]),
        evidence_period=str(combined["evidence_period"]),
        period_matches=bool(combined["period_matches"]),
        failed_checks=tuple(str(value) for value in combined.get("failed_checks") or []),
    )


def build_payload(
    config: Config,
    inputs: PayloadInputs,
) -> dict[str, Any]:
    strategy = best_top2_strategy(inputs.focused_anchor)
    return {
        "component": REPORT_BASENAME,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - inputs.started, 3),
        "architecture": architecture(strategy),
        "data_scope": data_scope(config, inputs),
        "evidence_status": inputs.gate.evidence_status,
        "ticket_mode": inputs.gate.ticket_mode,
        "evidence": inputs.evidence.payload(),
        "gate_periods": {
            "target": inputs.gate.target_period,
            "evidence": inputs.gate.evidence_period,
            "matches": inputs.gate.period_matches,
            "failed_checks": list(inputs.gate.failed_checks),
        },
        "forward_periods_completed": len(inputs.evidence.record.forward_periods),
        "base_rank_audit": dict(inputs.rank_audit),
        "summary": summary(inputs.rows),
        "current": inputs.current,
        "rows": list(inputs.rows),
    }


def architecture(strategy: str) -> dict[str, Any]:
    return {
        "strategy": "anchor_user_neighbor_kill_edge_flow",
        "focused_anchor_strategy": strategy,
        "rule": [
            "focused-anchor top2 defines two anchor regions",
            "fusion and residual pick5 jointly confirm high-confidence regions",
            "primary pick5 plus a cold50 neighbor-of-consensus number forms seed6",
            "retain the first focused anchor, alternate four neighbor shifts, and drop one seed",
            "add one independent number from the DBSCAN kill ring at distance six",
            "DBSCAN is a soft anchor and does not ban shifted neighbors",
            "the upstream ranker remains a feature source, never the final direct-ticket rank",
        ],
    }


def data_scope(
    config: Config,
    inputs: PayloadInputs,
) -> dict[str, Any]:
    return {
        "history": str(config.history_path),
        "archive_root": str(config.archive_root),
        "focused_anchor_report": str(config.focused_anchor_report),
        "focused_anchor_generated_at": inputs.focused_anchor.get("generated_at") or "",
        "evaluation_periods": len(inputs.rows),
        "evaluation_range": [inputs.rows[0]["period"], inputs.rows[-1]["period"]] if inputs.rows else [],
        "current_target_period": inputs.current.get("period") or "",
        "current_target_date": inputs.current.get("date") or "",
        "research_trained_through": inputs.research_history.trained_through,
        "development_periods": len(inputs.research_history.development_periods),
        "lockbox_periods": len(inputs.research_history.locked_periods),
        "lockbox_range": [
            inputs.research_history.locked_periods[0],
            inputs.research_history.locked_periods[-1],
        ] if inputs.research_history.locked_periods else [],
        "history_data_sha256": inputs.research_history.data_sha,
    }


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    primary = [int(row.get("primary_hits") or 0) for row in rows]
    hedge = [int(row.get("hedge_hits") or 0) for row in rows]
    pair_best = [int(row.get("pair_best_hits") or 0) for row in rows]
    pair_union = [int(row.get("pair_union_hits") or 0) for row in rows]
    anchors = [int(row.get("anchor_region_hits") or 0) for row in rows]
    return {
        "n": len(rows),
        "avg_primary_hits": avg(primary),
        "avg_hedge_hits": avg(hedge),
        "avg_pair_ticket_hits": round(avg([*primary, *hedge]), 6),
        "avg_pair_union_hits": avg(pair_union),
        "avg_anchor_region_hits": avg(anchors),
        "ge3_primary": sum(value >= 3 for value in primary),
        "ge3_hedge": sum(value >= 3 for value in hedge),
        "ge3_any": sum(value >= 3 for value in pair_best),
        "ge4_any": sum(value >= 4 for value in pair_best),
        "ge5_any": sum(value >= 5 for value in pair_best),
        "zero_primary": sum(value == 0 for value in primary),
        "last6_primary_hits": primary[-6:],
        "last6_hedge_hits": hedge[-6:],
        "last6_anchor_region_hits": anchors[-6:],
        "user_flow": ticket_policy_flow.summary(rows),
    }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def candidate_payload(candidate: CandidateView) -> dict[str, Any]:
    return {
        "number": candidate.number,
        "position": candidate.position,
        "selected": candidate.selected,
        "data": candidate.data,
        "residual": candidate.residual,
        "support": candidate.support,
    }


def confirmation_payload(item: AnchorConfirmation) -> dict[str, Any]:
    return {
        "anchor": item.anchor,
        "band": list(item.band),
        "level": item.level,
        "fusion_zone": item.fusion_zone,
        "residual_zone": item.residual_zone,
        "fusion_exact": item.fusion_exact,
        "residual_exact": item.residual_exact,
        "hedge_number": item.hedge_number,
        "hedge_score": item.hedge_score,
    }


if __name__ == "__main__":
    raise SystemExit(main())
