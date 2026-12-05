"""Pairwise ticket verifier with pattern-aware candidate features."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

from co_data_mingpan.evaluation.expanded_ticket_pool import CandidatePoolConfig, CandidateTicket, build_period_candidate_pool
from co_data_mingpan.evaluation.roi import BASE_STAKE, PAYOUT_TABLES
from co_data_mingpan.evaluation.ticket_pattern_mining import build_co_occurrence_tables, ticket_pattern_features
from co_data_mingpan.predict.ticket_feature_index import FEATURE_INDEX, PATTERN_KEYS, SOURCE_KEYS
from co_data_mingpan.predict.pairwise_scoring import (
    make_classifier,
    pairwise_dataset,
    score_period,
    walk_forward_pairwise,
)

LIFT_ABLATION_KEYS: tuple[str, ...] = PATTERN_KEYS + ("source_pair_lift", "source_hub_anchored")

DEFAULT_HISTORY = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_PATTERN_DIR = ROOT / "reports" / "experiments" / "v66_pattern_mining_20260520"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "pairwise_ticket_verifier_manual"
PLAY = "xuan5"
POLICY_BASELINES = ("raw_top5", "top3_fill2")
UNRANKED_POSITION = 80


@dataclass(frozen=True)
class PairwiseVerifierConfig:
    history_path: Path
    base_events: Path
    residual_memory: Path
    policy_rows: Path
    pattern_mining_dir: Path
    output_dir: Path
    warmup_periods: int = 60
    refit_every: int = 20
    multiplier: int = 5
    last_windows: tuple[int, ...] = (60, 120, 240)
    classifier_seed: int = 42
    candidate_pool_config: CandidatePoolConfig = field(default_factory=CandidatePoolConfig)
    max_pairs_per_period: int = 500
    fallback_policy: str = "top3_fill2"
    gate_grid: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
    abstain_calibration_path: Path | None = None
    topk_size: int = 10
    ablate_lift: bool = False
    dbscan_negative_gate: bool = False
    dbscan_gate_report: Path | None = None
    classifier_family: str = "histgbm"


@dataclass(frozen=True)
class PeriodFeatureContext:
    period: str
    rank_map: Mapping[int, int]
    residual_rankings: Sequence[Sequence[int]]
    pattern_tables: Any
    cadence: Mapping[str, float]


def run(config: PairwiseVerifierConfig) -> dict[str, Any]:
    started = time.time()
    history = load_history(config.history_path)
    events = load_events(config.base_events)
    residual_memory = load_residual_memory(config.residual_memory)
    rows = load_rows(config.policy_rows)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    by_period = group_by_period(rows)
    actual_by_period = {str(row["period"]): set(row["numbers"]) for row in history}
    candidates = build_candidates(periods, residual_memory, by_period, actual_by_period, config)
    evaluations = evaluate_candidates(candidates, actual_by_period, config.multiplier)
    features = compute_all_features(periods, candidates, evaluations, events, residual_memory, by_period, history, config)
    scores, training_pairs = walk_forward_pairwise(periods, candidates, features, evaluations, config)
    decisions = pick_decisions(periods, candidates, scores, by_period, config)
    verifier_rows = build_verifier_rows(periods, decisions, by_period, actual_by_period, config.multiplier)
    metrics = metrics_payload(verifier_rows, by_period, periods, config)
    verdict = verdict_payload(metrics)
    payload = {
        "component": "pairwise_ticket_verifier",
        "config": report_config(config),
        "feature_index": list(FEATURE_INDEX),
        "candidate_pool_summary": pool_summary(candidates),
        "training_pairs_total": training_pairs,
        "training_seconds": round(time.time() - started, 3),
        "decisions": decisions,
        "metrics": metrics,
        "verdict": verdict,
        "permutation_null_check": None,
    }
    write_outputs(payload, verifier_rows, config.output_dir)
    return payload


def load_history(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted(({"period": str(row["period"]), "numbers": sorted(map(int, row["numbers"]))} for row in data), key=lambda row: int(row["period"]))


def load_events(path: Path) -> dict[str, list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["period"]): full_ranking(row["generated_order"]) for row in data["recent_examples"]}


def load_residual_memory(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"expected rows list at {path}")
    return data


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["period"]), {})[str(row["policy"])] = dict(row)
    return grouped


def build_candidates(
    periods: Sequence[str],
    residual_memory: Mapping[str, Any],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    actual_by_period: Mapping[str, set[int]],
    config: PairwiseVerifierConfig,
) -> dict[str, tuple[CandidateTicket, ...]]:
    out = {}
    history_periods = sorted(actual_by_period, key=int)
    if config.dbscan_negative_gate:
        from co_data_mingpan.sources.negative_pool import blocked_map

        blocked = blocked_map(
            periods,
            history_path=config.history_path,
            gate_report=config.dbscan_gate_report or DEFAULT_DBSCAN_GATE_REPORT,
        )
    else:
        blocked = {}
    for period in periods:
        idx = history_periods.index(period)
        rolling = build_co_occurrence_tables([actual_by_period[p] for p in history_periods[max(0, idx - 60) : idx]], triple_top_k=0)
        out[period] = build_period_candidate_pool(
            period=period,
            residual_aug_top20=residual_memory["historical_rankings_by_period"][period][0],
            source_gate_top20=residual_memory["historical_rankings_by_period"][period][1],
            past_hit4plus_tickets=past_hit4plus_tickets(by_period, period, config.candidate_pool_config.cadence_lookback),
            pattern_tables=rolling,
            config=config.candidate_pool_config,
            blocked_numbers=blocked.get(period),
        )
    return out


DEFAULT_DBSCAN_GATE_REPORT = ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json"


def past_hit4plus_tickets(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], period: str, lookback: int) -> list[tuple[int, ...]]:
    periods = sorted((p for p in by_period if int(p) < int(period)), key=int)[-int(lookback):]
    tickets = []
    for past in periods:
        for row in by_period[past].values():
            if int(row["hits"]) >= 4:
                tickets.append(tuple(int(n) for n in row["ticket"]))
    return tickets


def evaluate_candidates(
    candidates: Mapping[str, Sequence[CandidateTicket]],
    actual_by_period: Mapping[str, set[int]],
    multiplier: int,
) -> dict[str, dict[tuple[int, ...], dict[str, Any]]]:
    out: dict[str, dict[tuple[int, ...], dict[str, Any]]] = {}
    for period, items in candidates.items():
        out[period] = {item.ticket: evaluate_ticket(period, item.ticket, actual_by_period[period], multiplier) for item in items}
    return out


def evaluate_ticket(period: str, ticket: Sequence[int], actual: set[int], multiplier: int) -> dict[str, Any]:
    hits = len(set(ticket) & actual)
    gross = float(PAYOUT_TABLES[PLAY].get(hits, 0.0) * int(multiplier))
    stake = float(BASE_STAKE * int(multiplier))
    hit5_gross = float(PAYOUT_TABLES[PLAY][5] * int(multiplier)) if hits == 5 else 0.0
    return {
        "period": period,
        "ticket": tuple(ticket),
        "hits": hits,
        "stake": stake,
        "gross_prize": gross,
        "net_profit": gross - stake,
        "hit5_gross": hit5_gross,
        "net_profit_no_hit5": gross - hit5_gross - stake,
    }


def compute_all_features(
    periods: Sequence[str],
    candidates: Mapping[str, Sequence[CandidateTicket]],
    evaluations: Mapping[str, Mapping[tuple[int, ...], Mapping[str, Any]]],
    events: Mapping[str, Sequence[int]],
    residual_memory: Mapping[str, Any],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    history: Sequence[Mapping[str, Any]],
    config: PairwiseVerifierConfig,
) -> dict[str, dict[tuple[int, ...], list[float]]]:
    actual_by_period = {str(row["period"]): set(row["numbers"]) for row in history}
    all_periods = sorted(actual_by_period, key=int)
    result = {}
    for period in periods:
        idx = all_periods.index(period)
        tables = build_co_occurrence_tables([actual_by_period[p] for p in all_periods[max(0, idx - 120) : idx]], triple_top_k=1000)
        context = build_feature_context(period, events, residual_memory, by_period, tables)
        result[period] = {}
        for item in candidates[period]:
            feats = feature_dict_from_context(item, context)
            if config.ablate_lift:
                for key in LIFT_ABLATION_KEYS:
                    feats[key] = 0.0
            result[period][item.ticket] = [float(feats[key]) for key in FEATURE_INDEX]
    return result


def build_feature_context(
    period: str,
    events: Mapping[str, Sequence[int]],
    residual_memory: Mapping[str, Any],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    tables: Any,
) -> PeriodFeatureContext:
    """Assemble the period's feature inputs.

    ``events[period]`` is the upstream ranking the base-events producer published
    for that period — real for settled and open periods alike. ``by_period`` is
    read only for periods strictly before ``period`` (cadence), so an unsettled
    target needs no policy row of its own.
    """
    return PeriodFeatureContext(
        period=period,
        rank_map={number: index + 1 for index, number in enumerate(events[period])},
        residual_rankings=residual_memory["historical_rankings_by_period"][period],
        pattern_tables=tables,
        cadence=cadence_features(period, by_period),
    )


def feature_dict_from_context(
    item: CandidateTicket,
    context: PeriodFeatureContext,
) -> dict[str, float]:
    ticket = tuple(item.ticket)
    base = ticket_shape_features(ticket)
    base.update(upstream_rank_features(ticket, context.rank_map))
    base.update(residual_memory_features(ticket, context.residual_rankings))
    base.update(ticket_pattern_features(ticket, tables=context.pattern_tables, last60_hit4plus_tickets=()))
    base.update(context.cadence)
    base.update(source_features(item.source_layer))
    return base


def ticket_shape_features(ticket: Sequence[int]) -> dict[str, float]:
    """Geometry of the five numbers themselves — identical before and after a draw."""
    return {
        "zone_score": float(len({(int(n) - 1) // 10 for n in ticket})),
        "odd_even_score": float(abs(sum(int(n) % 2 for n in ticket) - 2.5)),
        "span_score": float(max(ticket) - min(ticket)),
        "tail_score": float(len({int(n) % 10 for n in ticket})),
    }


def upstream_rank_features(ticket: Sequence[int], rank_map: Mapping[int, int]) -> dict[str, float]:
    """Where the ticket's numbers sit in the period's upstream ranking.

    ``positions`` follows the ticket's ascending number order, so the low3/low4
    cuts take the three and four numerically smallest numbers, not the best ranked.
    """
    positions = [float(rank_map.get(int(n), UNRANKED_POSITION)) for n in ticket]
    reciprocal_ranks = [1.0 / position for position in positions]
    return {
        "rank_sum": float(sum(positions)),
        "rank_product": float(np.prod(positions)),
        "anchor_count": float(sum(position <= 5 for position in positions)),
        "front5_count": float(sum(position <= 5 for position in positions)),
        "backfill_count": float(sum(position > 12 for position in positions)),
        "reciprocal_rank_sum": float(sum(reciprocal_ranks)),
        "reciprocal_rank_sum_low3": float(sum(reciprocal_ranks[:3])),
        "reciprocal_rank_sum_low4": float(sum(reciprocal_ranks[:4])),
        "reciprocal_rank_product": float(np.prod(reciprocal_ranks)),
    }


def residual_memory_features(ticket: Sequence[int], rankings: Sequence[Sequence[int]]) -> dict[str, float]:
    values = set(ticket)
    aug = list(rankings[0])
    under = list(rankings[2]) if len(rankings) > 2 else []
    return {
        "residual_aug20_overlap": float(len(values & set(aug[:20]))),
        "residual_aug5_overlap": float(len(values & set(aug[:5]))),
        "residual_underpredicted_overlap": float(len(values & set(under))),
    }


def cadence_features(period: str, by_period: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, float]:
    previous = sorted((p for p in by_period if int(p) < int(period)), key=int)[-60:]
    return {
        "period_top3_fill2_last60_block5_wilson_lb": block5_lb([by_period[p]["top3_fill2"] for p in previous]),
        "period_raw_top5_last60_block5_wilson_lb": block5_lb([by_period[p]["raw_top5"] for p in previous]),
        "period_top3_fill2_last60_hit4_count": float(sum(int(by_period[p]["top3_fill2"]["hits"]) >= 4 for p in previous)),
        "period_raw_top5_last60_hit4_count": float(sum(int(by_period[p]["raw_top5"]["hits"]) >= 4 for p in previous)),
    }


def source_features(layer: str) -> dict[str, float]:
    return {key: 1.0 if key == f"source_{layer}" else 0.0 for key in SOURCE_KEYS}


def pick_decisions(periods: Sequence[str], candidates: Mapping[str, Sequence[CandidateTicket]], scores: Mapping[str, Mapping[tuple[int, ...], float]], by_period: Mapping[str, Any], config: PairwiseVerifierConfig) -> list[dict[str, Any]]:
    decisions = []
    for idx, period in enumerate(periods):
        period_scores = scores[period]
        ranked = sorted(period_scores.items(), key=lambda item: item[1], reverse=True)
        if idx < config.warmup_periods:
            ticket = tuple(by_period[period][config.fallback_policy]["ticket"])
            score = 0.0
        else:
            ticket, score = ranked[0]
        median = statistics.median(period_scores.values()) if period_scores else 0.0
        top = candidate_by_ticket(candidates[period], ticket)
        decisions.append({"period": period, "ticket": list(ticket), "verifier_score": float(score), "score_median": float(median), "source_layer": top.source_layer, "abstain": False, "top_k": topk_payload(ranked, candidates[period], k=config.topk_size)})
    return decisions


def candidate_by_ticket(items: Sequence[CandidateTicket], ticket: Sequence[int]) -> CandidateTicket:
    key = tuple(ticket)
    for item in items:
        if item.ticket == key:
            return item
    return CandidateTicket(ticket=key, source_layer="baseline", sampling_weight=1.0)


def topk_payload(ranked: Sequence[tuple[tuple[int, ...], float]], items: Sequence[CandidateTicket], k: int = 10) -> list[dict[str, Any]]:
    return [{"ticket": list(ticket), "score": float(score), "source_layer": candidate_by_ticket(items, ticket).source_layer} for ticket, score in ranked[:k]]


def build_verifier_rows(periods: Sequence[str], decisions: Sequence[Mapping[str, Any]], by_period: Mapping[str, Any], actual_by_period: Mapping[str, set[int]], multiplier: int) -> list[dict[str, Any]]:
    rows = []
    by_decision = {row["period"]: row for row in decisions}
    for period in periods:
        rows.extend(dict(row) for row in by_period[period].values())
        decision = by_decision[period]
        rows.append(row_from_ticket(period, "ml_verifier", decision["ticket"], actual_by_period[period], multiplier, decision["verifier_score"]))
    return rows


def row_from_ticket(period: str, policy: str, ticket: Sequence[int], actual: set[int], multiplier: int, score: float) -> dict[str, Any]:
    ev = evaluate_ticket(period, tuple(ticket), actual, multiplier)
    return {**ev, "policy": policy, "score": round(float(score), 6), "features": {}}


def metrics_payload(rows: Sequence[Mapping[str, Any]], by_period: Mapping[str, Any], periods: Sequence[str], config: PairwiseVerifierConfig) -> dict[str, Any]:
    by_policy = group_rows_by_policy(rows)
    metrics = {f"last{w}": {policy: policy_metrics(values[-w:]) for policy, values in by_policy.items()} for w in config.last_windows}
    return {"windows": metrics, "promotion_checks": promotion_checks(metrics)}


def group_rows_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["policy"]), []).append(row)
    for values in grouped.values():
        values.sort(key=lambda row: int(row["period"]))
    return grouped


def policy_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stake = sum(float(row["stake"]) for row in rows)
    gross = sum(float(row["gross_prize"]) for row in rows)
    hit5 = sum(float(row["hit5_gross"]) for row in rows)
    hits = [int(row["hits"]) for row in rows]
    return {"period_count": len(rows), "hit4plus_count": sum(h >= 4 for h in hits), "hit4_count": sum(h == 4 for h in hits), "roi_no5": ratio(gross - hit5 - stake, stake), "block5_wilson_lb": block5_lb(rows), "max_drawdown": max_drawdown(float(row["net_profit"]) for row in rows)}


def promotion_checks(metrics: Mapping[str, Any]) -> dict[str, Any]:
    last120 = metrics["last120"]
    last240 = metrics["last240"]
    last60 = metrics["last60"]
    ml = last120["ml_verifier"]
    top3 = last120["top3_fill2"]
    checks = {
        "block5_lb_plus_0p03": ml["block5_wilson_lb"] >= top3["block5_wilson_lb"] + 0.03,
        "roi_no5_not_worse_0p05": ml["roi_no5"] >= top3["roi_no5"] - 0.05,
        "last240_hit4_not_worse_2": last240["ml_verifier"]["hit4_count"] >= last240["top3_fill2"]["hit4_count"] - 2,
        "drawdown_not_worse_100": ml["max_drawdown"] <= top3["max_drawdown"] + 100,
        "last60_roi_no5_floor": last60["ml_verifier"]["roi_no5"] >= -0.20,
        "adjusted_p_value_placeholder": False,
    }
    return {"passed": sum(bool(v) for v in checks.values()), "checks": checks}


def verdict_payload(metrics: Mapping[str, Any]) -> dict[str, Any]:
    passed = int(metrics["promotion_checks"]["passed"])
    if passed >= 6:
        verdict = "ml_verifier_promotion_candidate"
    elif passed >= 4:
        verdict = "ml_verifier_partial_improvement"
    else:
        verdict = "pairwise_verifier_did_not_break_ceiling"
    return {"passed": passed, "total": 6, "verdict": verdict}


def write_outputs(payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ticket_verifier_report.json").write_text(json_dumps(payload), encoding="utf-8")
    (output_dir / "ticket_verifier_rows.json").write_text(json_dumps(list(rows)), encoding="utf-8")
    (output_dir / "ticket_verifier_summary.md").write_text(markdown(payload), encoding="utf-8")
    (output_dir / "ticket_verifier_decision.json").write_text(json_dumps(payload["decisions"][-1]), encoding="utf-8")


def pool_summary(candidates: Mapping[str, Sequence[CandidateTicket]]) -> dict[str, Any]:
    sizes = [len(values) for values in candidates.values()]
    return {"avg_size": round(float(statistics.mean(sizes)), 4), "min_size": min(sizes), "max_size": max(sizes)}


def report_config(config: PairwiseVerifierConfig) -> dict[str, Any]:
    return {"history_path": str(config.history_path), "base_events": str(config.base_events), "residual_memory": str(config.residual_memory), "policy_rows": str(config.policy_rows), "pattern_mining_dir": str(config.pattern_mining_dir), "warmup_periods": config.warmup_periods, "refit_every": config.refit_every, "max_pairs_per_period": config.max_pairs_per_period, "ablate_lift": bool(config.ablate_lift), "lift_ablation_keys": list(LIFT_ABLATION_KEYS) if config.ablate_lift else []}


def full_ranking(values: Sequence[int]) -> list[int]:
    seen = []
    used = set()
    for number in values:
        value = int(number)
        if value not in used:
            seen.append(value)
            used.add(value)
    seen.extend(number for number in range(1, 81) if number not in used)
    return seen


def ratio(num: float, denom: float) -> float:
    return round(float(num) / float(denom), 6) if denom else 0.0


def jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    left, right = set(a), set(b)
    return len(left & right) / len(left | right)


def block5_lb(rows: Sequence[Mapping[str, Any]]) -> float:
    blocks = len(rows) // 5
    if blocks <= 0:
        return 0.0
    successes = sum(1 for idx in range(blocks) if max(int(row["hits"]) >= 4 for row in rows[5 * idx : 5 * idx + 5]))
    p = successes / blocks
    z = 1.959963984540054
    denom = 1.0 + z * z / blocks
    centre = (p + z * z / (2 * blocks)) / denom
    half = (z / denom) * ((p * (1 - p) / blocks + z * z / (4 * blocks * blocks)) ** 0.5)
    return round(max(0.0, centre - half), 6)


def max_drawdown(values: Sequence[float]) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(worst, 6)


def markdown(payload: Mapping[str, Any]) -> str:
    checks = payload["metrics"]["promotion_checks"]
    lines = ["# Pairwise Ticket Verifier", "", f"verdict: `{payload['verdict']['verdict']}`", f"candidate_pool_avg: `{payload['candidate_pool_summary']['avg_size']}`", f"training_pairs_total: `{payload['training_pairs_total']}`", "", "## Promotion Checks", ""]
    for key, value in checks["checks"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines).rstrip() + "\n"


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> PairwiseVerifierConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--base-events", type=Path, required=True)
    parser.add_argument("--residual-memory", type=Path, required=True)
    parser.add_argument("--policy-rows", type=Path, required=True)
    parser.add_argument("--pattern-mining-dir", type=Path, default=ROOT / "reports" / "experiments" / "v66_pattern_mining_20260520")
    parser.add_argument("--abstain-calibration", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-pairs-per-period", type=int, default=500)
    parser.add_argument("--topk-size", type=int, default=10, help="how many top-scored candidates to persist per period (default 10)")
    parser.add_argument("--pool-target-size", type=int, default=90, help="CandidatePoolConfig.target_size (default 90)")
    parser.add_argument("--pool-layer-residual-aug", type=int, default=40)
    parser.add_argument("--pool-layer-source-gate", type=int, default=15)
    parser.add_argument("--pool-layer-cadence", type=int, default=10)
    parser.add_argument("--pool-layer-pair-lift", type=int, default=20)
    parser.add_argument("--pool-layer-hub-anchored", type=int, default=10)
    parser.add_argument("--ablate-lift", action="store_true", help="zero PATTERN + source_pair_lift + source_hub_anchored features for ablation experiment")
    parser.add_argument("--classifier-family", type=str, default="histgbm", choices=("histgbm", "logistic", "mlp"), help="pairwise classifier family (B1 architecture isolation)")
    args = parser.parse_args(argv)
    pool_cfg = CandidatePoolConfig(
        target_size=int(args.pool_target_size),
        layer_residual_aug=int(args.pool_layer_residual_aug),
        layer_source_gate=int(args.pool_layer_source_gate),
        layer_cadence=int(args.pool_layer_cadence),
        layer_pair_lift=int(args.pool_layer_pair_lift),
        layer_hub_anchored=int(args.pool_layer_hub_anchored),
    )
    return PairwiseVerifierConfig(history_path=args.history, base_events=args.base_events, residual_memory=args.residual_memory, policy_rows=args.policy_rows, pattern_mining_dir=args.pattern_mining_dir, output_dir=args.output_dir, max_pairs_per_period=int(args.max_pairs_per_period), abstain_calibration_path=args.abstain_calibration, topk_size=int(args.topk_size), candidate_pool_config=pool_cfg, ablate_lift=bool(args.ablate_lift), classifier_family=str(args.classifier_family))


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload["verdict"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
