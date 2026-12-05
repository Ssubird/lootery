"""Stage29: set-level ticket diagnostics for xuan5 policy research.

Stage29 answers a practical question left open by Stage26-28:

    If a ticket is a set, what metrics say the set is good before and after draw?

It consumes the Stage24 row cache only. It does not rebuild candidates or change
production flow. The report separates:

- realized set quality: no-hit5 ROI, hit4+, drawdown, regret;
- intrinsic set quality: consensus/rank/balance/probability features already
  stored on each Stage24 row;
- set dynamics: ticket turnover, entropy, repeat rate, and policy-pair overlap.

The Stage29 recommendation is a diagnostic cross-check. It should not override
Stage27/28 when those stages are present. Missing feature fields are fatal; they
are never silently replaced with zeros.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_STAGE27 = ROOT / "reports" / "experiments" / "v37_regime_detector_v2_20260517" / "stage27_regime_detector_v2_report.json"
DEFAULT_STAGE28 = ROOT / "reports" / "experiments" / "v38_online_expert_selector_20260517" / "stage28_online_expert_selector_report.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v39_set_ticket_metrics_20260517"
DEFAULT_POLICIES = (
    "raw_top5",
    "front8_top5",
    "top3_fill2",
    "top4_fill1",
    "poisson_ev",
    "hit4_stable",
    "anti_false_positive",
    "consensus_ticket",
)
WINDOWS = (30, 60, 120, 240)
KEY_POLICIES = ("raw_top5", "front8_top5", "top3_fill2")


@dataclass(frozen=True)
class Args:
    rows: Path
    stage27_report: Path | None
    stage28_report: Path | None
    output_dir: Path
    policies: tuple[str, ...]
    allow_missing_context: bool
    current_draw: str
    current_date: str


def read_json(path: Path, *, required: bool = True) -> Any:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"required Stage29 input does not exist: {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def need(row: Mapping[str, Any], key: str) -> Any:
    if key not in row:
        raise KeyError(f"row is missing required key {key!r}: {row}")
    return row[key]


def feature(row: Mapping[str, Any], key: str) -> float:
    features = row.get("features")
    if not isinstance(features, Mapping):
        raise KeyError(f"row is missing features mapping: {row}")
    if key not in features:
        raise KeyError(f"row features are missing required key {key!r}: {row}")
    return float(features[key])


def period_key(period: str) -> tuple[int, str]:
    try:
        return (int(period), period)
    except ValueError:
        return (0, period)


def ticket(row: Mapping[str, Any]) -> tuple[int, ...]:
    values = need(row, "ticket")
    if not isinstance(values, Sequence):
        raise TypeError(f"ticket must be a sequence: {values!r}")
    result = tuple(sorted(int(value) for value in values))
    if len(result) != 5 or len(set(result)) != 5:
        raise ValueError(f"xuan5 ticket must contain five unique numbers: {values!r}")
    return result


def net_no5(row: Mapping[str, Any]) -> float:
    return float(need(row, "gross_prize")) - float(need(row, "hit5_gross")) - float(need(row, "stake"))


def ratio(num: float, den: float) -> float:
    if den == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return round(float(num) / float(den), 6)


def max_drawdown(values: Iterable[float]) -> float:
    equity = peak = worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), 6)


def jaccard(left: Sequence[int], right: Sequence[int]) -> float:
    a = set(int(x) for x in left)
    b = set(int(x) for x in right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def turnover(left: Sequence[int], right: Sequence[int]) -> float:
    return 1.0 - jaccard(left, right)


def normalized_entropy(tickets: Sequence[Sequence[int]], universe: int = 80) -> float:
    counts = {number: 0 for number in range(1, universe + 1)}
    total = 0
    for values in tickets:
        for number in values:
            counts[int(number)] += 1
            total += 1
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        if count:
            p = count / total
            entropy -= p * math.log(p)
    return round(float(entropy / math.log(universe)), 6)


def group_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(need(row, "policy")), []).append(row)
    for values in grouped.values():
        values.sort(key=lambda row: period_key(str(need(row, "period"))))
    return grouped


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        period = str(need(row, "period"))
        policy = str(need(row, "policy"))
        bucket = grouped.setdefault(period, {})
        if policy in bucket:
            raise ValueError(f"duplicate row for period={period}, policy={policy}")
        bucket[policy] = row
    return grouped


def validate_rows(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> None:
    if not rows:
        raise ValueError("Stage29 rows input is empty")
    grouped = group_by_policy(rows)
    missing = [policy for policy in policies if policy not in grouped]
    if missing:
        raise KeyError(f"Stage29 requested policies not present in rows: {missing}")
    for row in rows[:20]:
        for key in ("period", "policy", "ticket", "stake", "gross_prize", "hit5_gross", "hits", "features"):
            need(row, key)
        ticket(row)


def last_rows(rows: Sequence[Mapping[str, Any]], window: int) -> list[Mapping[str, Any]]:
    if len(rows) < window:
        raise ValueError(f"policy has only {len(rows)} rows; cannot evaluate last{window}")
    return list(rows[-window:])


def set_window_metrics(rows: Sequence[Mapping[str, Any]], peers_by_period: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    tickets = [ticket(row) for row in rows]
    nets = [net_no5(row) for row in rows]
    stakes = [float(need(row, "stake")) for row in rows]
    hits = [int(need(row, "hits")) for row in rows]
    periods = [str(need(row, "period")) for row in rows]
    policy = str(need(rows[0], "policy"))
    total_stake = sum(stakes)
    consecutive_turnover = [turnover(tickets[i - 1], tickets[i]) for i in range(1, len(tickets))]
    exact_repeats = sum(tickets[i - 1] == tickets[i] for i in range(1, len(tickets)))
    peer_overlap: dict[str, list[float]] = {peer: [] for peer in KEY_POLICIES if peer != policy}
    for period, values in zip(periods, tickets):
        peer_rows = peers_by_period[period]
        for peer in peer_overlap:
            if peer in peer_rows:
                peer_overlap[peer].append(jaccard(values, ticket(peer_rows[peer])))
    rank_sum = [feature(row, "rank_sum") for row in rows]
    consensus_sum = [feature(row, "consensus_sum") for row in rows]
    anchor_count = [feature(row, "anchor_count") for row in rows]
    front5_count = [feature(row, "front5_count") for row in rows]
    backfill_count = [feature(row, "backfill_count") for row in rows]
    ev_roi = [feature(row, "ev_roi") for row in rows]
    prob_ge3 = [feature(row, "prob_ge3") for row in rows]
    prob_ge4 = [feature(row, "prob_ge4") for row in rows]
    balance = [feature(row, "zone_score") + feature(row, "odd_even_score") + feature(row, "span_score") + feature(row, "tail_score") for row in rows]
    hit4_rate = sum(hit >= 4 for hit in hits) / len(hits)
    roi_no5 = ratio(sum(nets), total_stake)
    dd_roi = ratio(max_drawdown(nets), total_stake)
    std_roi = (pstdev(nets) / mean(stakes)) if len(nets) > 1 else 0.0
    concentration_penalty = abs(mean(front5_count) - 3.0) / 5.0
    repeat_rate = exact_repeats / max(1, len(tickets) - 1)
    score = (
        0.35 * roi_no5
        + 0.22 * hit4_rate
        + 0.12 * mean(prob_ge4)
        + 0.08 * (mean(balance) / 4.0)
        + 0.06 * (mean(consensus_sum) / 25.0)
        - 0.14 * dd_roi
        - 0.08 * std_roi
        - 0.05 * concentration_penalty
        - 0.03 * repeat_rate
    )
    pre_draw_score = (
        0.24 * mean(prob_ge4)
        + 0.18 * mean(prob_ge3)
        + 0.18 * (mean(consensus_sum) / 25.0)
        + 0.14 * (mean(balance) / 4.0)
        - 0.12 * concentration_penalty
        - 0.08 * repeat_rate
        + 0.06 * normalized_entropy(tickets)
    )
    return {
        "period_count": len(rows),
        "first_period": periods[0],
        "last_period": periods[-1],
        "realized": {
            "net_no_hit5": round(float(sum(nets)), 6),
            "roi_no_hit5": roi_no5,
            "hit3_periods": sum(hit == 3 for hit in hits),
            "hit4_periods": sum(hit == 4 for hit in hits),
            "hit4_plus_periods": sum(hit >= 4 for hit in hits),
            "hit5_periods": sum(hit == 5 for hit in hits),
            "avg_hits": round(float(mean(hits)), 6),
            "max_drawdown_no_hit5": max_drawdown(nets),
            "drawdown_roi_no_hit5": dd_roi,
            "std_roi_no_hit5": round(float(std_roi), 6),
        },
        "intrinsic": {
            "avg_rank_sum": round(float(mean(rank_sum)), 6),
            "avg_consensus_sum": round(float(mean(consensus_sum)), 6),
            "avg_anchor_count": round(float(mean(anchor_count)), 6),
            "avg_front5_count": round(float(mean(front5_count)), 6),
            "avg_backfill_count": round(float(mean(backfill_count)), 6),
            "avg_ev_roi": round(float(mean(ev_roi)), 6),
            "avg_prob_ge3": round(float(mean(prob_ge3)), 8),
            "avg_prob_ge4": round(float(mean(prob_ge4)), 8),
            "avg_balance_score": round(float(mean(balance)), 6),
            "front5_concentration_penalty": round(float(concentration_penalty), 6),
        },
        "set_dynamics": {
            "normalized_number_entropy": normalized_entropy(tickets),
            "avg_consecutive_turnover": round(float(mean(consecutive_turnover)), 6) if consecutive_turnover else 0.0,
            "median_consecutive_turnover": round(float(median(consecutive_turnover)), 6) if consecutive_turnover else 0.0,
            "exact_repeat_rate": round(float(repeat_rate), 6),
            "peer_avg_jaccard": {peer: round(float(mean(values)), 6) for peer, values in peer_overlap.items() if values},
        },
        "set_health_score": round(float(score), 6),
        "retrospective_set_health_score": round(float(score), 6),
        "pre_draw_set_score": round(float(pre_draw_score), 6),
        "score_warning": "set_health_score is retrospective and uses realized window outcomes; pre_draw_set_score uses only ticket features/dynamics.",
    }


def policy_report(rows: Sequence[Mapping[str, Any]], peers_by_period: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    return {
        "policy": str(need(rows[0], "policy")),
        "period_count": len(rows),
        "windows": {f"last{window}": set_window_metrics(last_rows(rows, window), peers_by_period) for window in WINDOWS},
        "current_ticket": list(ticket(rows[-1])),
        "current_features": dict(rows[-1].get("features", {})),
    }


def pairwise_policy_distances(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], policies: Sequence[str], window: int) -> dict[str, Any]:
    periods = sorted(by_period, key=period_key)[-window:]
    result: dict[str, Any] = {}
    for i, left in enumerate(policies):
        for right in policies[i + 1 :]:
            overlaps = []
            exact = 0
            for period in periods:
                if left not in by_period[period] or right not in by_period[period]:
                    raise KeyError(f"missing policy pair {left}/{right} at period {period}")
                l_ticket = ticket(by_period[period][left])
                r_ticket = ticket(by_period[period][right])
                overlaps.append(jaccard(l_ticket, r_ticket))
                exact += int(l_ticket == r_ticket)
            key = f"{left}__{right}"
            result[key] = {
                "window": window,
                "avg_jaccard": round(float(mean(overlaps)), 6),
                "median_jaccard": round(float(median(overlaps)), 6),
                "avg_distance": round(float(1.0 - mean(overlaps)), 6),
                "exact_match_rate": round(float(exact / len(periods)), 6),
            }
    return result


def rank_policy_windows(reports: Mapping[str, Mapping[str, Any]], window_key: str) -> list[dict[str, Any]]:
    rows = []
    for policy, report in reports.items():
        metric = report["windows"][window_key]
        rows.append(
            {
                "policy": policy,
                "set_health_score": metric["set_health_score"],
                "roi_no_hit5": metric["realized"]["roi_no_hit5"],
                "hit4_plus_periods": metric["realized"]["hit4_plus_periods"],
                "drawdown_roi_no_hit5": metric["realized"]["drawdown_roi_no_hit5"],
                "entropy": metric["set_dynamics"]["normalized_number_entropy"],
                "turnover": metric["set_dynamics"]["avg_consecutive_turnover"],
                "pre_draw_set_score": metric["pre_draw_set_score"],
                "avg_front5_count": metric["intrinsic"]["avg_front5_count"],
                "avg_prob_ge4": metric["intrinsic"]["avg_prob_ge4"],
            }
        )
    return sorted(rows, key=lambda item: (item["set_health_score"], item["roi_no_hit5"], item["hit4_plus_periods"]), reverse=True)


def optional_context(stage27: Mapping[str, Any] | None, stage28: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "stage27_decision": stage27.get("decision") if stage27 else None,
        "stage28_recommendation": stage28.get("recommendation") if stage28 else None,
    }


def recommendation(rankings: Mapping[str, Sequence[Mapping[str, Any]]], context: Mapping[str, Any]) -> dict[str, Any]:
    l60 = rankings["last60"]
    l120 = rankings["last120"]
    top60 = str(l60[0]["policy"])
    top120 = str(l120[0]["policy"])
    stage27_policy = None
    if context.get("stage27_decision"):
        stage27_policy = context["stage27_decision"].get("selected_policy")
    stage28_policy = None
    if context.get("stage28_recommendation"):
        stage28_policy = context["stage28_recommendation"].get("selected_policy")
    if stage28_policy in KEY_POLICIES:
        return {
            "selected_policy": str(stage28_policy),
            "exploration_policy": "raw_top5" if stage28_policy == "top3_fill2" else "top3_fill2",
            "reason": "stage28_online_selector_takes_precedence_stage29_is_diagnostic",
            "last60_leader": top60,
            "last120_leader": top120,
        }
    if top60 == top120:
        selected = top60
        reason = "same_policy_wins_set_health_last60_and_last120"
    elif stage27_policy in KEY_POLICIES:
        selected = str(stage27_policy)
        reason = "stage27_regime_guard_breaks_set_health_tie"
    else:
        selected = top60
        reason = "last60_set_health_leader"
    if selected in {"raw_top5", "front8_top5"} and stage27_policy == "top3_fill2":
        selected = "top3_fill2"
        reason = "stage27_guard_prevents_unconfirmed_front_raw_set_promotion"
    return {
        "selected_policy": selected,
        "exploration_policy": "raw_top5" if selected == "top3_fill2" else "top3_fill2",
        "reason": reason,
        "last60_leader": top60,
        "last120_leader": top120,
    }


def model_design() -> dict[str, Any]:
    return {
        "set_representation": {
            "ticket_multi_hot_80": "Permutation-invariant 80-dim binary vector for each 5-number ticket.",
            "number_features": ["rank_position", "consensus_count", "source_membership", "neighbor_flag", "calibrated_probability"],
            "set_pooling": ["sum", "mean", "max", "attention_pooling", "DeepSets", "SetTransformer"],
        },
        "labels": {
            "primary": "net_without_hit5 / stake",
            "secondary": ["hit4_plus", "hit3_plus", "drawdown_increment", "oracle_regret"],
            "avoid_as_primary": "hit5 ROI, because it is too sparse and can dominate backtest selection.",
        },
        "offline_metrics": [
            "last60/120/240 no-hit5 ROI",
            "hit4+ count",
            "max drawdown no-hit5",
            "oracle regret",
            "permutation-null adjusted p-value from Stage26",
            "set entropy and ticket turnover",
            "raw/front/top3 overlap stability",
        ],
    }


def build_payload(args: Args) -> dict[str, Any]:
    rows = read_json(args.rows)
    if not isinstance(rows, list):
        raise TypeError(f"Stage24 rows must be a JSON list, got {type(rows).__name__}")
    validate_rows(rows, args.policies)
    stage27 = (
        read_json(args.stage27_report, required=args.stage27_report is not None and not args.allow_missing_context)
        if args.stage27_report
        else None
    )
    stage28 = (
        read_json(args.stage28_report, required=args.stage28_report is not None and not args.allow_missing_context)
        if args.stage28_report
        else None
    )
    by_policy = group_by_policy(rows)
    by_period = group_by_period(rows)
    reports = {policy: policy_report(by_policy[policy], by_period) for policy in args.policies}
    rankings = {f"last{window}": rank_policy_windows(reports, f"last{window}") for window in WINDOWS}
    ctx = optional_context(stage27, stage28)
    return {
        "stage": "stage29_set_ticket_metrics",
        "target": {"period": args.current_draw, "date": args.current_date},
        "inputs": {"rows": str(args.rows), "stage27_report": str(args.stage27_report) if args.stage27_report else None, "stage28_report": str(args.stage28_report) if args.stage28_report else None},
        "method": {
            "realized_quality": "no-hit5 ROI, hit4+, drawdown, average hits",
            "intrinsic_quality": "rank/consensus/anchor/front/backfill/balance/probability features from Stage24 rows",
            "set_dynamics": "entropy, consecutive turnover, repeat rate, peer overlap",
        },
        "policy_reports": reports,
        "pairwise_distances_last60": pairwise_policy_distances(by_period, args.policies, 60),
        "rankings": rankings,
        "context": ctx,
        "recommendation": recommendation(rankings, ctx),
        "model_design": model_design(),
    }


def markdown_report(payload: Mapping[str, Any]) -> str:
    rec = payload["recommendation"]
    lines = ["# Stage29 Set Ticket Metrics", ""]
    lines.append(f"target: `{payload['target']['period']} / {payload['target']['date']}`")
    lines.append(f"selected_policy: `{rec['selected_policy']}`")
    lines.append(f"exploration_policy: `{rec['exploration_policy']}`")
    lines.append(f"reason: `{rec['reason']}`")
    lines.extend(["", "## Set-health ranking", ""])
    for window in ("last60", "last120", "last240"):
        lines.extend([f"### {window}", "", "| rank | policy | retro score | pre score | roi no5 | hit4+ | DD roi | entropy | turnover | front5 | p_ge4 |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for i, row in enumerate(payload["rankings"][window], start=1):
            lines.append(f"| {i} | {row['policy']} | {row['set_health_score']} | {row['pre_draw_set_score']} | {row['roi_no_hit5']} | {row['hit4_plus_periods']} | {row['drawdown_roi_no_hit5']} | {row['entropy']} | {row['turnover']} | {row['avg_front5_count']} | {row['avg_prob_ge4']} |")
        lines.append("")
    lines.extend(["## How to judge a ticket as a set", ""])
    for item in payload["model_design"]["offline_metrics"]:
        lines.append(f"- {item}")
    return "\n".join(lines).rstrip() + "\n"


def parse_policies(raw: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one policy is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--stage27-report", type=Path, default=DEFAULT_STAGE27)
    parser.add_argument("--stage28-report", type=Path, default=DEFAULT_STAGE28)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--allow-missing-context", action="store_true")
    parser.add_argument("--current-draw", default="2026127")
    parser.add_argument("--current-date", default="2026-05-17")
    ns = parser.parse_args(argv)
    return Args(
        rows=ns.rows,
        stage27_report=ns.stage27_report,
        stage28_report=ns.stage28_report,
        output_dir=ns.output_dir,
        policies=parse_policies(ns.policies),
        allow_missing_context=bool(ns.allow_missing_context),
        current_draw=str(ns.current_draw),
        current_date=str(ns.current_date),
    )


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    write_json(args.output_dir / "stage29_set_ticket_metrics_report.json", payload)
    (args.output_dir / "stage29_set_ticket_metrics_summary.md").write_text(markdown_report(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
