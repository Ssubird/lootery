"""Stage28: rows-only online expert selector replay.

Stage28 treats each xuan5 policy as an expert and replays online-learning
selectors on the Stage24 row cache. The goal is to reduce short-window overfit
versus Stage24 rolling mean selection. No candidates are rebuilt and no daily
production flow is touched.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_STAGE27_REPORT = ROOT / "reports" / "experiments" / "v37_regime_detector_v2_20260517" / "stage27_regime_detector_v2_report.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v38_online_expert_selector_20260517"
DEFAULT_POLICIES = (
    "raw_top5",
    "poisson_ev",
    "top3_fill2",
    "top4_fill1",
    "front8_top5",
    "hit4_stable",
    "anti_false_positive",
    "consensus_ticket",
)
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Args:
    rows: Path
    stage27_report: Path | None
    output_dir: Path
    policies: tuple[str, ...]
    eta: float
    fixed_share: float
    ucb_c: float
    epsilon: float
    seed: int
    allow_missing_stage27: bool
    current_draw: str
    current_date: str


def read_json(path: Path, *, required: bool = True) -> Any:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"required Stage28 input does not exist: {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def need(row: Mapping[str, Any], key: str) -> Any:
    if key not in row:
        raise KeyError(f"row is missing required key {key!r}: {row}")
    return row[key]


def period_key(period: str) -> tuple[int, str]:
    try:
        return (int(period), period)
    except ValueError:
        return (0, period)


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
        raise ValueError("Stage28 rows input is empty")
    by_period = group_by_period(rows)
    missing = {
        period: [policy for policy in policies if policy not in policy_rows]
        for period, policy_rows in by_period.items()
        if any(policy not in policy_rows for policy in policies)
    }
    if missing:
        raise KeyError(f"Stage28 rows are missing requested policies in periods: {dict(list(missing.items())[:5])}")


def reward(row: Mapping[str, Any]) -> float:
    roi = net_no5(row) / float(need(row, "stake"))
    hits = int(need(row, "hits"))
    shaped = math.tanh(roi / 5.0)
    if hits >= 4:
        shaped += 0.65
    elif hits == 3:
        shaped += 0.16
    elif hits == 0:
        shaped -= 0.12
    return max(-1.0, min(1.0, float(shaped)))


def selected_metric(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> dict[str, Any]:
    nets = [net_no5(row) for row in rows]
    stakes = [float(need(row, "stake")) for row in rows]
    hits = [int(need(row, "hits")) for row in rows]
    total_stake = sum(stakes)
    counts: dict[str, int] = {}
    for policy in policies:
        counts[policy] = counts.get(policy, 0) + 1
    return {
        "period_count": len(rows),
        "net_no_hit5": round(float(sum(nets)), 6),
        "roi_no_hit5": ratio(sum(nets), total_stake),
        "hit3_periods": sum(hit == 3 for hit in hits),
        "hit4_periods": sum(hit == 4 for hit in hits),
        "hit4_plus_periods": sum(hit >= 4 for hit in hits),
        "hit5_periods": sum(hit == 5 for hit in hits),
        "avg_hits": round(float(mean(hits)), 6),
        "max_drawdown_no_hit5": max_drawdown(nets),
        "drawdown_roi_no_hit5": ratio(max_drawdown(nets), total_stake),
        "std_net_no_hit5": round(float(pstdev(nets)), 6) if len(nets) > 1 else 0.0,
        "selection_counts": dict(sorted(counts.items())),
        "selection_rates": {key: round(value / len(rows), 6) for key, value in sorted(counts.items())},
    }


def windowed_metrics(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> dict[str, Any]:
    result = {"all": selected_metric(rows, policies)}
    for window in WINDOWS:
        if len(rows) < window:
            raise ValueError(f"not enough rows for last{window}: {len(rows)}")
        result[f"last{window}"] = selected_metric(rows[-window:], policies[-window:])
    return result


def regret_metrics(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    periods: Sequence[str],
    chosen: Sequence[str],
    policies: Sequence[str],
) -> dict[str, Any]:
    regrets = []
    for period, policy in zip(periods, chosen, strict=True):
        selected = net_no5(by_period[period][policy])
        oracle = max(net_no5(by_period[period][candidate]) for candidate in policies)
        regrets.append(float(oracle - selected))
    total = float(sum(regrets))
    last60 = regrets[-60:] if len(regrets) >= 60 else regrets
    reference = math.sqrt(2.0 * max(1, len(regrets)) * math.log(max(2, len(policies))))
    return {
        "period_count": len(regrets),
        "cumulative_oracle_regret_no_hit5": round(total, 6),
        "avg_oracle_regret_no_hit5": round(total / len(regrets), 6) if regrets else 0.0,
        "last60_oracle_regret_no_hit5": round(float(sum(last60)), 6),
        "sqrt_t_log_n_reference": round(float(reference), 6),
    }


def static_metrics(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], periods: Sequence[str], policies: Sequence[str]) -> dict[str, Any]:
    return {policy: windowed_metrics([by_period[p][policy] for p in periods], [policy] * len(periods)) for policy in policies}


def hedge(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], periods: Sequence[str], policies: Sequence[str], eta: float, share: float = 0.0) -> dict[str, Any]:
    weights = {policy: 1.0 for policy in policies}
    rows: list[Mapping[str, Any]] = []
    chosen: list[str] = []
    for period in periods:
        total = sum(weights.values())
        probs = {policy: weights[policy] / total for policy in policies}
        policy = max(policies, key=lambda p: (probs[p], p))
        chosen.append(policy)
        rows.append(by_period[period][policy])
        updated = {p: weights[p] * math.exp(eta * reward(by_period[period][p])) for p in policies}
        if share:
            pool = sum(updated.values()) / len(policies)
            weights = {p: (1.0 - share) * updated[p] + share * pool for p in policies}
        else:
            weights = updated
    total = sum(weights.values())
    scores = {p: weights[p] / total for p in policies}
    return {
        "name": "fixed_share_hedge" if share else "hedge_exponential_weights",
        "params": {"eta": eta, "share": share},
        "metrics": windowed_metrics(rows, chosen),
        "regret": regret_metrics(by_period, periods, chosen, policies),
        "current_policy": max(policies, key=lambda p: (scores[p], p)),
        "current_policy_scores": {key: round(value, 6) for key, value in sorted(scores.items())},
    }


def ucb(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], periods: Sequence[str], policies: Sequence[str], c: float) -> dict[str, Any]:
    counts = {p: 0 for p in policies}
    sums = {p: 0.0 for p in policies}
    rows: list[Mapping[str, Any]] = []
    chosen: list[str] = []
    for t, period in enumerate(periods, start=1):
        untried = [p for p in policies if counts[p] == 0]
        if untried:
            policy = untried[0]
        else:
            policy = max(policies, key=lambda p: (sums[p] / counts[p]) + c * math.sqrt(math.log(t) / counts[p]))
        chosen.append(policy)
        rows.append(by_period[period][policy])
        for p in policies:
            counts[p] += 1
            sums[p] += reward(by_period[period][p])
    scores = {p: (sums[p] / counts[p]) + c * math.sqrt(math.log(len(periods) + 1) / counts[p]) for p in policies}
    return {
        "name": "full_information_ucb",
        "params": {"c": c},
        "metrics": windowed_metrics(rows, chosen),
        "regret": regret_metrics(by_period, periods, chosen, policies),
        "current_policy": max(policies, key=lambda p: (scores[p], p)),
        "current_policy_scores": {key: round(value, 6) for key, value in sorted(scores.items())},
    }


def epsilon_greedy(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], periods: Sequence[str], policies: Sequence[str], epsilon: float, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    counts = {p: 0 for p in policies}
    sums = {p: 0.0 for p in policies}
    rows: list[Mapping[str, Any]] = []
    chosen: list[str] = []
    for period in periods:
        untried = [p for p in policies if counts[p] == 0]
        if untried:
            policy = untried[0]
        elif rng.random() < epsilon:
            policy = rng.choice(list(policies))
        else:
            policy = max(policies, key=lambda p: (sums[p] / counts[p], p))
        chosen.append(policy)
        rows.append(by_period[period][policy])
        for p in policies:
            counts[p] += 1
            sums[p] += reward(by_period[period][p])
    scores = {p: sums[p] / counts[p] for p in policies}
    return {
        "name": "epsilon_greedy_full_information",
        "params": {"epsilon": epsilon, "seed": seed},
        "metrics": windowed_metrics(rows, chosen),
        "regret": regret_metrics(by_period, periods, chosen, policies),
        "current_policy": max(policies, key=lambda p: (scores[p], p)),
        "current_policy_scores": {key: round(value, 6) for key, value in sorted(scores.items())},
    }


def algo_score(result: Mapping[str, Any]) -> float:
    w60 = result["metrics"]["last60"]
    w120 = result["metrics"]["last120"]
    w240 = result["metrics"]["last240"]
    score = (
        0.40 * float(w60["roi_no_hit5"])
        + 0.30 * float(w120["roi_no_hit5"])
        + 0.15 * float(w240["roi_no_hit5"])
        + 0.20 * (float(w60["hit4_plus_periods"]) / float(w60["period_count"]))
        - 0.15 * float(w60["drawdown_roi_no_hit5"])
        - 0.05 * float(w60["std_net_no_hit5"]) / 10.0
    )
    return round(float(score), 6)


def rank_algorithms(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ranked = []
    for result in results:
        ranked.append({
            "name": result["name"],
            "score": algo_score(result),
            "current_policy": result["current_policy"],
            "last60_roi_no_hit5": result["metrics"]["last60"]["roi_no_hit5"],
            "last60_hit4_plus": result["metrics"]["last60"]["hit4_plus_periods"],
            "last60_dd_roi": result["metrics"]["last60"]["drawdown_roi_no_hit5"],
            "last120_roi_no_hit5": result["metrics"]["last120"]["roi_no_hit5"],
            "last240_roi_no_hit5": result["metrics"]["last240"]["roi_no_hit5"],
            "avg_oracle_regret_no_hit5": result["regret"]["avg_oracle_regret_no_hit5"],
            "last60_oracle_regret_no_hit5": result["regret"]["last60_oracle_regret_no_hit5"],
        })
    return sorted(ranked, key=lambda row: (row["score"], row["last60_roi_no_hit5"]), reverse=True)


def stage27_context(report: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    decision = report.get("decision", {})
    return {"stage27_regime": decision.get("regime"), "stage27_selected_policy": decision.get("selected_policy"), "stage27_confidence": decision.get("confidence")}


def recommendation(ranked: Sequence[Mapping[str, Any]], context: Mapping[str, Any] | None) -> dict[str, Any]:
    best = ranked[0]
    selected = str(best["current_policy"])
    reason = "best_online_algorithm_policy"
    if context and context.get("stage27_selected_policy") == "top3_fill2" and selected in {"raw_top5", "front8_top5"}:
        if float(best["last60_roi_no_hit5"]) < 0.55 or float(best["last60_dd_roi"]) > 0.40:
            selected = "top3_fill2"
            reason = "stage27_guard_kept_top3_against_unconfirmed_front_raw_online_signal"
    return {"selected_policy": selected, "exploration_policy": "raw_top5" if selected == "top3_fill2" else "top3_fill2", "algorithm": best["name"], "reason": reason, "score": best["score"]}


def build_payload(args: Args) -> dict[str, Any]:
    rows = read_json(args.rows)
    if not isinstance(rows, list):
        raise TypeError(f"Stage24 rows must be a JSON list, got {type(rows).__name__}")
    validate_rows(rows, args.policies)
    by_period = group_by_period(rows)
    periods = tuple(sorted(by_period, key=period_key))
    stage27_payload = (
        read_json(args.stage27_report, required=args.stage27_report is not None and not args.allow_missing_stage27)
        if args.stage27_report
        else None
    )
    s27 = stage27_context(stage27_payload)
    results = [
        hedge(by_period, periods, args.policies, args.eta),
        hedge(by_period, periods, args.policies, args.eta, share=args.fixed_share),
        ucb(by_period, periods, args.policies, args.ucb_c),
        epsilon_greedy(by_period, periods, args.policies, args.epsilon, args.seed),
    ]
    ranked = rank_algorithms(results)
    return {
        "stage": "stage28_online_expert_selector",
        "target": {"period": args.current_draw, "date": args.current_date},
        "inputs": {"rows": str(args.rows), "stage27_report": str(args.stage27_report) if args.stage27_report else None},
        "config": {
            "policies": list(args.policies),
            "eta": args.eta,
            "fixed_share": args.fixed_share,
            "ucb_c": args.ucb_c,
            "epsilon": args.epsilon,
            "seed": args.seed,
            "allow_missing_stage27": args.allow_missing_stage27,
            "windows": list(WINDOWS),
        },
        "stage27_context": s27,
        "static_policy_metrics": static_metrics(by_period, periods, args.policies),
        "algorithm_results": results,
        "algorithm_ranking": ranked,
        "recommendation": recommendation(ranked, s27),
    }


def markdown_report(payload: Mapping[str, Any]) -> str:
    rec = payload["recommendation"]
    lines = ["# Stage28 Online Expert Selector", ""]
    lines.append(f"target: `{payload['target']['period']} / {payload['target']['date']}`")
    lines.append(f"selected_policy: `{rec['selected_policy']}`")
    lines.append(f"exploration_policy: `{rec['exploration_policy']}`")
    lines.append(f"algorithm: `{rec['algorithm']}`")
    lines.append(f"reason: `{rec['reason']}`")
    lines.extend(["", "## Algorithm ranking", "", "| rank | algorithm | score | current | l60 no5 | l60 hit4+ | l60 DD roi | l120 no5 | l240 no5 | avg regret | l60 regret |", "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for i, row in enumerate(payload["algorithm_ranking"], start=1):
        lines.append(f"| {i} | {row['name']} | {row['score']} | {row['current_policy']} | {row['last60_roi_no_hit5']} | {row['last60_hit4_plus']} | {row['last60_dd_roi']} | {row['last120_roi_no_hit5']} | {row['last240_roi_no_hit5']} | {row['avg_oracle_regret_no_hit5']} | {row['last60_oracle_regret_no_hit5']} |")
    lines.extend(["", "## Static baselines", "", "| policy | l60 no5 | l60 hit4+ | l120 no5 | l240 no5 |", "|---|---:|---:|---:|---:|"])
    for policy, metrics in payload["static_policy_metrics"].items():
        lines.append(f"| {policy} | {metrics['last60']['roi_no_hit5']} | {metrics['last60']['hit4_plus_periods']} | {metrics['last120']['roi_no_hit5']} | {metrics['last240']['roi_no_hit5']} |")
    return "\n".join(lines).rstrip() + "\n"


def parse_policies(raw: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one policy is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--stage27-report", type=Path, default=DEFAULT_STAGE27_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--eta", type=float, default=0.35)
    parser.add_argument("--fixed-share", type=float, default=0.04)
    parser.add_argument("--ucb-c", type=float, default=0.35)
    parser.add_argument("--epsilon", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=28017)
    parser.add_argument("--allow-missing-stage27", action="store_true")
    parser.add_argument("--current-draw", default="2026127")
    parser.add_argument("--current-date", default="2026-05-17")
    ns = parser.parse_args(argv)
    if ns.eta <= 0:
        raise ValueError("--eta must be positive")
    if not 0 <= ns.fixed_share < 1:
        raise ValueError("--fixed-share must be in [0, 1)")
    if ns.ucb_c < 0:
        raise ValueError("--ucb-c must be non-negative")
    if not 0 <= ns.epsilon <= 1:
        raise ValueError("--epsilon must be in [0, 1]")
    return Args(
        rows=ns.rows,
        stage27_report=ns.stage27_report,
        output_dir=ns.output_dir,
        policies=parse_policies(ns.policies),
        eta=float(ns.eta),
        fixed_share=float(ns.fixed_share),
        ucb_c=float(ns.ucb_c),
        epsilon=float(ns.epsilon),
        seed=int(ns.seed),
        allow_missing_stage27=bool(ns.allow_missing_stage27),
        current_draw=str(ns.current_draw),
        current_date=str(ns.current_date),
    )


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    write_json(args.output_dir / "stage28_online_expert_selector_report.json", payload)
    (args.output_dir / "stage28_online_expert_selector_summary.md").write_text(markdown_report(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
