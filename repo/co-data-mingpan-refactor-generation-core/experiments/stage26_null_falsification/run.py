"""Stage26: rows-only null falsification for Stage24/25 selector signals.

This experiment deliberately reuses the Stage24 xuan5 policy row cache. It does
not rebuild candidates or touch production daily flow. Its purpose is to answer:

- Are recent hit4/no-hit5 ROI signals stronger than a simple hypergeometric
  random-ticket baseline?
- Are recent-window winners still surprising after period/block permutation?
- Are Stage24 adaptive-selector winners still surprising after max-over-sweep
  correction across the same selector grid?

The permutation tests are rows-only tests. They preserve the already-evaluated
policy outcome vectors and randomize their temporal order. They do not recompute
hits from raw tickets and raw draw numbers, because the Stage24 row cache is the
explicit input boundary for this stage.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

from fast_replay import ordered_policy_series, selector_last60_null_metric, selector_return_roi_series
from overfit_diagnostics import strategy_overfit_report

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v36_null_falsification_20260517"
DEFAULT_POLICIES = (
    "raw_top5",
    "top3_fill2",
    "front8_top5",
    "top4_fill1",
    "poisson_ev",
    "hit4_stable",
    "anti_false_positive",
    "consensus_ticket",
)
WINDOWS = (30, 60, 90, 120, 240)
SWEEP_CALIBRATION_WINDOWS = (30, 45, 60, 90, 120)
SWEEP_MIN_HISTORY = (20, 30, 40, 60)
SWEEP_MARGINS = (0.0, 0.5, 1.0, 2.0)
CANDIDATE_SETS = (
    ("front_controlled", ("raw_top5", "poisson_ev", "top3_fill2", "top4_fill1", "front8_top5")),
    (
        "stable_plus",
        (
            "raw_top5",
            "poisson_ev",
            "top3_fill2",
            "top4_fill1",
            "front8_top5",
            "hit4_stable",
            "anti_false_positive",
            "consensus_ticket",
        ),
    ),
    (
        "wide_all",
        (
            "raw_top5",
            "poisson_ev",
            "top3_fill2",
            "top4_fill1",
            "front8_top5",
            "hit4_stable",
            "anti_false_positive",
            "consensus_ticket",
            "anchor_spread",
            "neighbor_ticket",
        ),
    ),
)


@dataclass(frozen=True)
class Args:
    rows: Path
    output_dir: Path
    policies: tuple[str, ...]
    simulations: int
    seed: int
    block_size: int


@dataclass(frozen=True)
class SelectorSpec:
    name: str
    candidate_set: str
    candidate_policies: tuple[str, ...]
    calibration_window: int
    min_history: int
    margin: float


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"required Stage26 input does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def required_str(row: Mapping[str, Any], key: str) -> str:
    if key not in row:
        raise KeyError(f"row is missing required key {key!r}: {row}")
    return str(row[key])


def required_float(row: Mapping[str, Any], key: str) -> float:
    if key not in row:
        raise KeyError(f"row is missing required numeric key {key!r}: {row}")
    return float(row[key])


def required_int(row: Mapping[str, Any], key: str) -> int:
    if key not in row:
        raise KeyError(f"row is missing required integer key {key!r}: {row}")
    return int(row[key])


def period_key(period: str) -> tuple[int, str]:
    try:
        return (int(period), period)
    except ValueError:
        return (0, period)


def net_without_hit5(row: Mapping[str, Any]) -> float:
    return required_float(row, "gross_prize") - required_float(row, "hit5_gross") - required_float(row, "stake")


def stake(row: Mapping[str, Any]) -> float:
    return required_float(row, "stake")


def ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return round(float(numerator) / float(denominator), 6)


def max_drawdown(values: Iterable[float]) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), 6)


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        period = required_str(row, "period")
        policy = required_str(row, "policy")
        bucket = grouped.setdefault(period, {})
        if policy in bucket:
            raise ValueError(f"duplicate Stage24 row for period={period}, policy={policy}")
        bucket[policy] = row
    return grouped


def ordered_periods(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> tuple[str, ...]:
    return tuple(sorted(by_period, key=period_key))


def group_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(required_str(row, "policy"), []).append(row)
    for values in grouped.values():
        values.sort(key=lambda row: period_key(required_str(row, "period")))
    return grouped


def selector_required_policies() -> set[str]:
    """Return every policy required by the Stage24-style selector grid."""
    return {policy for _name, policies in CANDIDATE_SETS for policy in policies}


def validate_rows(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> None:
    if not rows:
        raise ValueError("Stage26 rows input is empty")
    required = {"period", "policy", "stake", "gross_prize", "hit5_gross", "hits"}
    missing_keys = [sorted(required - set(row)) for row in rows[:20] if required - set(row)]
    if missing_keys:
        raise KeyError(f"Stage24 rows are missing required keys: {missing_keys[:3]}")
    grouped = group_by_policy(rows)
    missing_policies = [policy for policy in policies if policy not in grouped]
    if missing_policies:
        raise KeyError(f"Stage26 requested policies not present in rows: {missing_policies}")
    selector_missing = sorted(selector_required_policies() - set(grouped))
    if selector_missing:
        raise KeyError(f"Stage26 selector grid requires policy rows missing from input: {selector_missing}")


def metric(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize an empty row sequence")
    nets = [net_without_hit5(row) for row in rows]
    stakes = [stake(row) for row in rows]
    hits = [required_int(row, "hits") for row in rows]
    total_stake = sum(stakes)
    return {
        "period_count": len(rows),
        "first_period": required_str(rows[0], "period"),
        "last_period": required_str(rows[-1], "period"),
        "net_no_hit5": round(float(sum(nets)), 6),
        "roi_no_hit5": ratio(sum(nets), total_stake),
        "hit3_periods": sum(value == 3 for value in hits),
        "hit4_periods": sum(value == 4 for value in hits),
        "hit4_plus_periods": sum(value >= 4 for value in hits),
        "hit5_periods": sum(value == 5 for value in hits),
        "avg_hits": round(float(mean(hits)), 6),
        "std_net_no_hit5": round(float(pstdev(nets)), 6) if len(nets) > 1 else 0.0,
        "max_drawdown_no_hit5": max_drawdown(nets),
    }


def last_rows(rows: Sequence[Mapping[str, Any]], window: int) -> list[Mapping[str, Any]]:
    if len(rows) < window:
        raise ValueError(f"policy has only {len(rows)} rows; cannot evaluate last{window}")
    return list(rows[-window:])


def baseline_observed(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> dict[str, Any]:
    by_policy = group_by_policy(rows)
    result: dict[str, Any] = {}
    for policy in policies:
        result[policy] = {f"last{window}": metric(last_rows(by_policy[policy], window)) for window in WINDOWS}
    return result


def hypergeometric_probabilities(population: int = 80, successes: int = 20, draws: int = 5) -> dict[str, float]:
    denom = math.comb(population, draws)
    values: dict[str, float] = {}
    for hits in range(draws + 1):
        if hits <= successes and draws - hits <= population - successes:
            values[str(hits)] = math.comb(successes, hits) * math.comb(population - successes, draws - hits) / denom
        else:
            values[str(hits)] = 0.0
    values["ge3"] = sum(values[str(hits)] for hits in (3, 4, 5))
    values["ge4"] = sum(values[str(hits)] for hits in (4, 5))
    values["ge5"] = values["5"]
    return {key: round(float(value), 10) for key, value in values.items()}


def binomial_tail(n: int, p: float, at_least: int) -> float:
    if at_least <= 0:
        return 1.0
    total = 0.0
    for k in range(at_least, n + 1):
        total += math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))
    return round(float(min(1.0, max(0.0, total))), 10)


def hypergeometric_audit(observed: Mapping[str, Any]) -> dict[str, Any]:
    probs = hypergeometric_probabilities()
    result: dict[str, Any] = {"single_ticket_hit_probabilities": probs}
    for policy, by_window in observed.items():
        result[policy] = {}
        for window_key, item in by_window.items():
            n = int(item["period_count"])
            hit4_plus = int(item["hit4_plus_periods"])
            hit5 = int(item["hit5_periods"])
            result[policy][window_key] = {
                "observed_hit4_plus": hit4_plus,
                "expected_hit4_plus": round(float(n * probs["ge4"]), 6),
                "p_value_hit4_plus_ge_observed": binomial_tail(n, probs["ge4"], hit4_plus),
                "observed_hit5": hit5,
                "expected_hit5": round(float(n * probs["ge5"]), 6),
                "p_value_hit5_ge_observed": binomial_tail(n, probs["ge5"], hit5),
            }
    return result


def selector_specs() -> tuple[SelectorSpec, ...]:
    specs: list[SelectorSpec] = []
    for candidate_set, window, min_history, margin in product(
        CANDIDATE_SETS,
        SWEEP_CALIBRATION_WINDOWS,
        SWEEP_MIN_HISTORY,
        SWEEP_MARGINS,
    ):
        if min_history > window:
            continue
        name, policies = candidate_set
        specs.append(
            SelectorSpec(
                name=f"{name}_cw{window}_mh{min_history}_m{str(float(margin)).replace('.', 'p')}",
                candidate_set=name,
                candidate_policies=tuple(policies),
                calibration_window=int(window),
                min_history=int(min_history),
                margin=float(margin),
            )
        )
    return tuple(specs)


def policy_score(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], train_periods: Sequence[str], policy: str) -> tuple[float, int, float, float]:
    rows = [by_period[period][policy] for period in train_periods]
    nets = [net_without_hit5(row) for row in rows]
    hits = [required_int(row, "hits") for row in rows]
    return (
        float(mean(nets)),
        sum(hit == 4 for hit in hits),
        float(mean(hits)),
        -max_drawdown(nets),
    )


def choose_policy(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], train_periods: Sequence[str], spec: SelectorSpec) -> str:
    if len(train_periods) < spec.min_history:
        return "raw_top5"
    scores = {policy: policy_score(by_period, train_periods, policy) for policy in spec.candidate_policies}
    default_score = scores["raw_top5"]
    best_policy, best_score = max(scores.items(), key=lambda item: item[1])
    if best_policy != "raw_top5" and best_score[0] < default_score[0] + spec.margin:
        return "raw_top5"
    return best_policy


def adaptive_rows(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]], periods: Sequence[str], spec: SelectorSpec) -> list[Mapping[str, Any]]:
    selected: list[Mapping[str, Any]] = []
    for index, period in enumerate(periods):
        train = periods[max(0, index - spec.calibration_window) : index]
        policy = choose_policy(by_period, train, spec)
        selected.append(by_period[period][policy])
    return selected


def selector_observed(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_period = group_by_period(rows)
    periods = ordered_periods(by_period)
    result = []
    for spec in selector_specs():
        selected = adaptive_rows(by_period, periods, spec)
        m60 = metric(last_rows(selected, 60))
        m120 = metric(last_rows(selected, 120))
        m240 = metric(last_rows(selected, 240))
        result.append(
            {
                "name": spec.name,
                "candidate_set": spec.candidate_set,
                "calibration_window": spec.calibration_window,
                "min_history": spec.min_history,
                "margin": spec.margin,
                "last60": m60,
                "last120": m120,
                "last240": m240,
                "score": round(
                    0.45 * float(m60["roi_no_hit5"])
                    + 0.35 * float(m120["roi_no_hit5"])
                    + 0.20 * float(m240["roi_no_hit5"])
                    - 0.0001 * max(float(m60["max_drawdown_no_hit5"]), float(m120["max_drawdown_no_hit5"]), float(m240["max_drawdown_no_hit5"])),
                    6,
                ),
            }
        )
    return {"top_selectors": sorted(result, key=lambda item: item["score"], reverse=True)[:20], "selector_count": len(result)}


def return_roi(row: Mapping[str, Any]) -> float:
    return ratio(net_without_hit5(row), stake(row))


def overfit_audit(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> dict[str, Any]:
    by_period = group_by_period(rows)
    periods = ordered_periods(by_period)
    series = ordered_policy_series(by_period, periods, selector_required_policies(), net_without_hit5, required_int, stake)
    returns: dict[str, list[float]] = {}
    for policy in policies:
        returns[f"policy:{policy}"] = [return_roi(by_period[period][policy]) for period in periods]
    for spec in selector_specs():
        returns[f"selector:{spec.name}"] = selector_return_roi_series(series, spec, ratio)
    return strategy_overfit_report(returns)


def shuffled_period_order(periods: Sequence[str], rng: random.Random, *, block_size: int | None = None) -> list[str]:
    if block_size is None or block_size <= 1:
        shuffled = list(periods)
        rng.shuffle(shuffled)
        return shuffled
    blocks = [list(periods[i : i + block_size]) for i in range(0, len(periods), block_size)]
    rng.shuffle(blocks)
    return [period for block in blocks for period in block]


def p_value_ge(observed: float, null_values: Sequence[float]) -> float:
    return round((1.0 + sum(float(value) >= float(observed) for value in null_values)) / (len(null_values) + 1.0), 6)


def cliffs_delta_against_null(observed: float, null_values: Sequence[float]) -> float:
    if not null_values:
        raise ValueError("cannot compute Cliff's delta on empty null values")
    wins = sum(float(observed) > float(value) for value in null_values)
    losses = sum(float(observed) < float(value) for value in null_values)
    return round(float(wins - losses) / float(len(null_values)), 6)


def quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot compute quantiles on empty values")
    ordered = sorted(float(value) for value in values)
    def at(q: float) -> float:
        index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return round(float(ordered[index]), 6)
    return {"p05": at(0.05), "p50": at(0.50), "p95": at(0.95), "max": round(float(max(ordered)), 6)}


def shuffled_policy_identity(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    rng: random.Random,
) -> dict[str, dict[str, Mapping[str, Any]]]:
    shuffled: dict[str, dict[str, Mapping[str, Any]]] = {}
    for period, bucket in by_period.items():
        policies = sorted(bucket)
        values = [bucket[policy] for policy in policies]
        rng.shuffle(values)
        shuffled[period] = dict(zip(policies, values))
    return shuffled


def permutation_null(
    rows: Sequence[Mapping[str, Any]],
    *,
    simulations: int,
    seed: int,
    block_size: int | None,
    shuffle_policy_identity: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    by_period = group_by_period(rows)
    periods = ordered_periods(by_period)
    specs = selector_specs()
    max_selector_last60_roi: list[float] = []
    max_selector_last60_hit4: list[float] = []
    max_static_top3_last60_hit4: list[float] = []
    for _ in range(simulations):
        order = shuffled_period_order(periods, rng, block_size=block_size)
        grouped = shuffled_policy_identity(by_period, rng) if shuffle_policy_identity else by_period
        series = ordered_policy_series(grouped, order, selector_required_policies(), net_without_hit5, required_int, stake)
        selector_metrics = [selector_last60_null_metric(series, spec, ratio) for spec in specs]
        max_selector_last60_roi.append(max(float(item["roi_no_hit5"]) for item in selector_metrics))
        max_selector_last60_hit4.append(max(float(item["hit4_plus_periods"]) for item in selector_metrics))
        top3_hits = series["top3_fill2"]["hits"][-60:]
        max_static_top3_last60_hit4.append(float(sum(float(hit) >= 4 for hit in top3_hits)))
    return {
        "simulations": simulations,
        "seed": seed,
        "block_size": block_size,
        "shuffle_policy_identity": shuffle_policy_identity,
        "max_selector_last60_roi_no_hit5": quantiles(max_selector_last60_roi),
        "max_selector_last60_hit4_plus": quantiles(max_selector_last60_hit4),
        "static_top3_last60_hit4_plus": quantiles(max_static_top3_last60_hit4),
        "raw_values": {
            "max_selector_last60_roi_no_hit5": [round(v, 6) for v in max_selector_last60_roi],
            "max_selector_last60_hit4_plus": [round(v, 6) for v in max_selector_last60_hit4],
            "static_top3_last60_hit4_plus": [round(v, 6) for v in max_static_top3_last60_hit4],
        },
    }


def null_evidence(
    observed_roi: float,
    observed_hit4: float,
    observed_top3_hit4: float,
    null_payload: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    values = null_payload["raw_values"]
    return {
        "p_values": {
            "stage24_top_selector_last60_roi_no_hit5_adjusted": p_value_ge(
                observed_roi, values["max_selector_last60_roi_no_hit5"]
            ),
            "stage24_top_selector_last60_hit4_plus_adjusted": p_value_ge(
                observed_hit4, values["max_selector_last60_hit4_plus"]
            ),
            "top3_last60_hit4_plus_temporal": p_value_ge(
                observed_top3_hit4, values["static_top3_last60_hit4_plus"]
            ),
        },
        "effect_sizes": {
            "stage24_top_selector_last60_roi_no_hit5_cliffs_delta": cliffs_delta_against_null(
                observed_roi, values["max_selector_last60_roi_no_hit5"]
            ),
            "stage24_top_selector_last60_hit4_plus_cliffs_delta": cliffs_delta_against_null(
                observed_hit4, values["max_selector_last60_hit4_plus"]
            ),
            "top3_last60_hit4_plus_cliffs_delta": cliffs_delta_against_null(
                observed_top3_hit4, values["static_top3_last60_hit4_plus"]
            ),
        },
    }


def null_report_section(
    observed_roi: float,
    observed_hit4: float,
    observed_top3_hit4: float,
    null_payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "summary": {key: value for key, value in null_payload.items() if key != "raw_values"},
        **null_evidence(observed_roi, observed_hit4, observed_top3_hit4, null_payload),
    }


def build_payload(args: Args) -> dict[str, Any]:
    rows = read_json(args.rows)
    if not isinstance(rows, list):
        raise TypeError(f"Stage24 rows must be a JSON list, got {type(rows).__name__}")
    validate_rows(rows, args.policies)
    observed = baseline_observed(rows, args.policies)
    selectors = selector_observed(rows)
    top_selector = selectors["top_selectors"][0]
    period_null = permutation_null(rows, simulations=args.simulations, seed=args.seed, block_size=None)
    block_null = permutation_null(rows, simulations=args.simulations, seed=args.seed + 17, block_size=args.block_size)
    ranking_null = permutation_null(
        rows,
        simulations=args.simulations,
        seed=args.seed + 31,
        block_size=None,
        shuffle_policy_identity=True,
    )
    observed_stage24_last60_roi = float(top_selector["last60"]["roi_no_hit5"])
    observed_stage24_last60_hit4 = float(top_selector["last60"]["hit4_plus_periods"])
    observed_top3_last60_hit4 = float(observed["top3_fill2"]["last60"]["hit4_plus_periods"])
    return {
        "stage": "stage26_null_falsification",
        "inputs": {"rows": str(args.rows)},
        "config": {
            "policies": list(args.policies),
            "windows": list(WINDOWS),
            "simulations": args.simulations,
            "seed": args.seed,
            "block_size": args.block_size,
            "selector_grid_count": len(selector_specs()),
        },
        "method_notes": [
            "Rows-only permutation preserves evaluated policy outcomes and randomizes temporal order.",
            "It does not recompute ticket-vs-draw hits from raw draws; Stage24 rows are the intentional input boundary.",
            "Selector nulls recompute the same Stage24-style rolling selector grid on each shuffled order.",
            "Hypergeometric p-values are pre-sweep baselines; permutation p-values are the gating evidence for selector promotion.",
            "Ranking shuffle also randomizes policy identity within each period to test whether the policy label itself carries signal.",
            "This report is a falsification screen, not a proof that any current ticket will hit.",
        ],
        "observed_baselines": observed,
        "observed_selectors": selectors,
        "overfit_audit": overfit_audit(rows, args.policies),
        "hypergeometric_audit": hypergeometric_audit(observed),
        "period_shuffle_null": null_report_section(
            observed_stage24_last60_roi, observed_stage24_last60_hit4, observed_top3_last60_hit4, period_null
        ),
        "block_shuffle_null": null_report_section(
            observed_stage24_last60_roi, observed_stage24_last60_hit4, observed_top3_last60_hit4, block_null
        ),
        "ranking_shuffle_null": null_report_section(
            observed_stage24_last60_roi, observed_stage24_last60_hit4, observed_top3_last60_hit4, ranking_null
        ),
        "recommendation": recommendation(top_selector, observed, period_null, block_null, ranking_null),
    }


def recommendation(
    top_selector: Mapping[str, Any],
    observed: Mapping[str, Any],
    period_null: Mapping[str, Any],
    block_null: Mapping[str, Any],
    ranking_null: Mapping[str, Any],
) -> dict[str, Any]:
    top3_hit4 = float(observed["top3_fill2"]["last60"]["hit4_plus_periods"])
    top_selector_roi = float(top_selector["last60"]["roi_no_hit5"])
    period_p = p_value_ge(top_selector_roi, period_null["raw_values"]["max_selector_last60_roi_no_hit5"])
    block_p = p_value_ge(top_selector_roi, block_null["raw_values"]["max_selector_last60_roi_no_hit5"])
    ranking_p = p_value_ge(top_selector_roi, ranking_null["raw_values"]["max_selector_last60_roi_no_hit5"])
    if period_p <= 0.05 and block_p <= 0.05 and ranking_p <= 0.05:
        stance = "short_window_signal_survives_null_audit"
    elif top3_hit4 >= 6:
        stance = "top3_signal_present_but_selector_spike_not_confirmed"
    else:
        stance = "insufficient_evidence_after_null_audit"
    return {
        "stance": stance,
        "current_main_policy": "top3_fill2" if stance != "short_window_signal_survives_null_audit" else "stage24_regime_selector",
        "exploration_policy": "raw_top5",
        "notes": [
            "Use this stage as a gate before promoting cw30/front regimes.",
            "If max-over-selector p-values are weak, treat Stage24 cw30 as recent overfit until Stage27/28 confirm it.",
        ],
    }


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage26 Null Falsification", ""]
    lines.append(f"rows: `{payload['inputs']['rows']}`")
    lines.append(f"selector_grid_count: `{payload['config']['selector_grid_count']}`")
    lines.append(f"recommendation: `{payload['recommendation']['stance']}`")
    overfit = payload.get("overfit_audit", {})
    if overfit:
        lines.append(f"overfit_pbo: `{overfit['pbo']}`")
    lines.extend(["", "## Observed key metrics", ""])
    lines.append("| policy | last60 roi no5 | last60 hit4+ | last120 roi no5 | last240 roi no5 |")
    lines.append("|---|---:|---:|---:|---:|")
    for policy in payload["config"]["policies"]:
        obs = payload["observed_baselines"][policy]
        lines.append(
            f"| {policy} | {obs['last60']['roi_no_hit5']} | {obs['last60']['hit4_plus_periods']} | "
            f"{obs['last120']['roi_no_hit5']} | {obs['last240']['roi_no_hit5']} |"
        )
    top = payload["observed_selectors"]["top_selectors"][0]
    lines.extend(["", "## Stage24-style top selector", ""])
    lines.append(
        f"`{top['name']}` last60 roi no5 `{top['last60']['roi_no_hit5']}`, "
        f"hit4+ `{top['last60']['hit4_plus_periods']}`, score `{top['score']}`."
    )
    lines.extend(["", "## Null p-values", ""])
    lines.append("| null | selector l60 roi adjusted | selector l60 hit4+ adjusted | top3 l60 hit4+ temporal |")
    lines.append("|---|---:|---:|---:|")
    for name in ("period_shuffle_null", "block_shuffle_null"):
        p = payload[name]["p_values"]
        lines.append(
            f"| {name} | {p['stage24_top_selector_last60_roi_no_hit5_adjusted']} | "
            f"{p['stage24_top_selector_last60_hit4_plus_adjusted']} | {p['top3_last60_hit4_plus_temporal']} |"
        )
    p = payload["ranking_shuffle_null"]["p_values"]
    lines.append(
        f"| ranking_shuffle_null | {p['stage24_top_selector_last60_roi_no_hit5_adjusted']} | "
        f"{p['stage24_top_selector_last60_hit4_plus_adjusted']} | {p['top3_last60_hit4_plus_temporal']} |"
    )
    lines.extend(["", "## Notes", ""])
    for note in payload["method_notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines).rstrip() + "\n"


def parse_policies(raw: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one policy is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--simulations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=26017)
    parser.add_argument("--block-size", type=int, default=30)
    ns = parser.parse_args(argv)
    if ns.simulations <= 0:
        raise ValueError("--simulations must be positive")
    return Args(
        rows=ns.rows,
        output_dir=ns.output_dir,
        policies=parse_policies(ns.policies),
        simulations=int(ns.simulations),
        seed=int(ns.seed),
        block_size=int(ns.block_size),
    )


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    write_json(args.output_dir / "stage26_null_falsification_report.json", payload)
    (args.output_dir / "stage26_null_falsification_summary.md").write_text(markdown_report(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
