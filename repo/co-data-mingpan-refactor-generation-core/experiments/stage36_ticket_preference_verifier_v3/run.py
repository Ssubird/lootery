"""Stage36 v3: verifier with Stage35-aware features on the same 10-policy basis.

v2 closed the gap to baseline from `-0.68` (v1) to `-0.083` on last120 by
swapping to pairwise + gate. The ceiling-of-the-10-policy-basis hypothesis
predicts that more features alone cannot break the wall. v3 tests this by
adding Stage35-derived features and measuring whether they move the needle:

```text
stage35_aug20_overlap         - count of ticket's 5 numbers inside
                                stage35_protected_augmented[:20].
stage35_aug5_overlap          - count inside stage35_protected_augmented[:5].
stage35_underpredicted_overlap - count inside stage35_underpredicted_pool.
```

If v3 (20 features) ties v2 (17 features) within noise, the conclusion is
firm: the 10-policy basis is the wall, not the feature set, and the next
real lever is upstream (Stage33-style decode tuning) or candidate-pool
expansion (Stage36 v4).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.roi import BASE_STAKE, PAYOUT_TABLES

DEFAULT_POLICY_ROWS = (
    ROOT
    / "reports"
    / "experiments"
    / "v34_adaptive_policy_sweep_20260517"
    / "stage24_xuan5_policy_rows.json"
)
DEFAULT_STAGE35_MEMORY = (
    ROOT
    / "reports"
    / "experiments"
    / "v46_residual_candidate_augmentation_20260518"
    / "stage35_residual_candidate_memory.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "reports"
    / "experiments"
    / "v50_ticket_preference_verifier_v3_20260519"
)
BASE_FEATURE_KEYS = (
    "rank_sum",
    "rank_product",
    "consensus_sum",
    "anchor_count",
    "front5_count",
    "backfill_count",
    "neighbor_count",
    "mingpan_only_count",
    "ret_only_count",
    "zone_score",
    "odd_even_score",
    "span_score",
    "tail_score",
    "ev_roi",
    "prob_ge3",
    "prob_ge4",
    "prob_hit5",
)
STAGE35_FEATURE_KEYS = (
    "stage35_aug20_overlap",
    "stage35_aug5_overlap",
    "stage35_underpredicted_overlap",
)
BASELINE_POLICIES = ("raw_top5", "top3_fill2", "hit4_stable")
DEFAULT_FALLBACK = "top3_fill2"
DEFAULT_GATE_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
MODES = ("regression", "pairwise")
PLAY = "xuan5"


@dataclass(frozen=True)
class Stage36V3Config:
    policy_rows: Path
    stage35_memory: Path
    output_dir: Path
    warmup_periods: int
    refit_every: int
    multiplier: int
    last_windows: tuple[int, ...]
    classifier_seed: int
    modes: tuple[str, ...]
    gate_grid: tuple[float, ...]
    fallback_policy: str


def run(config: Stage36V3Config) -> dict[str, Any]:
    rows = load_policy_rows(config.policy_rows)
    stage35 = load_stage35_memory(config.stage35_memory)
    periods = sort_periods(rows)
    by_period = group_by_period(rows)
    validate_period_shape(by_period)
    inject_stage35_features(by_period, stage35)
    feature_index = BASE_FEATURE_KEYS + STAGE35_FEATURE_KEYS
    scores_by_mode = {
        mode: walk_forward_scores(periods, by_period, feature_index, mode=mode, config=config)
        for mode in config.modes
    }
    variants = build_variants(scores_by_mode, by_period, config)
    aggregates = aggregate_variants(variants, periods, by_period, config)
    payload = {
        "stage": "stage36_ticket_preference_verifier_v3",
        "config": report_config(config),
        "feature_index": list(feature_index),
        "stage35_source_names": list(stage35["source_names"]),
        "evaluated_period_count": len(periods) - config.warmup_periods,
        "variants": [variant_report(v, aggregates[v["key"]]) for v in variants],
        "baselines": baseline_metrics_per_window(by_period, periods, config),
        "winner": pick_winner(aggregates),
    }
    write_outputs(payload, variants, config.output_dir)
    return payload


def load_policy_rows(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, list):
        raise TypeError(f"expected list of policy rows at {path}")
    return data


def load_stage35_memory(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise TypeError(f"expected stage35 memory mapping at {path}")
    if "historical_rankings_by_period" not in data:
        raise ValueError("stage35 memory missing historical_rankings_by_period")
    return dict(data)


def sort_periods(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted({str(row["period"]) for row in rows}, key=int))


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        period = str(row["period"])
        policy = str(row["policy"])
        grouped.setdefault(period, {})[policy] = dict(row)
    return grouped


def validate_period_shape(by_period: Mapping[str, Mapping[str, Any]]) -> None:
    expected = {
        "raw_top5",
        "front8_top5",
        "top4_fill1",
        "top3_fill2",
        "anchor_spread",
        "consensus_ticket",
        "neighbor_ticket",
        "anti_false_positive",
        "poisson_ev",
        "hit4_stable",
    }
    for period, policies in by_period.items():
        if set(policies) != expected:
            missing = expected - set(policies)
            extra = set(policies) - expected
            raise ValueError(f"period {period} policy mismatch missing={missing} extra={extra}")


def inject_stage35_features(
    by_period: dict[str, dict[str, dict[str, Any]]],
    stage35: Mapping[str, Any],
) -> None:
    historical = stage35["historical_rankings_by_period"]
    missing_periods = []
    for period, policies in by_period.items():
        rankings = historical.get(period)
        if rankings is None:
            missing_periods.append(period)
            for row in policies.values():
                features = dict(row.get("features") or {})
                for key in STAGE35_FEATURE_KEYS:
                    features[key] = 0
                row["features"] = features
            continue
        aug20 = frozenset(int(n) for n in rankings[0][:20]) if len(rankings) > 0 else frozenset()
        aug5 = frozenset(int(n) for n in rankings[0][:5]) if len(rankings) > 0 else frozenset()
        under = frozenset(int(n) for n in rankings[2]) if len(rankings) > 2 else frozenset()
        for row in policies.values():
            ticket = frozenset(int(n) for n in row["ticket"])
            features = dict(row.get("features") or {})
            features["stage35_aug20_overlap"] = len(ticket & aug20)
            features["stage35_aug5_overlap"] = len(ticket & aug5)
            features["stage35_underpredicted_overlap"] = len(ticket & under)
            row["features"] = features
    if missing_periods:
        raise ValueError(
            f"stage35 memory missing rankings for {len(missing_periods)} periods, "
            f"first={missing_periods[:3]}"
        )


def to_features(row: Mapping[str, Any], feature_index: Sequence[str]) -> np.ndarray:
    features = row["features"]
    return np.asarray([float(features[key]) for key in feature_index], dtype=np.float64)


def walk_forward_scores(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
    *,
    mode: str,
    config: Stage36V3Config,
) -> dict[str, dict[str, float]]:
    if mode == "regression":
        return walk_forward_regression(periods, by_period, feature_index, config=config)
    if mode == "pairwise":
        return walk_forward_pairwise(periods, by_period, feature_index, config=config)
    raise ValueError(f"unknown mode {mode}")


def walk_forward_regression(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
    *,
    config: Stage36V3Config,
) -> dict[str, dict[str, float]]:
    feature_matrix, hits_vector, row_period = stacked_dataset(periods, by_period, feature_index)
    period_slice = build_row_slices(row_period)
    regressor = None
    last_fit_size = 0
    scores: dict[str, dict[str, float]] = {}
    for index, period in enumerate(periods):
        if index < config.warmup_periods:
            continue
        train_upper = period_slice[period][0]
        if regressor is None or (train_upper - last_fit_size) >= config.refit_every:
            regressor = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=int(config.classifier_seed),
                early_stopping=False,
            )
            regressor.fit(feature_matrix[:train_upper], hits_vector[:train_upper])
            last_fit_size = train_upper
        scores[period] = score_period_regression(regressor, by_period[period], feature_index)
    return scores


def walk_forward_pairwise(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
    *,
    config: Stage36V3Config,
) -> dict[str, dict[str, float]]:
    classifier = None
    last_fit_periods = 0
    scores: dict[str, dict[str, float]] = {}
    seed = int(config.classifier_seed)
    for index, period in enumerate(periods):
        if index < config.warmup_periods:
            continue
        train_periods = periods[:index]
        if classifier is None or (len(train_periods) - last_fit_periods) >= config.refit_every:
            diffs, labels = pairwise_dataset(train_periods, by_period, feature_index)
            classifier = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=seed,
                early_stopping=False,
            )
            classifier.fit(diffs, labels)
            last_fit_periods = len(train_periods)
        scores[period] = score_period_pairwise(classifier, by_period[period], feature_index)
    return scores


def stacked_dataset(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    feature_rows: list[np.ndarray] = []
    hits: list[float] = []
    period_of_row: list[str] = []
    for period in periods:
        for policy in sorted(by_period[period]):
            row = by_period[period][policy]
            feature_rows.append(to_features(row, feature_index))
            hits.append(float(row["hits"]))
            period_of_row.append(period)
    return np.vstack(feature_rows), np.asarray(hits, dtype=np.float64), period_of_row


def build_row_slices(row_period: Sequence[str]) -> dict[str, tuple[int, int]]:
    slices: dict[str, list[int]] = {}
    for index, period in enumerate(row_period):
        slices.setdefault(period, [index, index])
        slices[period][1] = index + 1
    return {period: (int(values[0]), int(values[1])) for period, values in slices.items()}


def pairwise_dataset(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    diffs: list[np.ndarray] = []
    labels: list[int] = []
    for period in periods:
        policies = sorted(by_period[period])
        cache = {policy: to_features(by_period[period][policy], feature_index) for policy in policies}
        for left, right in combinations(policies, 2):
            hits_left = int(by_period[period][left]["hits"])
            hits_right = int(by_period[period][right]["hits"])
            if hits_left == hits_right:
                continue
            diff = cache[left] - cache[right]
            diffs.append(diff)
            labels.append(1 if hits_left > hits_right else 0)
            diffs.append(-diff)
            labels.append(0 if hits_left > hits_right else 1)
    if not diffs:
        raise ValueError("pairwise dataset is empty")
    return np.vstack(diffs), np.asarray(labels, dtype=np.int64)


def score_period_regression(
    regressor: HistGradientBoostingRegressor,
    policies: Mapping[str, Mapping[str, Any]],
    feature_index: Sequence[str],
) -> dict[str, float]:
    policy_names = sorted(policies)
    feature_matrix = np.vstack([to_features(policies[name], feature_index) for name in policy_names])
    predicted = regressor.predict(feature_matrix)
    return {policy_names[idx]: float(predicted[idx]) for idx in range(len(policy_names))}


def score_period_pairwise(
    classifier: HistGradientBoostingClassifier,
    policies: Mapping[str, Mapping[str, Any]],
    feature_index: Sequence[str],
) -> dict[str, float]:
    policy_names = sorted(policies)
    cache = np.vstack([to_features(policies[name], feature_index) for name in policy_names])
    n = len(policy_names)
    win_rates = np.zeros(n, dtype=np.float64)
    pairs: list[tuple[int, int]] = []
    diffs: list[np.ndarray] = []
    for i, j in combinations(range(n), 2):
        pairs.append((i, j))
        diffs.append(cache[i] - cache[j])
    probabilities = classifier.predict_proba(np.vstack(diffs))[:, 1]
    counts = np.zeros(n, dtype=np.int64)
    for idx, (i, j) in enumerate(pairs):
        win_rates[i] += probabilities[idx]
        win_rates[j] += 1.0 - probabilities[idx]
        counts[i] += 1
        counts[j] += 1
    return {policy_names[idx]: float(win_rates[idx] / counts[idx]) for idx in range(n)}


def build_variants(
    scores_by_mode: Mapping[str, Mapping[str, Mapping[str, float]]],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    config: Stage36V3Config,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for mode, period_scores in scores_by_mode.items():
        for gate_margin in config.gate_grid:
            decisions = pick_decisions(period_scores, by_period, gate_margin, config.fallback_policy)
            variants.append(
                {
                    "key": f"{mode}_gate_{format_gate(gate_margin)}",
                    "mode": mode,
                    "gate_margin": float(gate_margin),
                    "fallback_policy": config.fallback_policy,
                    "decisions": decisions,
                }
            )
    return variants


def format_gate(gate: float) -> str:
    return f"{gate:.2f}".replace(".", "p")


def pick_decisions(
    period_scores: Mapping[str, Mapping[str, float]],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    gate_margin: float,
    fallback_policy: str,
) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    for period, scores in period_scores.items():
        sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        winner_name, winner_score = sorted_scores[0]
        fallback_score = float(scores.get(fallback_policy, sorted_scores[-1][1]))
        margin = winner_score - fallback_score
        if margin < float(gate_margin):
            chosen_policy = fallback_policy
            gated = True
        else:
            chosen_policy = winner_name
            gated = False
        chosen_row = by_period[period][chosen_policy]
        decisions.append(
            {
                "period": period,
                "selected_policy": chosen_policy,
                "verifier_top_policy": winner_name,
                "verifier_top_score": round(float(winner_score), 6),
                "fallback_score": round(float(fallback_score), 6),
                "margin": round(float(margin), 6),
                "gated_to_fallback": bool(gated),
                "ticket": list(chosen_row["ticket"]),
                "hits": int(chosen_row["hits"]),
                "stake_unit": float(chosen_row.get("stake", BASE_STAKE)),
                "gross_prize_unit": float(chosen_row.get("gross_prize", 0.0)),
                "net_profit_unit": float(chosen_row.get("net_profit", 0.0)),
            }
        )
    return decisions


def aggregate_variants(
    variants: Sequence[Mapping[str, Any]],
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    config: Stage36V3Config,
) -> dict[str, dict[str, Any]]:
    aggregates: dict[str, dict[str, Any]] = {}
    for variant in variants:
        period_to_decision = {decision["period"]: decision for decision in variant["decisions"]}
        rows = verifier_rows(period_to_decision, config.multiplier)
        baseline_rows = baseline_period_rows(list(period_to_decision), by_period)
        full_metrics = metrics_for_rows(baseline_rows, rows)
        windowed = {
            f"last{window}": windowed_metrics(rows, baseline_rows, window)
            for window in config.last_windows
        }
        aggregates[variant["key"]] = {"full": full_metrics, **windowed}
    return aggregates


def verifier_rows(
    period_to_decision: Mapping[str, Mapping[str, Any]],
    multiplier: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    payouts = PAYOUT_TABLES[PLAY]
    for period, decision in sorted(period_to_decision.items(), key=lambda item: int(item[0])):
        stake = float(BASE_STAKE) * int(multiplier)
        gross = float(payouts.get(int(decision["hits"]), 0.0)) * int(multiplier)
        rows.append(
            {
                "period": period,
                "policy": "verifier",
                "ticket": list(decision["ticket"]),
                "hits": int(decision["hits"]),
                "stake": stake,
                "gross_prize": gross,
                "net_profit": gross - stake,
                "selected_policy": decision["selected_policy"],
                "gated_to_fallback": decision["gated_to_fallback"],
            }
        )
    return rows


def windowed_metrics(
    verifier: Sequence[Mapping[str, Any]],
    baseline_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    window: int,
) -> dict[str, Any]:
    periods = [row["period"] for row in verifier][-int(window):]
    keep = set(periods)
    scoped_verifier = [row for row in verifier if row["period"] in keep]
    scoped_baseline = {
        policy: [row for row in rows if row["period"] in keep]
        for policy, rows in baseline_rows.items()
    }
    return metrics_for_rows(scoped_baseline, scoped_verifier)


def baseline_period_rows(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {policy: [] for policy in BASELINE_POLICIES}
    for period in periods:
        for policy in BASELINE_POLICIES:
            row = by_period[period][policy]
            result[policy].append(
                {
                    "period": period,
                    "policy": policy,
                    "ticket": list(row["ticket"]),
                    "hits": int(row["hits"]),
                    "net_profit": float(row["net_profit"]),
                    "stake": float(row.get("stake", BASE_STAKE)),
                    "gross_prize": float(row.get("gross_prize", 0.0)),
                }
            )
    return result


def metrics_for_rows(
    baseline_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    verifier_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    metrics = {policy: row_metrics(rows) for policy, rows in baseline_rows.items()}
    metrics["verifier"] = row_metrics(verifier_rows)
    return metrics


def row_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "period_count": 0,
            "avg_hits": 0.0,
            "hit4_count": 0,
            "hit5_count": 0,
            "roi": 0.0,
            "roi_without_hit5": 0.0,
            "max_drawdown": 0.0,
            "total_net": 0.0,
            "gate_count": 0,
        }
    hits = [int(row["hits"]) for row in rows]
    nets = [float(row["net_profit"]) for row in rows]
    stakes = [float(row["stake"]) for row in rows]
    gross_no5 = [
        float(row["gross_prize"]) if int(row["hits"]) != 5 else 0.0 for row in rows
    ]
    total_stake = sum(stakes)
    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0
    for net in nets:
        cumulative += net
        if cumulative > peak:
            peak = cumulative
        max_dd = max(max_dd, peak - cumulative)
    gate_count = int(sum(1 for row in rows if row.get("gated_to_fallback")))
    return {
        "period_count": n,
        "avg_hits": round(sum(hits) / n, 6),
        "hit4_count": int(sum(1 for value in hits if value >= 4)),
        "hit5_count": int(sum(1 for value in hits if value >= 5)),
        "roi": round(sum(nets) / total_stake, 6) if total_stake else 0.0,
        "roi_without_hit5": round(
            (sum(gross_no5) - total_stake) / total_stake, 6
        ) if total_stake else 0.0,
        "max_drawdown": round(max_dd, 4),
        "total_net": round(sum(nets), 4),
        "gate_count": gate_count,
    }


def baseline_metrics_per_window(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    periods: Sequence[str],
    config: Stage36V3Config,
) -> dict[str, dict[str, Any]]:
    evaluated = list(periods[config.warmup_periods:])
    baseline_rows = baseline_period_rows(evaluated, by_period)
    full = {policy: row_metrics(rows) for policy, rows in baseline_rows.items()}
    result = {"full": full}
    for window in config.last_windows:
        scoped_periods = set(evaluated[-int(window):])
        scoped = {
            policy: [row for row in rows if row["period"] in scoped_periods]
            for policy, rows in baseline_rows.items()
        }
        result[f"last{window}"] = {policy: row_metrics(rows) for policy, rows in scoped.items()}
    return result


def variant_report(variant: Mapping[str, Any], aggregates: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "key": variant["key"],
        "mode": variant["mode"],
        "gate_margin": variant["gate_margin"],
        "fallback_policy": variant["fallback_policy"],
        "windows": aggregates,
    }


def pick_winner(aggregates: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    best_key = None
    best_score = -1e18
    best_metrics = None
    for key, windows in aggregates.items():
        last120 = windows.get("last120") or {}
        verifier = last120.get("verifier") or {}
        baseline_best = max(
            (last120[policy] for policy in BASELINE_POLICIES if policy in last120),
            key=lambda metric: float(metric.get("roi_without_hit5", 0.0)),
            default=None,
        )
        if baseline_best is None:
            continue
        delta = float(verifier.get("roi_without_hit5", 0.0)) - float(
            baseline_best.get("roi_without_hit5", 0.0)
        )
        if delta > best_score:
            best_score = delta
            best_key = key
            best_metrics = {
                "verifier_roi_no5_last120": verifier.get("roi_without_hit5"),
                "best_baseline_roi_no5_last120": baseline_best.get("roi_without_hit5"),
                "delta_roi_no5_last120": round(delta, 6),
                "verifier_dd_last120": verifier.get("max_drawdown"),
                "best_baseline_dd_last120": baseline_best.get("max_drawdown"),
            }
    return {
        "key": best_key,
        "metrics": best_metrics,
        "recommendation": (
            "promote_v3"
            if best_metrics is not None
            and float(best_metrics.get("delta_roi_no5_last120") or 0.0) > 0
            and float(best_metrics.get("verifier_dd_last120") or 0.0)
            <= float(best_metrics.get("best_baseline_dd_last120") or 0.0)
            else "hold"
        ),
    }


def report_config(config: Stage36V3Config) -> dict[str, Any]:
    return {
        "policy_rows": str(config.policy_rows),
        "stage35_memory": str(config.stage35_memory),
        "output_dir": str(config.output_dir),
        "warmup_periods": int(config.warmup_periods),
        "refit_every": int(config.refit_every),
        "multiplier": int(config.multiplier),
        "last_windows": list(config.last_windows),
        "classifier_seed": int(config.classifier_seed),
        "modes": list(config.modes),
        "gate_grid": list(config.gate_grid),
        "fallback_policy": config.fallback_policy,
    }


def write_outputs(
    payload: Mapping[str, Any],
    variants: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage36_v3_report.json", dict(payload))
    write_json(
        output_dir / "stage36_v3_variant_decisions.json",
        [
            {
                "key": variant["key"],
                "mode": variant["mode"],
                "gate_margin": variant["gate_margin"],
                "decisions": variant["decisions"],
            }
            for variant in variants
        ],
    )
    (output_dir / "stage36_v3_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage36 v3 ticket preference verifier (Stage35-aware features)", ""]
    lines.append(f"evaluated_period_count: `{payload['evaluated_period_count']}`")
    lines.append(f"feature_count: `{len(payload['feature_index'])}`")
    lines.append(f"stage35_sources: `{payload['stage35_source_names']}`")
    winner = payload["winner"]
    lines.append(f"winner_key: `{winner.get('key')}`")
    lines.append(f"recommendation: `{winner.get('recommendation')}`")
    if winner.get("metrics"):
        lines.append("")
        lines.append("## Winner detail (last120)")
        lines.append("")
        for key, value in winner["metrics"].items():
            lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Baselines", ""])
    base = payload["baselines"]
    for window_name in ("last60", "last120", "last240"):
        if window_name not in base:
            continue
        lines.extend(["", f"### {window_name}", ""])
        lines.append("| policy | n | hit4 | hit5 | ROI no5 | DD |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for policy in BASELINE_POLICIES:
            row = base[window_name][policy]
            lines.append(metric_md(policy, row))
    lines.extend(["", "## Variants vs best baseline (last120 ROI no5)", ""])
    lines.append("| key | mode | gate | gate_count | hit4 | hit5 | ROI no5 | DD | Δvs best | gain |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for variant in payload["variants"]:
        last120 = variant["windows"].get("last120") or {}
        verifier = last120.get("verifier") or {}
        baseline_best = max(
            (last120[policy] for policy in BASELINE_POLICIES if policy in last120),
            key=lambda metric: float(metric.get("roi_without_hit5", 0.0)),
            default={"roi_without_hit5": 0.0},
        )
        delta = float(verifier.get("roi_without_hit5", 0.0)) - float(
            baseline_best.get("roi_without_hit5", 0.0)
        )
        gain = "win" if delta > 0 else "lose"
        lines.append(
            f"| {variant['key']} | {variant['mode']} | {variant['gate_margin']:.2f} | "
            f"{verifier.get('gate_count', 0)} | {verifier.get('hit4_count', 0)} | "
            f"{verifier.get('hit5_count', 0)} | {verifier.get('roi_without_hit5', 0.0)} | "
            f"{verifier.get('max_drawdown', 0.0)} | {round(delta, 6)} | {gain} |"
        )
    return "\n".join(lines) + "\n"


def metric_md(policy: str, row: Mapping[str, Any]) -> str:
    return (
        f"| {policy} | {row['period_count']} | {row['hit4_count']} | {row['hit5_count']} | "
        f"{row['roi_without_hit5']} | {row['max_drawdown']} |"
    )


def parse_args(argv: list[str] | None = None) -> Stage36V3Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-rows", type=Path, default=DEFAULT_POLICY_ROWS)
    parser.add_argument("--stage35-memory", type=Path, default=DEFAULT_STAGE35_MEMORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--warmup-periods", type=int, default=60)
    parser.add_argument("--refit-every", type=int, default=20)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--last-windows", default="60,120,240")
    parser.add_argument("--classifier-seed", type=int, default=20260519)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--gate-grid", default=",".join(f"{g:.2f}" for g in DEFAULT_GATE_GRID))
    parser.add_argument("--fallback-policy", default=DEFAULT_FALLBACK)
    args = parser.parse_args(argv)
    windows = tuple(int(item.strip()) for item in args.last_windows.split(",") if item.strip())
    modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    grid = tuple(float(item.strip()) for item in args.gate_grid.split(",") if item.strip())
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}, expected one of {MODES}")
    return Stage36V3Config(
        policy_rows=args.policy_rows,
        stage35_memory=args.stage35_memory,
        output_dir=args.output_dir,
        warmup_periods=args.warmup_periods,
        refit_every=args.refit_every,
        multiplier=args.multiplier,
        last_windows=windows,
        classifier_seed=args.classifier_seed,
        modes=modes,
        gate_grid=grid,
        fallback_policy=args.fallback_policy,
    )


def main(argv: list[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps({"winner": payload["winner"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
