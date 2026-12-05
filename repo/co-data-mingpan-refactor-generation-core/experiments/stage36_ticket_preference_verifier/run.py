"""Stage36: ticket preference verifier (DPO-flavored pointwise classifier).

Stage24 produces, per validation period, 10 candidate xuan5 tickets - one per
hand-written policy (`raw_top5`, `front8_top5`, `top4_fill1`, `top3_fill2`,
`anchor_spread`, `consensus_ticket`, `neighbor_ticket`, `anti_false_positive`,
`poisson_ev`, `hit4_stable`). Each row records the ticket features and the
ground-truth hit count.

Stage36 trains a classifier `P(hits >= 4 | features)` using only history strictly
before the prediction period (walk-forward, leakage-safe), then picks the
policy whose ticket scores highest. We compare the verifier policy against:

- `raw_top5`: the protected top-5 baseline.
- `top3_fill2`: Stage25's adaptive default.
- `hit4_stable`: a hand-tuned policy that already targets hit4+.

The verifier counts as a win if it strictly improves `roi_without_hit5` on the
last120 window AND does not worsen `max_drawdown` vs the strongest baseline
policy.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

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
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "reports"
    / "experiments"
    / "v48_ticket_preference_verifier_20260518"
)
FEATURE_KEYS = (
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
BASELINE_POLICIES = ("raw_top5", "top3_fill2", "hit4_stable")
PLAY = "xuan5"


@dataclass(frozen=True)
class Stage36Config:
    policy_rows: Path
    output_dir: Path
    warmup_periods: int
    refit_every: int
    multiplier: int
    last_windows: tuple[int, ...]
    classifier_seed: int


def run(config: Stage36Config) -> dict[str, Any]:
    rows = load_policy_rows(config.policy_rows)
    periods = sort_periods(rows)
    by_period = group_by_period(rows)
    validate_period_shape(by_period)
    feature_index = build_feature_index(rows)
    verifier_decisions, train_diag = walk_forward_verifier(
        periods, by_period, feature_index, config=config
    )
    aggregates = aggregate(periods, by_period, verifier_decisions, config=config)
    payload = {
        "stage": "stage36_ticket_preference_verifier",
        "config": report_config(config),
        "training_diagnostics": train_diag,
        "period_count": len(periods),
        "evaluated_period_count": len(verifier_decisions),
        "policies_compared": list(BASELINE_POLICIES),
        "windows": aggregates["windows"],
        "verifier_vs_baseline": aggregates["comparison"],
        "verdict": verdict(aggregates),
    }
    write_outputs(payload, verifier_decisions, config.output_dir)
    return payload


def load_policy_rows(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, list):
        raise TypeError(f"expected list of policy rows at {path}")
    return data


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


def build_feature_index(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    sample = rows[0].get("features") or {}
    keys = tuple(key for key in FEATURE_KEYS if key in sample)
    if len(keys) < 10:
        raise ValueError(f"expected at least 10 features, got {keys}")
    return keys


def to_features(row: Mapping[str, Any], feature_index: Sequence[str]) -> np.ndarray:
    features = row["features"]
    return np.asarray([float(features[key]) for key in feature_index], dtype=np.float64)


def walk_forward_verifier(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
    *,
    config: Stage36Config,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feature_matrix, label_vector, row_period = stacked_dataset(periods, by_period, feature_index)
    period_to_row_slice = build_row_slices(row_period, periods)
    classifier: HistGradientBoostingClassifier | None = None
    last_fit_size = 0
    refits = 0
    decisions: list[dict[str, Any]] = []
    for index, period in enumerate(periods):
        if index < config.warmup_periods:
            continue
        train_upper = period_to_row_slice[period][0]
        if classifier is None or (train_upper - last_fit_size) >= config.refit_every:
            classifier = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=int(config.classifier_seed),
                early_stopping=False,
            )
            classifier.fit(feature_matrix[:train_upper], label_vector[:train_upper])
            last_fit_size = train_upper
            refits += 1
        decisions.append(score_period(classifier, period, by_period[period], feature_index))
    diagnostics = {
        "feature_index": list(feature_index),
        "training_rows_total": int(feature_matrix.shape[0]),
        "positive_rate": round(float(label_vector.mean()), 6),
        "refit_count": refits,
        "refit_every": int(config.refit_every),
        "warmup_periods": int(config.warmup_periods),
    }
    return decisions, diagnostics


def stacked_dataset(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    feature_index: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    feature_rows: list[np.ndarray] = []
    labels: list[int] = []
    period_of_row: list[str] = []
    for period in periods:
        for policy in sorted(by_period[period]):
            row = by_period[period][policy]
            feature_rows.append(to_features(row, feature_index))
            labels.append(int(row["hits"] >= 4))
            period_of_row.append(period)
    return np.vstack(feature_rows), np.asarray(labels, dtype=np.int64), period_of_row


def build_row_slices(row_period: Sequence[str], periods: Sequence[str]) -> dict[str, tuple[int, int]]:
    slices: dict[str, list[int]] = {}
    for index, period in enumerate(row_period):
        slices.setdefault(period, [index, index])
        slices[period][1] = index + 1
    return {period: (int(low[0]), int(low[1])) for period, low in slices.items()}


def score_period(
    classifier: HistGradientBoostingClassifier,
    period: str,
    policies: Mapping[str, Mapping[str, Any]],
    feature_index: Sequence[str],
) -> dict[str, Any]:
    policy_names = sorted(policies)
    feature_matrix = np.vstack([to_features(policies[name], feature_index) for name in policy_names])
    probabilities = classifier.predict_proba(feature_matrix)[:, 1]
    scored = sorted(
        (
            {
                "policy": policy_names[idx],
                "p_hit4plus": round(float(probabilities[idx]), 8),
                "ticket": list(policies[policy_names[idx]]["ticket"]),
                "hits": int(policies[policy_names[idx]]["hits"]),
                "net_profit": float(policies[policy_names[idx]]["net_profit"]),
            }
            for idx in range(len(policy_names))
        ),
        key=lambda item: (item["p_hit4plus"], item["hits"]),
        reverse=True,
    )
    winner = scored[0]
    return {
        "period": period,
        "winner_policy": winner["policy"],
        "winner_p_hit4plus": winner["p_hit4plus"],
        "winner_ticket": winner["ticket"],
        "winner_hits": winner["hits"],
        "winner_net_profit": winner["net_profit"],
        "scored_policies": scored,
    }


def aggregate(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    decisions: Sequence[Mapping[str, Any]],
    *,
    config: Stage36Config,
) -> dict[str, Any]:
    period_list = [str(decision["period"]) for decision in decisions]
    baseline_rows = baseline_period_rows(period_list, by_period)
    verifier_rows = verifier_period_rows(decisions, config.multiplier)
    full_metrics = metrics_for_rows(baseline_rows, verifier_rows)
    window_metrics = {}
    for window in config.last_windows:
        scoped_periods = period_list[-int(window) :] if len(period_list) > int(window) else list(period_list)
        scoped_baseline = {
            policy: [row for row in rows if row["period"] in set(scoped_periods)]
            for policy, rows in baseline_rows.items()
        }
        scoped_verifier = [row for row in verifier_rows if row["period"] in set(scoped_periods)]
        window_metrics[f"last{window}"] = metrics_for_rows(scoped_baseline, scoped_verifier)
    comparison = comparison_table(full_metrics, window_metrics)
    return {
        "windows": {"full": full_metrics, **window_metrics},
        "comparison": comparison,
    }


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


def verifier_period_rows(
    decisions: Sequence[Mapping[str, Any]],
    multiplier: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    payouts = PAYOUT_TABLES[PLAY]
    for decision in decisions:
        stake = float(BASE_STAKE) * int(multiplier)
        gross = float(payouts.get(int(decision["winner_hits"]), 0.0)) * int(multiplier)
        rows.append(
            {
                "period": decision["period"],
                "policy": "verifier",
                "ticket": list(decision["winner_ticket"]),
                "hits": int(decision["winner_hits"]),
                "stake": stake,
                "gross_prize": gross,
                "net_profit": gross - stake,
                "selected_policy": decision["winner_policy"],
            }
        )
    return rows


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
        }
    hits = [int(row["hits"]) for row in rows]
    nets = [float(row["net_profit"]) for row in rows]
    stakes = [float(row["stake"]) for row in rows]
    gross_no5 = [
        float(row["gross_prize"]) - (float(row["gross_prize"]) if int(row["hits"]) == 5 else 0.0)
        for row in rows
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
    }


def comparison_table(
    full_metrics: Mapping[str, Mapping[str, Any]],
    window_metrics: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    table = {}
    for window_name, metrics in {"full": full_metrics, **window_metrics}.items():
        verifier = metrics["verifier"]
        rows = []
        for policy in BASELINE_POLICIES:
            base = metrics[policy]
            rows.append(
                {
                    "policy": policy,
                    "baseline_roi_no5": base["roi_without_hit5"],
                    "verifier_roi_no5": verifier["roi_without_hit5"],
                    "delta_roi_no5": round(
                        verifier["roi_without_hit5"] - base["roi_without_hit5"], 6
                    ),
                    "baseline_hit4": base["hit4_count"],
                    "verifier_hit4": verifier["hit4_count"],
                    "delta_hit4": verifier["hit4_count"] - base["hit4_count"],
                    "baseline_dd": base["max_drawdown"],
                    "verifier_dd": verifier["max_drawdown"],
                    "delta_dd": round(verifier["max_drawdown"] - base["max_drawdown"], 4),
                }
            )
        table[window_name] = rows
    return table


def verdict(aggregates: Mapping[str, Any]) -> dict[str, Any]:
    last120 = aggregates["windows"].get("last120") or {}
    verifier = last120.get("verifier", {})
    best_baseline = max(
        (last120[policy] for policy in BASELINE_POLICIES if policy in last120),
        key=lambda metric: float(metric.get("roi_without_hit5", 0.0)),
        default=None,
    )
    if best_baseline is None:
        return {"recommendation": "insufficient_data", "verifier_wins_last120": False}
    delta_roi = float(verifier.get("roi_without_hit5", 0.0)) - float(
        best_baseline.get("roi_without_hit5", 0.0)
    )
    delta_dd = float(verifier.get("max_drawdown", 0.0)) - float(
        best_baseline.get("max_drawdown", 0.0)
    )
    wins = delta_roi > 0 and delta_dd <= 0
    recommendation = "promote_verifier" if wins else "verifier_does_not_improve"
    return {
        "delta_roi_no5_vs_best_baseline_last120": round(delta_roi, 6),
        "delta_dd_vs_best_baseline_last120": round(delta_dd, 4),
        "verifier_wins_last120": bool(wins),
        "recommendation": recommendation,
    }


def report_config(config: Stage36Config) -> dict[str, Any]:
    return {
        "policy_rows": str(config.policy_rows),
        "output_dir": str(config.output_dir),
        "warmup_periods": int(config.warmup_periods),
        "refit_every": int(config.refit_every),
        "multiplier": int(config.multiplier),
        "last_windows": list(config.last_windows),
        "classifier_seed": int(config.classifier_seed),
    }


def write_outputs(
    payload: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage36_ticket_preference_verifier_report.json", dict(payload))
    write_json(output_dir / "stage36_verifier_predictions.json", list(decisions))
    (output_dir / "stage36_ticket_preference_verifier_summary.md").write_text(
        markdown_report(payload), encoding="utf-8"
    )


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage36 ticket preference verifier", ""]
    lines.append(f"evaluated periods: `{payload['evaluated_period_count']}`")
    lines.append(f"feature count: `{len(payload['training_diagnostics']['feature_index'])}`")
    lines.append(f"refits: `{payload['training_diagnostics']['refit_count']}`")
    lines.append(f"positive rate: `{payload['training_diagnostics']['positive_rate']}`")
    lines.extend(["", "## Window metrics", ""])
    for window_name, metrics in payload["windows"].items():
        lines.extend(["", f"### {window_name}", ""])
        lines.append("| policy | n | avg_hits | hit4 | hit5 | ROI | ROI no5 | DD | net |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for policy in ("verifier", *BASELINE_POLICIES):
            row = metrics[policy]
            lines.append(metric_row(policy, row))
    lines.extend(["", "## Verifier vs baselines (delta = verifier - baseline)", ""])
    for window_name, rows in payload["verifier_vs_baseline"].items():
        lines.extend(["", f"### {window_name}", ""])
        lines.append("| baseline | ΔROI no5 | Δhit4 | ΔDD |")
        lines.append("|---|---:|---:|---:|")
        for row in rows:
            lines.append(delta_row(row))
    verdict_block = payload["verdict"]
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- ΔROI_no5 vs best baseline last120: `{verdict_block.get('delta_roi_no5_vs_best_baseline_last120')}`",
            f"- ΔDD vs best baseline last120: `{verdict_block.get('delta_dd_vs_best_baseline_last120')}`",
            f"- verifier_wins_last120: `{verdict_block.get('verifier_wins_last120')}`",
            f"- recommendation: `{verdict_block.get('recommendation')}`",
        ]
    )
    return "\n".join(lines) + "\n"


def metric_row(policy: str, row: Mapping[str, Any]) -> str:
    return (
        f"| {policy} | {row['period_count']} | {row['avg_hits']} | {row['hit4_count']} | "
        f"{row['hit5_count']} | {row['roi']} | {row['roi_without_hit5']} | "
        f"{row['max_drawdown']} | {row['total_net']} |"
    )


def delta_row(row: Mapping[str, Any]) -> str:
    return (
        f"| {row['policy']} | {row['delta_roi_no5']} | {row['delta_hit4']} | "
        f"{row['delta_dd']} |"
    )


def parse_args(argv: list[str] | None = None) -> Stage36Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-rows", type=Path, default=DEFAULT_POLICY_ROWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--warmup-periods", type=int, default=60)
    parser.add_argument("--refit-every", type=int, default=20)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--last-windows", default="60,120,240")
    parser.add_argument("--classifier-seed", type=int, default=20260518)
    args = parser.parse_args(argv)
    windows = tuple(int(item.strip()) for item in args.last_windows.split(",") if item.strip())
    if not windows:
        raise ValueError("at least one last-window is required")
    return Stage36Config(
        policy_rows=args.policy_rows,
        output_dir=args.output_dir,
        warmup_periods=args.warmup_periods,
        refit_every=args.refit_every,
        multiplier=args.multiplier,
        last_windows=windows,
        classifier_seed=args.classifier_seed,
    )


def main(argv: list[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps({"verdict": payload["verdict"], "comparison_last120": payload["verifier_vs_baseline"].get("last120")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
