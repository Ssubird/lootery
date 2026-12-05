#!/usr/bin/env python3
"""Push the anchor objective into upstream policy rows before verifier training."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline import base_model_versions as base_versions
from co_data_mingpan.anchor_pipeline import source_anchor_training as source_training
from co_data_mingpan.domain.selection import LEGACY_JACCARD_EQUIVALENT
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier
from co_data_mingpan.predict import verifier_generation

ROOT = Path(__file__).resolve().parents[3]
REPORT_BASENAME = "upstream_anchor_rows_lab"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
VARIANTS = ("direct_source", "anchor_source", "upstream_anchor_rows")


@dataclass(frozen=True)
class Config:
    history_path: Path
    archive_root: Path
    experiments_dir: Path
    output_dir: Path
    target_count: int
    lag_periods: tuple[int, ...]
    topk_size: int
    max_main: int
    max_exploration: int
    max_shared_numbers: int
    classifier_seed: int
    max_pairs_per_period: int


@dataclass(frozen=True)
class TrainedVariant:
    version: base_versions.BaseVersion
    variant: str
    rows: list[dict[str, Any]]
    events: dict[str, list[int]]
    residual_memory: dict[str, Any]
    classifier: Any
    training_pairs: int
    training_seconds: float


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    started = time.time()
    history = verifier.load_history(config.history_path)
    actual_by_period = {str(row["period"]): set(row["numbers"]) for row in history}
    versions = base_versions.load_versions(config.experiments_dir)
    targets = base_versions.select_targets(base_version_config(config), versions, actual_by_period)
    rows = run_experiment(config, history, actual_by_period, versions, targets)
    current = run_current(config, history, actual_by_period, versions)
    payload = build_payload(config, versions, targets, rows, current, started)
    write_outputs(config.output_dir, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Upstream anchor rows lab")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--experiments-dir", type=Path, default=ROOT / "reports" / "experiments")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-count", type=int, default=8)
    parser.add_argument("--lag-periods", default="1")
    parser.add_argument("--topk-size", type=int, default=30)
    parser.add_argument("--max-main", type=int, default=5)
    parser.add_argument("--max-exploration", type=int, default=2)
    parser.add_argument("--max-shared-numbers", type=int, default=LEGACY_JACCARD_EQUIVALENT)
    parser.add_argument("--classifier-seed", type=int, default=42)
    parser.add_argument("--max-pairs-per-period", type=int, default=250)
    args = parser.parse_args(argv)
    return Config(
        history_path=args.history,
        archive_root=args.archive_root,
        experiments_dir=args.experiments_dir,
        output_dir=args.output_dir,
        target_count=int(args.target_count),
        lag_periods=source_training.parse_lags(str(args.lag_periods)),
        topk_size=int(args.topk_size),
        max_main=int(args.max_main),
        max_exploration=int(args.max_exploration),
        max_shared_numbers=int(args.max_shared_numbers),
        classifier_seed=int(args.classifier_seed),
        max_pairs_per_period=int(args.max_pairs_per_period),
    )


def base_version_config(config: Config) -> base_versions.ExperimentConfig:
    return base_versions.ExperimentConfig(
        history_path=config.history_path,
        archive_root=config.archive_root,
        experiments_dir=config.experiments_dir,
        output_dir=config.output_dir,
        target_count=config.target_count,
        lag_periods=config.lag_periods,
        topk_size=config.topk_size,
        max_main=config.max_main,
        max_exploration=config.max_exploration,
        max_shared_numbers=config.max_shared_numbers,
        classifier_seed=config.classifier_seed,
        max_pairs_per_period=config.max_pairs_per_period,
    )


def run_experiment(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    versions: Sequence[base_versions.BaseVersion],
    targets: Sequence[str],
) -> list[dict[str, Any]]:
    cache: dict[tuple[str, str], TrainedVariant] = {}
    output: list[dict[str, Any]] = []
    for target in targets:
        daily = base_versions.load_daily_report(config.archive_root, target)
        for lag in config.lag_periods:
            version = base_versions.select_version_for_lag(target, versions, lag)
            if version is None:
                raise ValueError(f"missing version target={target} lag={lag}")
            for variant in VARIANTS:
                trained = cached_train(config, history, actual_by_period, version, variant, cache)
                output.append(run_target(config, history, actual_by_period, daily, target, lag, trained))
                print(f"[upstream-anchor] target={target} lag={lag} base={version.stamp} variant={variant} done", flush=True)
    return output


def cached_train(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    version: base_versions.BaseVersion,
    variant: str,
    cache: dict[tuple[str, str], TrainedVariant],
) -> TrainedVariant:
    key = (version.stamp, variant)
    if key not in cache:
        cache[key] = train_variant(config, history, actual_by_period, version, variant)
    return cache[key]


def train_variant(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    version: base_versions.BaseVersion,
    variant: str,
) -> TrainedVariant:
    started = time.time()
    raw_rows = verifier.load_rows(version.policy_rows_path)
    rows = anchorized_rows(raw_rows, actual_by_period) if variant == "upstream_anchor_rows" else raw_rows
    events = verifier.load_events(version.base_events_path)
    residual_memory = verifier.load_residual_memory(version.residual_memory_path)
    cfg = verifier_config(config, version)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    by_period = verifier.group_by_period(rows)
    candidates = verifier.build_candidates(periods, events, residual_memory, by_period, actual_by_period, cfg)
    objective = "direct_source" if variant == "direct_source" else "anchor_source"
    evaluations = source_training.objective_evaluations(objective, candidates, actual_by_period, cfg.multiplier)
    features = verifier.compute_all_features(periods, candidates, evaluations, events, residual_memory, by_period, history, cfg)
    x_rows, labels = verifier.pairwise_dataset(periods, features, evaluations, cfg)
    classifier = verifier.make_classifier(cfg)
    classifier.fit(x_rows, labels)
    return TrainedVariant(version, variant, rows, events, residual_memory, classifier, len(labels), round(time.time() - started, 3))


def anchorized_rows(rows: Sequence[Mapping[str, Any]], actual_by_period: Mapping[str, set[int]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        period = str(row["period"])
        if period not in actual_by_period:
            raise ValueError(f"missing actual for source row period {period}")
        evaluation = source_training.anchor_evaluation(period, row["ticket"], actual_by_period[period])
        item = dict(row)
        item.update({key: evaluation[key] for key in ("hits", "stake", "gross_prize", "net_profit", "hit5_gross", "net_profit_no_hit5")})
        item["direct_hits_before_anchorization"] = row.get("hits")
        output.append(item)
    return output


def verifier_config(config: Config, version: base_versions.BaseVersion) -> verifier.PairwiseVerifierConfig:
    return verifier.PairwiseVerifierConfig(
        history_path=config.history_path,
        base_events=version.base_events_path,
        policy_rows=version.policy_rows_path,
        residual_memory=version.residual_memory_path,
        pattern_mining_dir=verifier.DEFAULT_PATTERN_DIR,
        output_dir=config.output_dir,
        classifier_seed=config.classifier_seed,
        topk_size=config.topk_size,
        max_pairs_per_period=config.max_pairs_per_period,
    )


def run_target(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    daily: Mapping[str, Any],
    target: str,
    requested_lag: int,
    trained: TrainedVariant,
) -> dict[str, Any]:
    services = verifier_generation.VerifierGenerationServices.production()
    forward = verifier_generation.build(
        verifier_generation.VerifierForwardRequest(
            target_period=target,
            upstream_rankings=trained.events,
            current_upstream_ranking=verifier_generation.load_current_upstream_ranking(
                trained.version.base_events_path,
            ),
            residual_memory=trained.residual_memory,
            train_rows=trained.rows,
            actual_by_period=actual_by_period,
            config=verifier_config(config, trained.version),
        ),
        services,
    )
    scores = verifier.score_period(forward.candidates, forward.features, trained.classifier)
    portfolio = source_training.select_portfolio(config_for_source_training(config), forward, scores)
    row = source_training.evaluation_row(target, requested_lag, trained_for_source_training(trained), portfolio, actual_by_period[target])
    row["variant"] = trained.variant
    row["objective"] = trained.variant
    return row


def config_for_source_training(config: Config) -> source_training.Config:
    return source_training.Config(
        history_path=config.history_path,
        archive_root=config.archive_root,
        experiments_dir=config.experiments_dir,
        output_dir=config.output_dir,
        target_count=config.target_count,
        lag_periods=config.lag_periods,
        topk_size=config.topk_size,
        max_main=config.max_main,
        max_exploration=config.max_exploration,
        max_shared_numbers=config.max_shared_numbers,
        classifier_seed=config.classifier_seed,
        max_pairs_per_period=config.max_pairs_per_period,
    )


def trained_for_source_training(trained: TrainedVariant) -> source_training.TrainedVerifier:
    return source_training.TrainedVerifier(
        version=trained.version,
        objective=trained.variant,
        rows=trained.rows,
        events=trained.events,
        residual_memory=trained.residual_memory,
        classifier=trained.classifier,
        training_pairs=trained.training_pairs,
        training_seconds=trained.training_seconds,
    )


def run_current(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    versions: Sequence[base_versions.BaseVersion],
) -> dict[str, Any]:
    daily = source_training.read_json(ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    target = str((daily.get("target") or {}).get("period") or "")
    version = max((item for item in versions if int(item.cutoff) < int(target)), key=lambda item: int(item.cutoff))
    output: dict[str, Any] = {"target": target, "base_stamp": version.stamp, "base_cutoff": version.cutoff}
    for variant in VARIANTS:
        trained = train_variant(config, history, actual_by_period, version, variant)
        services = verifier_generation.VerifierGenerationServices.production()
        forward = verifier_generation.build(
            verifier_generation.VerifierForwardRequest(
                target_period=target,
                upstream_rankings=trained.events,
                current_upstream_ranking=verifier_generation.load_current_upstream_ranking(
                    trained.version.base_events_path,
                ),
                residual_memory=trained.residual_memory,
                train_rows=trained.rows,
                actual_by_period=actual_by_period,
                config=verifier_config(config, version),
            ),
            services,
        )
        scores = verifier.score_period(forward.candidates, forward.features, trained.classifier)
        portfolio = source_training.select_portfolio(config_for_source_training(config), forward, scores)
        output[variant] = source_training.current_view(portfolio)
    return output


def build_payload(
    config: Config,
    versions: Sequence[base_versions.BaseVersion],
    targets: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    current: Mapping[str, Any],
    started: float,
) -> dict[str, Any]:
    return {
        "component": REPORT_BASENAME,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - started, 3),
        "architecture": {
            "upstream_change": "Policy rows are anchorized before candidate generation, cadence features, and verifier training.",
            "variants": list(VARIANTS),
        },
        "data_scope": scope(config, versions, targets),
        "summary": summary(rows),
        "current": current,
        "rows": list(rows),
    }


def scope(config: Config, versions: Sequence[base_versions.BaseVersion], targets: Sequence[str]) -> dict[str, Any]:
    return {
        "targets": list(targets),
        "lag_periods": list(config.lag_periods),
        "max_pairs_per_period": config.max_pairs_per_period,
        "available_base_versions": len(versions),
        "base_cutoff_min": versions[0].cutoff,
        "base_cutoff_max": versions[-1].cutoff,
    }


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = {variant: [row for row in rows if row["variant"] == variant] for variant in VARIANTS}
    result = {variant: objective_summary(grouped[variant]) for variant in VARIANTS}
    result["delta_upstream_minus_anchor_source"] = deltas(result["upstream_anchor_rows"], result["anchor_source"])
    result["delta_upstream_minus_direct"] = deltas(result["upstream_anchor_rows"], result["direct_source"])
    result["winner"] = max(VARIANTS, key=lambda name: result[name]["best_anchor_avg"])
    return result


def objective_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "main1_anchor_avg": avg(rows, "main1_anchor_hits"),
        "best_anchor_avg": avg(rows, "best_anchor_hits"),
        "avg_anchor_ticket_avg": avg(rows, "avg_anchor_hits"),
        "main1_band_avg": avg(rows, "main1_band_hits"),
        "best_band_avg": avg(rows, "best_band_hits"),
        "main1_direct_avg": avg(rows, "main1_direct_hits"),
        "best_direct_avg": avg(rows, "best_direct_hits"),
        "band_union_avg": avg(rows, "band_union_hits"),
        "band_union_expected_avg": avg(rows, "band_union_expected"),
        "band_union_lift": safe_ratio(avg(rows, "band_union_hits"), avg(rows, "band_union_expected")),
        "last6_best_anchor": [int(row["best_anchor_hits"]) for row in rows[-6:]],
    }


def deltas(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, float]:
    keys = ("main1_anchor_avg", "best_anchor_avg", "avg_anchor_ticket_avg", "band_union_lift")
    return {key: round(float(left[key]) - float(right[key]), 6) for key in keys}


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{REPORT_BASENAME}.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Upstream Anchor Rows Lab", ""]
    lines.extend(scope_lines(payload))
    lines.extend(summary_lines(payload["summary"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines).rstrip() + "\n"


def scope_lines(payload: Mapping[str, Any]) -> list[str]:
    data = payload["data_scope"]
    return [
        "## Scope",
        "",
        f"- targets: `{', '.join(data['targets'])}`",
        f"- lags: `{data['lag_periods']}`",
        f"- max_pairs_per_period: `{data['max_pairs_per_period']}`",
        f"- runtime_seconds: `{payload['runtime_seconds']}`",
    ]


def summary_lines(data: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Summary", ""]
    lines.append("| variant | n | main1 anchor | best anchor | avg anchor | band union | lift | main1 direct | last6 best |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for variant in VARIANTS:
        row = data[variant]
        lines.append(
            f"| {variant} | {row['n']} | {row['main1_anchor_avg']:.3f} | {row['best_anchor_avg']:.3f} | "
            f"{row['avg_anchor_ticket_avg']:.3f} | {row['band_union_avg']:.3f} | {row['band_union_lift']:.3f} | "
            f"{row['main1_direct_avg']:.3f} | `{row['last6_best_anchor']}` |"
        )
    lines.append(f"- winner: `{data['winner']}`")
    lines.append(f"- delta_upstream_minus_anchor_source: `{data['delta_upstream_minus_anchor_source']}`")
    lines.append(f"- delta_upstream_minus_direct: `{data['delta_upstream_minus_direct']}`")
    return lines


def current_lines(current: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Current", "", f"- target: `{current['target']}` base `{current['base_stamp']}` cutoff `{current['base_cutoff']}`"]
    for variant in VARIANTS:
        row = current[variant]
        lines.append(f"- {variant}: `{row['main1_copy']}` band `{row['main1_band_copy']}`")
    return lines


def avg(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 6) if rows else 0.0


def safe_ratio(left: float, right: float) -> float:
    return round(left / right, 6) if right else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
