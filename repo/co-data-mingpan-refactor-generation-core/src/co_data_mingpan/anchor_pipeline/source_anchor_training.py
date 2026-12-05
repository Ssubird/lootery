#!/usr/bin/env python3
"""Retrain the pairwise verifier against an anchor-centered objective."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline import base_model_versions as base_versions
from co_data_mingpan.domain.forward import ForwardBuildResult
from co_data_mingpan.domain.selection import LEGACY_JACCARD_EQUIVALENT, ScoredPortfolioRequest
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier
from co_data_mingpan.predict import verifier_generation

ROOT = Path(__file__).resolve().parents[3]
REPORT_BASENAME = "source_anchor_training_lab"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
DEFAULT_TARGET_COUNT = 6
DEFAULT_LAGS = (1,)
DEFAULT_MAX_PAIRS = 250
KENO8_RANDOM_RATE = 0.25
TICKET_SIZE = 5
BASE_STAKE = 10.0
ANCHOR_PAYOUT = {0: 0.0, 1: 0.0, 2: 3.0, 3: 53.0, 4: 1000.0, 5: 10000.0}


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
class TrainedVerifier:
    version: base_versions.BaseVersion
    objective: str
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
    targets = base_versions.select_targets(to_base_version_config(config), versions, actual_by_period)
    rows = run_experiment(config, history, actual_by_period, versions, targets)
    current = run_current(config, history, actual_by_period, versions)
    payload = build_payload(config, versions, targets, rows, current, started)
    write_outputs(config.output_dir, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Source anchor training lab")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--experiments-dir", type=Path, default=ROOT / "reports" / "experiments")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-count", type=int, default=DEFAULT_TARGET_COUNT)
    parser.add_argument("--lag-periods", default=",".join(str(value) for value in DEFAULT_LAGS))
    parser.add_argument("--topk-size", type=int, default=30)
    parser.add_argument("--max-main", type=int, default=5)
    parser.add_argument("--max-exploration", type=int, default=2)
    parser.add_argument("--max-shared-numbers", type=int, default=LEGACY_JACCARD_EQUIVALENT)
    parser.add_argument("--classifier-seed", type=int, default=42)
    parser.add_argument("--max-pairs-per-period", type=int, default=DEFAULT_MAX_PAIRS)
    args = parser.parse_args(argv)
    return Config(
        history_path=args.history,
        archive_root=args.archive_root,
        experiments_dir=args.experiments_dir,
        output_dir=args.output_dir,
        target_count=int(args.target_count),
        lag_periods=parse_lags(str(args.lag_periods)),
        topk_size=int(args.topk_size),
        max_main=int(args.max_main),
        max_exploration=int(args.max_exploration),
        max_shared_numbers=int(args.max_shared_numbers),
        classifier_seed=int(args.classifier_seed),
        max_pairs_per_period=int(args.max_pairs_per_period),
    )


def parse_lags(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item.strip()) for item in raw.split(",") if item.strip()}))
    if not values or min(values) < 1:
        raise ValueError("lag list must contain positive integers")
    return values


def to_base_version_config(config: Config) -> base_versions.ExperimentConfig:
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
    cache: dict[tuple[str, str], TrainedVerifier] = {}
    rows: list[dict[str, Any]] = []
    for target in targets:
        daily = base_versions.load_daily_report(config.archive_root, target)
        for lag in config.lag_periods:
            version = base_versions.select_version_for_lag(target, versions, lag)
            if version is None:
                raise ValueError(f"no source version for target={target} lag={lag}")
            for objective in ("direct_source", "anchor_source"):
                trained = cached_train(config, history, actual_by_period, version, objective, cache)
                rows.append(run_target(config, history, actual_by_period, daily, target, lag, trained))
                print(f"[source-anchor] target={target} lag={lag} base={version.stamp} objective={objective} done", flush=True)
    return rows


def cached_train(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    version: base_versions.BaseVersion,
    objective: str,
    cache: dict[tuple[str, str], TrainedVerifier],
) -> TrainedVerifier:
    key = (version.stamp, objective)
    if key not in cache:
        cache[key] = train_verifier(config, history, actual_by_period, version, objective)
    return cache[key]


def train_verifier(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    version: base_versions.BaseVersion,
    objective: str,
) -> TrainedVerifier:
    started = time.time()
    rows = verifier.load_rows(version.policy_rows_path)
    events = verifier.load_events(version.base_events_path)
    residual_memory = verifier.load_residual_memory(version.residual_memory_path)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    by_period = verifier.group_by_period(rows)
    cfg = verifier_config(config, version)
    candidates = verifier.build_candidates(periods, events, residual_memory, by_period, actual_by_period, cfg)
    evaluations = objective_evaluations(objective, candidates, actual_by_period, cfg.multiplier)
    features = verifier.compute_all_features(periods, candidates, evaluations, events, residual_memory, by_period, history, cfg)
    x_rows, labels = verifier.pairwise_dataset(periods, features, evaluations, cfg)
    classifier = verifier.make_classifier(cfg)
    classifier.fit(x_rows, labels)
    return TrainedVerifier(
        version=version,
        objective=objective,
        rows=rows,
        events=events,
        residual_memory=residual_memory,
        classifier=classifier,
        training_pairs=len(labels),
        training_seconds=round(time.time() - started, 3),
    )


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


def objective_evaluations(
    objective: str,
    candidates: Mapping[str, Sequence[Any]],
    actual_by_period: Mapping[str, set[int]],
    multiplier: int,
) -> dict[str, dict[tuple[int, ...], dict[str, Any]]]:
    if objective == "direct_source":
        return verifier.evaluate_candidates(candidates, actual_by_period, multiplier)
    return {
        period: {item.ticket: anchor_evaluation(period, item.ticket, actual_by_period[period]) for item in items}
        for period, items in candidates.items()
    }


def anchor_evaluation(period: str, ticket: Sequence[int], actual: set[int]) -> dict[str, Any]:
    anchor_hits = anchor_center_hits(ticket, actual)
    gross = float(ANCHOR_PAYOUT[anchor_hits])
    return {
        "period": period,
        "ticket": tuple(ticket),
        "hits": anchor_hits,
        "exact_hits": len(set(ticket) & actual),
        "stake": BASE_STAKE,
        "gross_prize": gross,
        "net_profit": gross - BASE_STAKE,
        "hit5_gross": gross if anchor_hits == 5 else 0.0,
        "net_profit_no_hit5": 0.0 - BASE_STAKE if anchor_hits == 5 else gross - BASE_STAKE,
    }


def run_target(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    daily: Mapping[str, Any],
    target: str,
    requested_lag: int,
    trained: TrainedVerifier,
) -> dict[str, Any]:
    forward = forward_inputs(config, history, actual_by_period, daily, target, trained)
    scores = verifier.score_period(forward.candidates, forward.features, trained.classifier)
    portfolio = select_portfolio(config, forward, scores)
    return evaluation_row(target, requested_lag, trained, portfolio, actual_by_period[target])


def forward_inputs(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    daily: Mapping[str, Any],
    target: str,
    trained: TrainedVerifier,
) -> ForwardBuildResult:
    services = verifier_generation.VerifierGenerationServices.production()
    return verifier_generation.build(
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


def select_portfolio(
    config: Config,
    forward: ForwardBuildResult,
    scores: Mapping[tuple[int, ...], float],
) -> Mapping[str, Any]:
    services = verifier_generation.VerifierGenerationServices.production()
    request = ScoredPortfolioRequest(
        scores=dict(scores),
        candidates=forward.candidates,
        topk_size=config.topk_size,
        max_main=config.max_main,
        max_exploration=config.max_exploration,
        max_shared_numbers=config.max_shared_numbers,
    )
    return verifier_generation.select_portfolio(request, services)


def evaluation_row(
    target: str,
    requested_lag: int,
    trained: TrainedVerifier,
    portfolio: Mapping[str, Any],
    actual: set[int],
) -> dict[str, Any]:
    tickets = [entry["ticket"] for entry in portfolio.get("main") or []]
    anchor_values = [anchor_center_hits(ticket, actual) for ticket in tickets]
    band_values = [band_hit_count(ticket, actual) for ticket in tickets]
    direct_values = [len(set(ticket) & actual) for ticket in tickets]
    band_union = {number for ticket in tickets for number in anchor_band(ticket)}
    return {
        "target": target,
        "requested_lag": int(requested_lag),
        "actual_lag": int(target) - int(trained.version.cutoff),
        "base_stamp": trained.version.stamp,
        "base_cutoff": trained.version.cutoff,
        "objective": trained.objective,
        "training_pairs": trained.training_pairs,
        "training_seconds": trained.training_seconds,
        "main1_ticket": tickets[0] if tickets else [],
        "main1_anchor_hits": anchor_values[0] if anchor_values else 0,
        "best_anchor_hits": max(anchor_values) if anchor_values else 0,
        "avg_anchor_hits": avg_numbers(anchor_values),
        "main1_band_hits": band_values[0] if band_values else 0,
        "best_band_hits": max(band_values) if band_values else 0,
        "avg_band_hits": avg_numbers(band_values),
        "main1_direct_hits": direct_values[0] if direct_values else 0,
        "best_direct_hits": max(direct_values) if direct_values else 0,
        "band_union_hits": len(band_union & actual),
        "band_union_size": len(band_union),
        "band_union_expected": round(len(band_union) * KENO8_RANDOM_RATE, 6),
    }


def run_current(
    config: Config,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    versions: Sequence[base_versions.BaseVersion],
) -> dict[str, Any]:
    daily = read_json(ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    target = str((daily.get("target") or {}).get("period") or "")
    version = max((item for item in versions if int(item.cutoff) < int(target)), key=lambda item: int(item.cutoff))
    current: dict[str, Any] = {"target": target, "base_stamp": version.stamp, "base_cutoff": version.cutoff}
    for objective in ("direct_source", "anchor_source"):
        trained = train_verifier(config, history, actual_by_period, version, objective)
        forward = forward_inputs(config, history, actual_by_period, daily, target, trained)
        scores = verifier.score_period(forward.candidates, forward.features, trained.classifier)
        portfolio = select_portfolio(config, forward, scores)
        current[objective] = current_view(portfolio)
    return current


def current_view(portfolio: Mapping[str, Any]) -> dict[str, Any]:
    tickets = [entry["ticket"] for entry in portfolio.get("main") or []]
    first = tickets[0] if tickets else []
    return {"main1": first, "main1_copy": copy_text(first), "main1_band": sorted(anchor_band(first)), "main1_band_copy": copy_text(sorted(anchor_band(first)))}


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
            "source_level_change": "Pairwise verifier labels are rebuilt from anchor-center +/-1 hits.",
            "comparison": "direct_source uses original ticket-hit labels; anchor_source uses anchor labels.",
        },
        "data_scope": scope(config, versions, targets),
        "summary": summary(rows),
        "current": current,
        "rows": list(rows),
    }


def scope(config: Config, versions: Sequence[base_versions.BaseVersion], targets: Sequence[str]) -> dict[str, Any]:
    return {
        "targets": list(targets),
        "target_count": len(targets),
        "lag_periods": list(config.lag_periods),
        "max_pairs_per_period": config.max_pairs_per_period,
        "available_base_versions": len(versions),
        "base_cutoff_min": versions[0].cutoff,
        "base_cutoff_max": versions[-1].cutoff,
    }


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = {name: [row for row in rows if row["objective"] == name] for name in ("direct_source", "anchor_source")}
    result = {name: objective_summary(values) for name, values in grouped.items()}
    result["delta_anchor_minus_direct"] = {
        key: round(float(result["anchor_source"][key]) - float(result["direct_source"][key]), 6)
        for key in ("main1_anchor_avg", "best_anchor_avg", "avg_anchor_ticket_avg", "band_union_lift")
    }
    result["winner"] = "anchor_source" if result["anchor_source"]["best_anchor_avg"] > result["direct_source"]["best_anchor_avg"] else "direct_source"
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
        "last_targets": [row["target"] for row in rows[-6:]],
        "last6_best_anchor": [int(row["best_anchor_hits"]) for row in rows[-6:]],
    }


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{REPORT_BASENAME}.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Source Anchor Training Lab", ""]
    lines.extend(scope_lines(payload))
    lines.extend(summary_lines(payload["summary"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines).rstrip() + "\n"


def scope_lines(payload: Mapping[str, Any]) -> list[str]:
    scope_data = payload["data_scope"]
    return [
        "## Scope",
        "",
        f"- targets: `{', '.join(scope_data['targets'])}`",
        f"- lags: `{scope_data['lag_periods']}`",
        f"- max_pairs_per_period: `{scope_data['max_pairs_per_period']}`",
        f"- runtime_seconds: `{payload['runtime_seconds']}`",
    ]


def summary_lines(data: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Summary", ""]
    lines.append("| objective | n | main1 anchor | best anchor | avg anchor | band union | lift | main1 direct | last6 best |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for name in ("direct_source", "anchor_source"):
        row = data[name]
        lines.append(
            f"| {name} | {row['n']} | {row['main1_anchor_avg']:.3f} | {row['best_anchor_avg']:.3f} | "
            f"{row['avg_anchor_ticket_avg']:.3f} | {row['band_union_avg']:.3f} | {row['band_union_lift']:.3f} | "
            f"{row['main1_direct_avg']:.3f} | `{row['last6_best_anchor']}` |"
        )
    lines.append(f"- winner: `{data['winner']}`")
    lines.append(f"- delta_anchor_minus_direct: `{data['delta_anchor_minus_direct']}`")
    return lines


def current_lines(current: Mapping[str, Any]) -> list[str]:
    return [
        "",
        "## Current",
        "",
        f"- target: `{current['target']}` base `{current['base_stamp']}` cutoff `{current['base_cutoff']}`",
        f"- direct_source main1: `{current['direct_source']['main1_copy']}` band `{current['direct_source']['main1_band_copy']}`",
        f"- anchor_source main1: `{current['anchor_source']['main1_copy']}` band `{current['anchor_source']['main1_band_copy']}`",
    ]


def history_before(history: Sequence[Mapping[str, Any]], target: str) -> list[dict[str, Any]]:
    return [dict(row) for row in history if int(str(row["period"])) < int(target)]


def anchor_center_hits(ticket: Sequence[int], actual: set[int]) -> int:
    return sum(1 for number in ticket if set(neighbor_band(number)) & actual)


def band_hit_count(ticket: Sequence[int], actual: set[int]) -> int:
    return len(anchor_band(ticket) & actual)


def anchor_band(ticket: Sequence[int]) -> set[int]:
    return {value for number in ticket for value in neighbor_band(number)}


def neighbor_band(number: int) -> tuple[int, ...]:
    return tuple(value for value in (int(number) - 1, int(number), int(number) + 1) if 1 <= value <= 80)


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in values)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def avg(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 6) if rows else 0.0


def avg_numbers(values: Sequence[int]) -> float:
    return round(statistics.mean(float(value) for value in values), 6) if values else 0.0


def safe_ratio(left: float, right: float) -> float:
    return round(left / right, 6) if right else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
