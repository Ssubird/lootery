#!/usr/bin/env python3
"""Compare upstream-ranker results across base-model data cutoffs."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.domain.forward import ForwardBuildResult
from co_data_mingpan.domain.selection import LEGACY_JACCARD_EQUIVALENT, ScoredPortfolioRequest
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier
from co_data_mingpan.predict import verifier_generation

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_DIR = ROOT / "reports" / "experiments"
REPORT_BASENAME = "base_model_version_lab"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
DEFAULT_TARGET_COUNT = 8
DEFAULT_LAG_PERIODS = (1, 3, 7, 14, 28)
KENO8_RANDOM_RATE = 0.25


@dataclass(frozen=True)
class ExperimentConfig:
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
class BaseVersion:
    stamp: str
    cutoff: str
    first_period: str
    policy_rows_path: Path
    base_events_path: Path
    residual_memory_path: Path


@dataclass(frozen=True)
class TrainedBase:
    version: BaseVersion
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
    versions = load_versions(config.experiments_dir)
    targets = select_targets(config, versions, actual_by_period)
    rows = run_experiment(config, history, actual_by_period, versions, targets)
    payload = build_payload(config, versions, targets, rows, started)
    write_outputs(config.output_dir, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / f'{REPORT_BASENAME}.json'}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="Base-model data-version lab")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-count", type=int, default=DEFAULT_TARGET_COUNT)
    parser.add_argument("--lag-periods", default=",".join(str(value) for value in DEFAULT_LAG_PERIODS))
    parser.add_argument("--topk-size", type=int, default=30)
    parser.add_argument("--max-main", type=int, default=5)
    parser.add_argument("--max-exploration", type=int, default=2)
    parser.add_argument("--max-shared-numbers", type=int, default=LEGACY_JACCARD_EQUIVALENT)
    parser.add_argument("--classifier-seed", type=int, default=42)
    parser.add_argument("--max-pairs-per-period", type=int, default=500)
    args = parser.parse_args(argv)
    return ExperimentConfig(
        history_path=args.history,
        archive_root=args.archive_root,
        experiments_dir=args.experiments_dir,
        output_dir=args.output_dir,
        target_count=int(args.target_count),
        lag_periods=parse_int_list(args.lag_periods),
        topk_size=int(args.topk_size),
        max_main=int(args.max_main),
        max_exploration=int(args.max_exploration),
        max_shared_numbers=int(args.max_shared_numbers),
        classifier_seed=int(args.classifier_seed),
        max_pairs_per_period=int(args.max_pairs_per_period),
    )


def parse_int_list(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item.strip()) for item in raw.split(",") if item.strip()}))
    if not values or min(values) < 1:
        raise ValueError("integer list must contain values >= 1")
    return values


def load_versions(experiments_dir: Path) -> list[BaseVersion]:
    versions: list[BaseVersion] = []
    for report_path in sorted(experiments_dir.glob("policy_rows_*/policy_rows_report.json")):
        version = load_responsibility_named_version(experiments_dir, report_path)
        if version is not None:
            versions.append(version)
    legacy_pattern = "v57b_stage22_on_refreshed_augmented_gpt_data_*/stage22b_report.json"
    for report_path in sorted(experiments_dir.glob(legacy_pattern)):
        version = load_legacy_version(experiments_dir, report_path)
        if version is not None:
            versions.append(version)
    if not versions:
        raise FileNotFoundError("no complete policy-row/residual-memory/base-event versions found")
    return sorted(versions, key=lambda item: (int(item.cutoff), item.stamp))


def load_responsibility_named_version(
    experiments_dir: Path,
    report_path: Path,
) -> BaseVersion | None:
    date_stamp = report_path.parent.name.removeprefix("policy_rows_")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    audit = (data.get("candidate_diagnostics") or {}).get("residual_memory_audit") or {}
    return build_version(
        stamp=report_path.parent.name,
        audit=audit,
        policy_rows_path=report_path.parent / "policy_rows.json",
        base_events_path=experiments_dir / f"base_events_{date_stamp}" / "gpt_data_validation_report.json",
        residual_memory_path=experiments_dir / f"residual_memory_{date_stamp}" / "residual_memory.json",
    )


def load_legacy_version(experiments_dir: Path, report_path: Path) -> BaseVersion | None:
    stamp = report_path.parent.name.rsplit("_", 1)[-1]
    data = json.loads(report_path.read_text(encoding="utf-8"))
    audit = (data.get("candidate_diagnostics") or {}).get("stage35_memory_audit") or {}
    return build_version(
        stamp=stamp,
        audit=audit,
        policy_rows_path=report_path.parent / "stage22b_xuan5_policy_rows.json",
        base_events_path=experiments_dir / f"v54_gpt_data_base_events_{stamp}" / "gpt_data_validation_report.json",
        residual_memory_path=experiments_dir / f"v55b_stage35_on_refreshed_gpt_data_{stamp}" / "stage35_residual_candidate_memory.json",
    )


def build_version(
    *,
    stamp: str,
    audit: Mapping[str, Any],
    policy_rows_path: Path,
    base_events_path: Path,
    residual_memory_path: Path,
) -> BaseVersion | None:
    if not all(path.exists() for path in (policy_rows_path, base_events_path, residual_memory_path)):
        return None
    cutoff = str(audit.get("last_period") or "")
    first = str(audit.get("first_period") or "")
    if not cutoff.isdigit() or not first.isdigit():
        return None
    return BaseVersion(
        stamp=stamp,
        cutoff=cutoff,
        first_period=first,
        policy_rows_path=policy_rows_path,
        base_events_path=base_events_path,
        residual_memory_path=residual_memory_path,
    )


def select_targets(config: ExperimentConfig, versions: Sequence[BaseVersion], actual_by_period: Mapping[str, set[int]]) -> list[str]:
    candidates = []
    for archive_dir in sorted(config.archive_root.glob("*"), key=lambda item: int(item.name) if item.name.isdigit() else -1):
        target = archive_dir.name
        if not target.isdigit() or target not in actual_by_period:
            continue
        if not (archive_dir / "daily_prediction_report.json").exists():
            continue
        if has_all_lag_versions(target, versions, config.lag_periods):
            candidates.append(target)
    if len(candidates) < config.target_count:
        raise ValueError(f"need {config.target_count} targets with all lag versions, got {len(candidates)}")
    return candidates[-config.target_count :]


def has_all_lag_versions(target: str, versions: Sequence[BaseVersion], lag_periods: Sequence[int]) -> bool:
    return all(select_version_for_lag(target, versions, lag) is not None for lag in lag_periods)


def select_version_for_lag(target: str, versions: Sequence[BaseVersion], lag_periods: int) -> BaseVersion | None:
    max_cutoff = int(target) - int(lag_periods)
    eligible = [version for version in versions if int(version.cutoff) <= max_cutoff]
    if not eligible:
        return None
    return max(eligible, key=lambda version: (int(version.cutoff), version.stamp))


def run_experiment(
    config: ExperimentConfig,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    versions: Sequence[BaseVersion],
    targets: Sequence[str],
) -> list[dict[str, Any]]:
    cache: dict[str, TrainedBase] = {}
    rows: list[dict[str, Any]] = []
    for target in targets:
        daily = load_daily_report(config.archive_root, target)
        for lag in config.lag_periods:
            version = select_version_for_lag(target, versions, lag)
            if version is None:
                raise ValueError(f"no base version for target={target} lag={lag}")
            trained = cache.get(version.stamp)
            if trained is None:
                trained = train_base(config, history, actual_by_period, version)
                cache[version.stamp] = trained
            row = run_target_version(config, history, actual_by_period, daily, target, lag, trained)
            rows.append(row)
            print(f"[base-version] target={target} requested_lag={lag} base={version.stamp} cutoff={version.cutoff} done", flush=True)
    return rows


def load_daily_report(archive_root: Path, target: str) -> dict[str, Any]:
    path = archive_root / target / "daily_prediction_report.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    actual_target = str((data.get("target") or {}).get("period") or "")
    if actual_target != target:
        raise ValueError(f"{path} target.period={actual_target!r}, expected {target!r}")
    return data


def train_base(
    config: ExperimentConfig,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    version: BaseVersion,
) -> TrainedBase:
    started = time.time()
    rows = verifier.load_rows(version.policy_rows_path)
    events = verifier.load_events(version.base_events_path)
    residual_memory = verifier.load_residual_memory(version.residual_memory_path)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    by_period = verifier.group_by_period(rows)
    cfg = verifier_config(config, version)
    candidates = verifier.build_candidates(periods, events, residual_memory, by_period, actual_by_period, cfg)
    evaluations = verifier.evaluate_candidates(candidates, actual_by_period, cfg.multiplier)
    features = verifier.compute_all_features(periods, candidates, evaluations, events, residual_memory, by_period, history, cfg)
    x, y = verifier.pairwise_dataset(periods, features, evaluations, cfg)
    classifier = verifier.make_classifier(cfg)
    classifier.fit(x, y)
    return TrainedBase(
        version=version,
        rows=rows,
        events=events,
        residual_memory=residual_memory,
        classifier=classifier,
        training_pairs=int(len(y)),
        training_seconds=round(time.time() - started, 3),
    )


def verifier_config(config: ExperimentConfig, version: BaseVersion) -> verifier.PairwiseVerifierConfig:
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


def run_target_version(
    config: ExperimentConfig,
    history: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    daily: Mapping[str, Any],
    target: str,
    requested_lag: int,
    trained: TrainedBase,
) -> dict[str, Any]:
    started = time.time()
    cfg = verifier_config(config, trained.version)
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
            config=cfg,
        ),
        services,
    )
    portfolio = select_forward_portfolio(config, forward, trained.classifier, services=services)
    actual = actual_by_period[target]
    return evaluate_portfolio(target, requested_lag, trained, portfolio, actual, started)


def history_before(history: Sequence[Mapping[str, Any]], target: str) -> list[dict[str, Any]]:
    return [dict(row) for row in history if int(str(row["period"])) < int(target)]


def select_forward_portfolio(
    config: ExperimentConfig,
    forward: ForwardBuildResult,
    classifier: Any,
    *,
    services: verifier_generation.VerifierGenerationServices,
) -> dict[str, Any]:
    scores = verifier.score_period(forward.candidates, forward.features, classifier)
    request = ScoredPortfolioRequest(
        scores=scores,
        candidates=forward.candidates,
        topk_size=config.topk_size,
        max_main=config.max_main,
        max_exploration=config.max_exploration,
        max_shared_numbers=config.max_shared_numbers,
    )
    return dict(verifier_generation.select_portfolio(request, services))


def evaluate_portfolio(
    target: str,
    requested_lag: int,
    trained: TrainedBase,
    portfolio: Mapping[str, Any],
    actual: set[int],
    started: float,
) -> dict[str, Any]:
    main = [entry["ticket"] for entry in portfolio.get("main") or []]
    anchor_hits = [hit_count(anchor_set(ticket), actual) for ticket in main]
    main_hits = [hit_count(ticket, actual) for ticket in main]
    anchor_union = set(number for ticket in main for number in anchor_set(ticket))
    main_union = set(number for ticket in main for number in ticket)
    actual_lag = int(target) - int(trained.version.cutoff)
    return {
        "target": target,
        "requested_lag": int(requested_lag),
        "actual_lag": actual_lag,
        "base_stamp": trained.version.stamp,
        "base_cutoff": trained.version.cutoff,
        "base_first_period": trained.version.first_period,
        "training_pairs": trained.training_pairs,
        "training_seconds": trained.training_seconds,
        "forward_seconds": round(time.time() - started, 3),
        "main1_ticket": main[0] if main else [],
        "main_hits": main_hits,
        "main1_hits": main_hits[0] if main_hits else 0,
        "best_main_hits": max(main_hits) if main_hits else 0,
        "avg_main_hits": round(statistics.mean(main_hits), 6) if main_hits else 0.0,
        "main_union_hits": hit_count(main_union, actual),
        "main1_anchor_hits": anchor_hits[0] if anchor_hits else 0,
        "best_anchor_hits": max(anchor_hits) if anchor_hits else 0,
        "avg_anchor_hits": round(statistics.mean(anchor_hits), 6) if anchor_hits else 0.0,
        "anchor_union_size": len(anchor_union),
        "anchor_union_hits": hit_count(anchor_union, actual),
        "anchor_union_expected": round(len(anchor_union) * KENO8_RANDOM_RATE, 6),
    }


def hit_count(values: Sequence[int] | set[int], actual: set[int]) -> int:
    return len(set(int(number) for number in values) & actual)


def anchor_set(ticket: Sequence[int]) -> set[int]:
    out: set[int] = set()
    for number in ticket:
        for delta in (-1, 0, 1):
            value = int(number) + delta
            if 1 <= value <= 80:
                out.add(value)
    return out


def build_payload(
    config: ExperimentConfig,
    versions: Sequence[BaseVersion],
    targets: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    started: float,
) -> dict[str, Any]:
    return {
        "component": REPORT_BASENAME,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - started, 3),
        "config": config_payload(config),
        "data_scope": {
            "targets": list(targets),
            "available_base_versions": len(versions),
            "base_cutoff_min": versions[0].cutoff,
            "base_cutoff_max": versions[-1].cutoff,
        },
        "summary": summarize_by_requested_lag(rows),
        "rows": list(rows),
    }


def config_payload(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "history": str(config.history_path),
        "archive_root": str(config.archive_root),
        "experiments_dir": str(config.experiments_dir),
        "target_count": config.target_count,
        "lag_periods": list(config.lag_periods),
        "topk_size": config.topk_size,
        "max_pairs_per_period": config.max_pairs_per_period,
    }


def summarize_by_requested_lag(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    lags = sorted({int(row["requested_lag"]) for row in rows})
    summary_rows = [lag_summary(lag, [row for row in rows if int(row["requested_lag"]) == lag]) for lag in lags]
    best_anchor = max(summary_rows, key=lambda row: (row["best_anchor_avg"], row["main1_anchor_avg"], row["best_main_avg"]))
    best_direct = max(summary_rows, key=lambda row: (row["best_main_avg"], row["main1_avg"], row["main1_ge2"]))
    return {
        "random_direct_expected_per_5": 1.25,
        "lags": summary_rows,
        "best_anchor_requested_lag": best_anchor["requested_lag"],
        "best_direct_requested_lag": best_direct["requested_lag"],
    }


def lag_summary(requested_lag: int, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "requested_lag": int(requested_lag),
        "n": len(rows),
        "actual_lag_avg": avg(rows, "actual_lag"),
        "actual_lag_min": min(int(row["actual_lag"]) for row in rows),
        "actual_lag_max": max(int(row["actual_lag"]) for row in rows),
        "main1_avg": avg(rows, "main1_hits"),
        "best_main_avg": avg(rows, "best_main_hits"),
        "avg_main_ticket_avg": avg(rows, "avg_main_hits"),
        "main_union_avg": avg(rows, "main_union_hits"),
        "main1_ge2": count_ge(rows, "main1_hits", 2),
        "main1_ge3": count_ge(rows, "main1_hits", 3),
        "best_main_ge3": count_ge(rows, "best_main_hits", 3),
        "best_main_ge4": count_ge(rows, "best_main_hits", 4),
        "main1_anchor_avg": avg(rows, "main1_anchor_hits"),
        "best_anchor_avg": avg(rows, "best_anchor_hits"),
        "avg_anchor_ticket_avg": avg(rows, "avg_anchor_hits"),
        "anchor_union_avg": avg(rows, "anchor_union_hits"),
        "anchor_union_expected_avg": avg(rows, "anchor_union_expected"),
        "anchor_union_lift": safe_ratio(avg(rows, "anchor_union_hits"), avg(rows, "anchor_union_expected")),
    }


def avg(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 6) if rows else 0.0


def count_ge(rows: Sequence[Mapping[str, Any]], key: str, threshold: int) -> int:
    return sum(float(row[key]) >= threshold for row in rows)


def safe_ratio(left: float, right: float) -> float:
    return round(left / right, 6) if right else 0.0


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{REPORT_BASENAME}.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Base Model Data Version Lab", ""]
    lines.extend(markdown_scope(payload))
    lines.extend(["", "## Lag Summary", ""])
    lines.append("| requested lag | actual lag avg | n | main1 avg | best main avg | best main ge3 | main1 anchor avg | best anchor avg | anchor union avg | anchor lift |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in payload["summary"]["lags"]:
        lines.append(summary_table_row(row))
    lines.extend(["", "## Verdict", ""])
    lines.append(f"- best_anchor_requested_lag: `{payload['summary']['best_anchor_requested_lag']}`")
    lines.append(f"- best_direct_requested_lag: `{payload['summary']['best_direct_requested_lag']}`")
    lines.append("- note: each target uses the newest base version whose cutoff is at least the requested lag behind target.")
    return "\n".join(lines).rstrip() + "\n"


def markdown_scope(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    scope = payload["data_scope"]
    return [
        "## Scope",
        "",
        f"- targets: `{', '.join(scope['targets'])}`",
        f"- available_base_versions: `{scope['available_base_versions']}`",
        f"- base cutoffs: `{scope['base_cutoff_min']}..{scope['base_cutoff_max']}`",
        f"- requested lags: `{config['lag_periods']}`",
        f"- runtime_seconds: `{payload['runtime_seconds']}`",
    ]


def summary_table_row(row: Mapping[str, Any]) -> str:
    return (
        f"| {row['requested_lag']} | {row['actual_lag_avg']:.3f} | {row['n']} | "
        f"{row['main1_avg']:.3f} | {row['best_main_avg']:.3f} | {row['best_main_ge3']} | "
        f"{row['main1_anchor_avg']:.3f} | {row['best_anchor_avg']:.3f} | "
        f"{row['anchor_union_avg']:.3f} | {row['anchor_union_lift']:.3f} |"
    )


if __name__ == "__main__":
    raise SystemExit(main())
