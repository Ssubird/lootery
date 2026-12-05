"""Push the anchor objective through upstream-ranker inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]

from co_data_mingpan.anchor_pipeline import base_model_versions as base_versions
from co_data_mingpan.anchor_pipeline import source_anchor_training as source_training
from co_data_mingpan.anchor_pipeline import root_anchor_services
from co_data_mingpan.anchor_pipeline import anchor_cache
from co_data_mingpan.anchor_pipeline import source_anchor_report
from co_data_mingpan.anchor_pipeline import source_anchor_models
from co_data_mingpan.anchor_pipeline import upstream_anchor_rows as upstream_rows
from co_data_mingpan.anchor_pipeline import anchor_backbone
from co_data_mingpan.anchor_pipeline.anchor_backbone import (
    AnchorContext,
    PROFILE_WEIGHTS,
    ROOT_VARIANTS,
    anchorized_ranking,
    anchorized_ticket,
    precompute_anchor_factors,
)
from co_data_mingpan.anchor_pipeline.source_anchor_report import build_payload, write_outputs
from co_data_mingpan.anchor_pipeline.source_anchor_models import Config, Context, TargetRun, TrainedVariant
from co_data_mingpan.evaluation.experiment_manifest import dependency_versions
from co_data_mingpan.evaluation.ranking_cache import read_ranking_candidate_cache
from co_data_mingpan.evaluation import expanded_ticket_pool, ticket_pattern_mining
from co_data_mingpan.domain import candidates as candidate_domain
from co_data_mingpan.domain import features as feature_domain
from co_data_mingpan.domain import forward as forward_domain
from co_data_mingpan.domain import selection as selection_domain
from co_data_mingpan.domain.candidates import CandidateBuildRequest
from co_data_mingpan.domain.features import FeatureBuildRequest
from co_data_mingpan.domain.selection import (
    LEGACY_JACCARD_EQUIVALENT,
    ScoredPortfolioRequest,
    build_portfolio,
)
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier
from co_data_mingpan.predict import pairwise_scoring, ticket_feature_index, ticket_preference

REPORT_BASENAME = "source_anchor_pipeline"
UPSTREAM_CANDIDATE = "gpt_data"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
CACHE_SCHEMA = anchor_cache.CACHE_SCHEMA

VARIANTS = (
    "direct_source",
    "anchor_source",
    "upstream_anchor_rows",
    "root_anchor_blend",
    "root_anchor_cold50",
    "root_anchor_neighbor",
)


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    started = time.time()
    context = build_context(config)
    targets = base_versions.select_targets(to_base_version_config(config), context.versions, context.actual_by_period)
    reusable = reusable_row_index(config, context, targets)
    cache: dict[tuple[str, str], TrainedVariant] = {}
    rows = run_experiment(context, targets, cache=cache, reusable=reusable)
    current = run_current(context, cache=cache)
    payload = build_source_anchor_payload(context, targets, rows=rows, current=current, started=started)
    write_outputs(config.output_dir, REPORT_BASENAME, payload)
    if config.publish_fixed and config.output_dir.resolve() != DEFAULT_OUTPUT_DIR.resolve():
        write_outputs(DEFAULT_OUTPUT_DIR, REPORT_BASENAME, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Source anchor pipeline")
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
    parser.add_argument("--publish-fixed", action="store_true")
    parser.add_argument("--reuse-published", action="store_true")
    parser.add_argument("--reuse-report", type=Path, default=DEFAULT_OUTPUT_DIR / f"{REPORT_BASENAME}.json")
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
        publish_fixed=bool(args.publish_fixed),
        reuse_published=bool(args.reuse_published),
        reuse_report=args.reuse_report,
    )


def build_context(config: Config, *, services: root_anchor_services.RootAnchorServices | None = None) -> Context:
    research = root_anchor_services.load_research_inputs(config.history_path)
    history = research.history
    actual_by_period = research.actual_by_period
    versions = root_anchor_services.development_versions(base_versions.load_versions(config.experiments_dir), research.trained_through)
    period_order = tuple(sorted(actual_by_period, key=int))
    factors = precompute_anchor_factors(actual_by_period, period_order)
    anchors = AnchorContext(actual_by_period, period_order, factors)
    return Context(
        config=config,
        history=history,
        actual_by_period=actual_by_period,
        versions=versions,
        period_order=period_order,
        anchors=anchors,
        services=services or root_anchor_services.RootAnchorServices.production(),
    )


def reusable_row_index(
    config: Config,
    context: Context,
    targets: Sequence[str],
) -> dict[tuple[str, int, str, str], Mapping[str, Any]]:
    options = anchor_cache.ReuseOptions(
        report_basename=REPORT_BASENAME,
        variants=VARIANTS,
        pipeline_fingerprint=pipeline_fingerprint(config),
    )
    return anchor_cache.reusable_row_index(config, context, targets, options=options)


def pipeline_fingerprint(config: Config) -> str:
    return anchor_cache.pipeline_fingerprint(
        config,
        code_sha=code_sha256(),
        variants=VARIANTS,
        profile_weights=PROFILE_WEIGHTS,
    )


# Modules whose bytes define the pipeline's behaviour. The cache implementation is
# included so that changes to the reuse/migration contract invalidate the
# fingerprint instead of silently reusing rows under stale cache semantics.
FINGERPRINT_MODULES: tuple[Any, ...] = (
    sys.modules[__name__],
    base_versions,
    source_training,
    upstream_rows,
    anchor_backbone,
    anchor_cache,
    source_anchor_report,
    source_anchor_models,
    root_anchor_services,
    candidate_domain,
    feature_domain,
    forward_domain,
    selection_domain,
    expanded_ticket_pool,
    ticket_pattern_mining,
    verifier,
    pairwise_scoring,
    ticket_feature_index,
    ticket_preference,
)


def code_sha256() -> str:
    digest = hashlib.sha256()
    for module in sorted(FINGERPRINT_MODULES, key=lambda item: item.__name__):
        path = Path(module.__file__)
        # Hash the module name, not the absolute path: the path differs across
        # machines/checkouts and would make the fingerprint non-portable.
        digest.update(module.__name__.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    versions = dependency_versions()
    digest.update(json.dumps(versions, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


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
    context: Context,
    targets: Sequence[str],
    *,
    cache: dict[tuple[str, str], TrainedVariant],
    reusable: Mapping[tuple[str, int, str, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in targets:
        daily = base_versions.load_daily_report(context.config.archive_root, target)
        for lag in context.config.lag_periods:
            version = base_versions.select_version_for_lag(target, context.versions, lag)
            if version is None:
                raise ValueError(f"missing version target={target} lag={lag}")
            for variant in VARIANTS:
                reused = reusable.get((target, int(lag), version.stamp, variant))
                if reused is not None and str(reused.get("base_cutoff") or "") == version.cutoff:
                    rows.append(dict(reused))
                    print(f"[source-anchor] target={target} lag={lag} base={version.stamp} variant={variant} reused", flush=True)
                    continue
                trained = cached_train(context, version, variant, cache=cache)
                run = TargetRun(target, lag, daily, trained)
                rows.append(run_target(context, run))
                print(f"[source-anchor] target={target} lag={lag} base={version.stamp} variant={variant} done", flush=True)
    return rows


def cached_train(
    context: Context,
    version: base_versions.BaseVersion,
    variant: str,
    *,
    cache: dict[tuple[str, str], TrainedVariant],
) -> TrainedVariant:
    key = (version.stamp, variant)
    if key not in cache:
        cache[key] = train_variant(context, version, variant)
    return cache[key]


def train_variant(context: Context, version: base_versions.BaseVersion, variant: str) -> TrainedVariant:
    started = time.time()
    raw_rows = verifier.load_rows(version.policy_rows_path)
    raw_events = verifier.load_events(version.base_events_path)
    raw_residual_memory = verifier.load_residual_memory(version.residual_memory_path)
    rows = variant_rows(context, variant, raw_rows)
    rows, dropped_periods = aligned_rows(
        rows,
        events=raw_events,
        residual_memory=raw_residual_memory,
        actual_by_period=context.actual_by_period,
    )
    events = variant_events(context, variant, raw_events)
    residual_memory = variant_residual_memory(context, variant, raw_residual_memory)
    cfg = verifier_config(context.config, version)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    by_period = verifier.group_by_period(rows)
    candidates = verifier.build_candidates(periods, events, residual_memory, by_period, context.actual_by_period, cfg)
    objective = "direct_source" if variant == "direct_source" else "anchor_source"
    evaluations = source_training.objective_evaluations(objective, candidates, context.actual_by_period, cfg.multiplier)
    features = verifier.compute_all_features(
        periods,
        candidates,
        evaluations,
        events,
        residual_memory,
        by_period,
        context.history,
        cfg,
    )
    x_rows, labels = verifier.pairwise_dataset(periods, features, evaluations, cfg)
    classifier = verifier.make_classifier(cfg)
    classifier.fit(x_rows, labels)
    return TrainedVariant(
        version=version,
        variant=variant,
        rows=rows,
        events=events,
        residual_memory=residual_memory,
        classifier=classifier,
        training_pairs=len(labels),
        training_seconds=round(time.time() - started, 3),
        dropped_periods=dropped_periods,
    )


def aligned_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    events: Mapping[str, Sequence[int]],
    residual_memory: Mapping[str, Any],
    actual_by_period: Mapping[str, set[int]],
) -> tuple[list[dict[str, Any]], int]:
    historical = residual_memory.get("historical_rankings_by_period")
    if not isinstance(historical, Mapping):
        raise TypeError("residual memory missing historical_rankings_by_period")
    available = set(events) & set(historical) & set(actual_by_period)
    aligned = [dict(row) for row in rows if str(row["period"]) in available]
    dropped = len({str(row["period"]) for row in rows} - {str(row["period"]) for row in aligned})
    if len(aligned) < 40:
        raise ValueError(f"not enough aligned source rows after artifact audit: rows={len(aligned)} dropped_periods={dropped}")
    return aligned, dropped


def variant_rows(context: Context, variant: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if variant in ("direct_source", "anchor_source"):
        return [dict(row) for row in rows]
    if variant == "upstream_anchor_rows":
        return upstream_rows.anchorized_rows(rows, context.actual_by_period)
    if variant in ROOT_VARIANTS:
        return root_anchor_rows(context, variant, rows)
    raise ValueError(f"unknown variant: {variant}")


def root_anchor_rows(context: Context, variant: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        period = str(row["period"])
        if period not in context.actual_by_period:
            raise ValueError(f"missing actual for source row period {period}")
        ticket = anchorized_ticket(anchor_context(context), period=period, variant=variant, ticket=row["ticket"])
        evaluation = source_training.anchor_evaluation(period, ticket, context.actual_by_period[period])
        item = dict(row)
        item["ticket"] = ticket
        item["source_ticket_before_root_anchor"] = list(row["ticket"])
        item.update({key: evaluation[key] for key in ("hits", "stake", "gross_prize", "net_profit", "hit5_gross", "net_profit_no_hit5")})
        output.append(item)
    return output


def variant_events(context: Context, variant: str, events: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
    if variant not in ROOT_VARIANTS:
        return {str(period): list(ranking) for period, ranking in events.items()}
    anchors = anchor_context(context)
    return {str(period): anchorized_ranking(anchors, period=str(period), variant=variant, ranking=ranking) for period, ranking in events.items()}


def variant_residual_memory(
    context: Context,
    variant: str,
    residual_memory: Mapping[str, Any],
) -> dict[str, Any]:
    data = json.loads(json.dumps(residual_memory))
    if variant not in ROOT_VARIANTS:
        return data
    historical = data.get("historical_rankings_by_period")
    if not isinstance(historical, Mapping):
        raise TypeError("residual memory missing historical_rankings_by_period")
    for period, rankings in list(historical.items()):
        historical[str(period)] = [
            anchorized_ranking(anchor_context(context), period=str(period), variant=variant, ranking=ranking)
            for ranking in rankings
        ]
    data.setdefault("metadata", {})["source_anchor_profile"] = PROFILE_WEIGHTS[variant]
    return data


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


def run_target(context: Context, run: TargetRun) -> dict[str, Any]:
    forward = forward_inputs(context, run)
    scores = verifier.score_period(forward.candidates, forward.features, run.trained.classifier)
    portfolio = select_portfolio(context, forward, scores)
    row = source_training.evaluation_row(
        run.target,
        run.requested_lag,
        as_source_training_result(run.trained),
        portfolio,
        context.actual_by_period[run.target],
    )
    row["variant"] = run.trained.variant
    row["objective"] = run.trained.variant
    row["training_dropped_periods"] = run.trained.dropped_periods
    return row


def forward_inputs(context: Context, run: TargetRun) -> forward_domain.ForwardBuildResult:
    if run.trained.variant in ROOT_VARIANTS:
        return root_forward_inputs(context, run)
    config = verifier_config(context.config, run.trained.version)
    return forward_domain.build_forward_inputs(
        forward_domain.ForwardBuildRequest(
            target_period=run.target,
            upstream_rankings=run.trained.events,
            current_upstream_ranking=upstream_current(context, run),
            residual_memory=run.trained.residual_memory,
            train_rows=run.trained.rows,
            actual_by_period=context.actual_by_period,
            candidate_config=config.candidate_pool_config,
            feature_index=tuple(verifier.FEATURE_INDEX),
        ),
        context.services.forward,
    )


def upstream_current(context: Context, run: TargetRun) -> tuple[int, ...]:
    """Open-period upstream ranking from the version's own base-events cache."""
    cache_path = run.trained.version.base_events_path.parent / "ranking_candidate_cache.json"
    cache = read_ranking_candidate_cache(cache_path)
    ranking = cache.current_by_name.get(UPSTREAM_CANDIDATE)
    if not ranking:
        raise KeyError(f"{cache_path} has no current ranking for {UPSTREAM_CANDIDATE!r}")
    return tuple(ranking)


def root_forward_inputs(context: Context, run: TargetRun) -> forward_domain.ForwardBuildResult:
    """Root-variant forward pass: anchorize the producer's own residual slots.

    The anchor profile reranks a real forward ranking; it never invents one. The
    former synthetic events and synthetic policy rows are gone along with the
    features that read them.
    """
    anchors = anchor_context(context)
    anchored_upstream = anchorized_ranking(
        anchors,
        period=run.target,
        variant=run.trained.variant,
        ranking=upstream_current(context, run),
    )
    anchored_residual = [
        anchorized_ranking(anchors, period=run.target, variant=run.trained.variant, ranking=ranking)
        for ranking in forward_domain.current_residual_rankings(
            run.trained.residual_memory,
            run.target,
            context.actual_by_period,
        )
    ]
    residual_memory_local = json.loads(json.dumps(run.trained.residual_memory))
    residual_memory_local["historical_rankings_by_period"][run.target] = anchored_residual
    by_period_train = forward_domain.group_policy_rows(run.trained.rows)
    cfg = verifier_config(context.config, run.trained.version)
    pattern_tables, pattern_window = forward_domain.pattern_inputs(context.actual_by_period, run.target)
    candidates = context.services.forward.candidate_builder.build(CandidateBuildRequest(
        period=run.target,
        residual_ranking=tuple(anchored_residual[0]),
        source_gate_ranking=tuple(anchored_residual[1]),
        past_hit4plus_tickets=forward_domain.past_hit4plus_tickets(
            by_period_train,
            run.target,
            cfg.candidate_pool_config.cadence_lookback,
        ),
        pattern_tables=pattern_tables,
        config=cfg.candidate_pool_config,
    )).candidates
    features = context.services.forward.feature_builder.build(FeatureBuildRequest(
        period=run.target,
        candidates=candidates,
        events={**run.trained.events, run.target: anchored_upstream},
        residual_memory=residual_memory_local,
        policy_rows=by_period_train,
        pattern_tables=pattern_tables,
        feature_index=tuple(verifier.FEATURE_INDEX),
    )).features
    return forward_domain.ForwardBuildResult(candidates, features, pattern_window)


def select_portfolio(
    context: Context,
    forward: forward_domain.ForwardBuildResult,
    scores: Mapping[tuple[int, ...], float],
) -> Mapping[str, Any]:
    config = context.config
    return build_portfolio(
        ScoredPortfolioRequest(
            scores=dict(scores),
            candidates=forward.candidates,
            topk_size=config.topk_size,
            max_main=config.max_main,
            max_exploration=config.max_exploration,
            max_shared_numbers=config.max_shared_numbers,
        ),
        context.services.portfolio_selector,
    )


def as_source_training_result(trained: TrainedVariant) -> source_training.TrainedVerifier:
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


def run_current(context: Context, *, cache: dict[tuple[str, str], TrainedVariant]) -> dict[str, Any]:
    daily = source_training.read_json(ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    target = str((daily.get("target") or {}).get("period") or "")
    version = max((item for item in context.versions if int(item.cutoff) < int(target)), key=lambda item: int(item.cutoff))
    output: dict[str, Any] = {"target": target, "base_stamp": version.stamp, "base_cutoff": version.cutoff}
    for variant in VARIANTS:
        trained = cached_train(context, version, variant, cache=cache)
        run = TargetRun(target, 1, daily, trained)
        forward = forward_inputs(context, run)
        scores = verifier.score_period(forward.candidates, forward.features, trained.classifier)
        portfolio = select_portfolio(context, forward, scores)
        output[variant] = current_view(portfolio)
    return output


def current_view(portfolio: Mapping[str, Any]) -> dict[str, Any]:
    tickets = [entry["ticket"] for entry in portfolio.get("main") or []]
    first = tickets[0] if tickets else []
    return {
        "main1": first,
        "main1_copy": source_training.copy_text(first),
        "main1_band": sorted(source_training.anchor_band(first)),
        "main1_band_copy": source_training.copy_text(sorted(source_training.anchor_band(first))),
        "main_tickets_copy": [source_training.copy_text(ticket) for ticket in tickets],
    }


def anchor_context(context: Context) -> AnchorContext:
    return context.anchors


def build_source_anchor_payload(
    context: Context,
    targets: Sequence[str],
    *,
    rows: Sequence[Mapping[str, Any]],
    current: Mapping[str, Any],
    started: float,
) -> dict[str, Any]:
    used_stamps = {str(row["base_stamp"]) for row in rows}
    used_stamps.add(str(current["base_stamp"]))
    return build_payload(
        report_basename=REPORT_BASENAME,
        variants=VARIANTS,
        profile_weights=PROFILE_WEIGHTS,
        config=context.config,
        versions=context.versions,
        targets=targets,
        rows=rows,
        current=current,
        started=started,
        pipeline_fingerprint=pipeline_fingerprint(context.config),
        version_fingerprints=anchor_cache.current_version_fingerprints(context.versions, used_stamps),
        target_history_fingerprints=anchor_cache.target_history_fingerprints(context.history, targets),
        research_scope=root_anchor_services.research_scope(context.config.history_path),
        cache_schema=CACHE_SCHEMA,
    )


if __name__ == "__main__":
    raise SystemExit(main())
