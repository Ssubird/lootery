"""Live GBM forecast built from the shared forward-generation services."""

from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]

from co_data_mingpan.artifact_generation import (
    generation_token,
    publish_generation,
    validate_published_generation,
)
from co_data_mingpan.domain.candidates import ExpandedPoolCandidateBuilder
from co_data_mingpan.domain.forward import (
    ForwardBuildRequest,
    ForwardServices,
    build_forward_inputs,
)
from co_data_mingpan.domain.features import PairwiseFeatureBuilder
from co_data_mingpan.evaluation.ranking_cache import read_ranking_candidate_cache
from co_data_mingpan.predict import verifier_model
from co_data_mingpan.evaluation.live_gbm_evidence import hero_rules_fingerprint
from co_data_mingpan.domain.selection import (
    PRODUCTION_MAX_SHARED_NUMBERS,
    DiversityPortfolioSelector,
    PortfolioSelector,
    ScoredPortfolioRequest,
    build_portfolio,
    topk_payload,
)
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier

FEATURE_INDEX = verifier.FEATURE_INDEX
PairwiseVerifierConfig = verifier.PairwiseVerifierConfig
load_history = verifier.load_history
load_residual_memory = verifier.load_residual_memory
load_rows = verifier.load_rows
group_by_period = verifier.group_by_period
build_candidates = verifier.build_candidates
evaluate_candidates = verifier.evaluate_candidates
compute_all_features = verifier.compute_all_features
walk_forward_pairwise = verifier.walk_forward_pairwise
score_period = verifier.score_period
build_feature_context = verifier.build_feature_context
feature_dict_from_context = verifier.feature_dict_from_context

log = logging.getLogger(__name__)

CANDIDATE_CACHE_NAME = "ranking_candidate_cache.json"
# A frozen model is the point; one that has not seen a whole refit cadence is not.
MODEL_STALENESS_LIMIT = 32


def _current_upstream_ranking(config: "GbmLiveForecastConfig") -> tuple[int, ...]:
    """The open period's upstream ranking, from the producer that wrote the history."""
    cache_path = config.base_events_path.parent / CANDIDATE_CACHE_NAME
    cache = read_ranking_candidate_cache(cache_path)
    ranking = cache.current_by_name.get(config.upstream_candidate)
    if not ranking:
        raise KeyError(
            f"ranking candidate cache {cache_path} has no current ranking for "
            f"{config.upstream_candidate!r}; available: {sorted(cache.current_by_name)}"
        )
    return tuple(ranking)


@dataclass(frozen=True)
class GbmLiveForecastConfig:
    history_path: Path
    daily_report_path: Path
    policy_rows_path: Path
    base_events_path: Path
    residual_memory_path: Path
    output_dir: Path
    model_dir: Path
    upstream_candidate: str = "gpt_data"
    topk_size: int = 30
    max_main_tickets: int = 5
    max_exploration_tickets: int = 2
    max_shared_numbers: int = PRODUCTION_MAX_SHARED_NUMBERS
    classifier_seed: int = 42


@dataclass(frozen=True)
class GbmLiveForecastServices:
    forward: ForwardServices
    portfolio_selector: PortfolioSelector

    @classmethod
    def production(cls) -> "GbmLiveForecastServices":
        return cls(
            forward=ForwardServices(
                candidate_builder=ExpandedPoolCandidateBuilder(),
                feature_builder=PairwiseFeatureBuilder(
                    build_feature_context,
                    feature_dict_from_context,
                ),
            ),
            portfolio_selector=DiversityPortfolioSelector(),
        )


def run(
    config: GbmLiveForecastConfig,
    *,
    services: GbmLiveForecastServices | None = None,
) -> dict[str, Any]:
    started = time.time()
    active = services or GbmLiveForecastServices.production()
    runtime = _load_runtime(config)
    model = verifier_model.load(config.model_dir)
    verifier_model.assert_applies(model, FEATURE_INDEX, hero_rules_fingerprint())
    _assert_model_covers_history(model, runtime["actual_by_period"], runtime["target_period"])
    forward = build_forward_inputs(
        ForwardBuildRequest(
            target_period=runtime["target_period"],
            upstream_rankings=runtime["events"],
            current_upstream_ranking=runtime["current_upstream"],
            residual_memory=runtime["residual_memory"],
            train_rows=runtime["rows"],
            actual_by_period=runtime["actual_by_period"],
            candidate_config=runtime["verifier_config"].candidate_pool_config,
            feature_index=tuple(FEATURE_INDEX),
        ),
        active.forward,
    )
    scores = score_period(forward.candidates, forward.features, model.classifier)
    request = ScoredPortfolioRequest(
        scores=dict(scores),
        candidates=forward.candidates,
        topk_size=config.topk_size,
        max_main=config.max_main_tickets,
        max_exploration=config.max_exploration_tickets,
        max_shared_numbers=config.max_shared_numbers,
    )
    payload = _build_live_payload(
        target_period=runtime["target_period"],
        model=model,
        candidate_count=len(forward.candidates),
        top_k=topk_payload(request),
        portfolio=build_portfolio(request, active.portfolio_selector),
        started=started,
    )
    _write_outputs(payload, config.output_dir, runtime["target_period"])
    _log_completion(payload)
    return payload


def _load_runtime(config: GbmLiveForecastConfig) -> dict[str, Any]:
    history = load_history(config.history_path)
    events = verifier.load_events(config.base_events_path)
    current_upstream = _current_upstream_ranking(config)
    residual_memory = load_residual_memory(config.residual_memory_path)
    rows = load_rows(config.policy_rows_path)
    daily = json.loads(config.daily_report_path.read_text(encoding="utf-8"))
    target_period = str((daily.get("target") or {}).get("period") or "")
    if not target_period:
        raise ValueError("daily report missing target.period")
    actual_by_period = {row["period"]: set(row["numbers"]) for row in history}
    if target_period in actual_by_period:
        log.warning("Target period %s is settled; live GBM forecast is post-hoc", target_period)
    verifier_config = PairwiseVerifierConfig(
        history_path=config.history_path,
        base_events=config.base_events_path,
        policy_rows=config.policy_rows_path,
        residual_memory=config.residual_memory_path,
        pattern_mining_dir=verifier.DEFAULT_PATTERN_DIR,
        output_dir=config.output_dir,
        classifier_seed=config.classifier_seed,
        topk_size=config.topk_size,
    )
    return {
        "history": history,
        "events": events,
        "current_upstream": current_upstream,
        "residual_memory": residual_memory,
        "rows": rows,
        "daily": daily,
        "target_period": target_period,
        "actual_by_period": actual_by_period,
        "verifier_config": verifier_config,
    }


def _assert_model_covers_history(
    model: verifier_model.VerifierModel,
    actual_by_period: Mapping[str, set[int]],
    target_period: str,
) -> None:
    """A frozen model is fine; a model that never saw recent history is not."""
    settled_after = [
        period for period in actual_by_period
        if int(model.trained_through) < int(period) < int(target_period)
    ]
    if len(settled_after) > MODEL_STALENESS_LIMIT:
        raise ValueError(
            f"verifier model was trained through {model.trained_through}; {len(settled_after)} "
            f"periods have settled since, above the {MODEL_STALENESS_LIMIT}-period limit. "
            f"Run `{verifier_model.RETRAIN_COMMAND}` to fold them in."
        )


def _build_live_payload(
    *,
    target_period: str,
    model: verifier_model.VerifierModel,
    candidate_count: int,
    top_k: list[dict[str, Any]],
    portfolio: dict[str, object],
    started: float,
) -> dict[str, Any]:
    return {
        "component": "live_gbm_forecast",
        "schema_version": "1.0",
        "target_period": target_period,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rules_fingerprint": model.rules_fingerprint,
        "training_periods": list(model.training_periods),
        "training_pairs": model.training_pairs,
        "model_trained_at": model.trained_at,
        "model_trained_through": model.trained_through,
        "scoring_seconds": round(time.time() - started, 3),
        "candidate_pool_size": candidate_count,
        "top_k": top_k,
        "portfolio": portfolio,
        "feature_index": list(FEATURE_INDEX),
        "methodology": {
            "verifier": "pairwise_gbm_retrained",
            "forward_inputs": [
                "events[target] = base-events producer ranking_candidate_cache."
                "current_by_name, the same generator that wrote every settled period's "
                "ranking — a full 1..80 permutation, not a daily-line substitute",
                "residual_memory[target] = residual-memory producer current_rankings "
                "(protected_augmented / residual_tail_only / underpredicted_pool), the same "
                "three slots the producer writes for every settled period",
                "cadence + hit4+ history = settled policy rows strictly before the target",
                "co-occurrence tables = settled draws strictly before the target",
            ],
            "note": (
                "Nothing is fabricated for the open period. Every feature and every "
                "candidate layer is computed from inputs that exist identically for a "
                "settled and an unsettled period; features that required a target-period "
                "upstream ranking or target-period policy tickets were removed."
            ),
        },
    }


def _log_completion(payload: Mapping[str, Any]) -> None:
    portfolio = payload["portfolio"]
    log.info(
        "Live GBM forecast done: target=%s candidates=%d main=%d exploration=%d (%.1fs)",
        payload["target_period"],
        payload["candidate_pool_size"],
        len(portfolio["main"]),
        len(portfolio["exploration"]),
        payload["scoring_seconds"],
    )


def train(config: GbmLiveForecastConfig) -> verifier_model.VerifierModel:
    """Fit the verifier on settled history and return a persistable bundle.

    This is the only place the classifier is fitted. ``run`` loads the saved
    bundle instead, so a forecast never silently changes the model underneath a
    forward-evidence record.
    """
    runtime = _load_runtime(config)
    classifier, periods, training_pairs = _train_classifier(
        history=runtime["history"],
        events=runtime["events"],
        residual_memory=runtime["residual_memory"],
        rows=runtime["rows"],
        actual_by_period=runtime["actual_by_period"],
        config=runtime["verifier_config"],
    )
    return verifier_model.VerifierModel(
        classifier=classifier,
        feature_index=tuple(FEATURE_INDEX),
        rules_fingerprint=hero_rules_fingerprint(),
        trained_through=periods[-1],
        training_periods=(periods[0], periods[-1]),
        training_pairs=training_pairs,
        trained_at=verifier_model.now(),
        classifier_seed=config.classifier_seed,
    )


def _train_classifier(
    *,
    history: Sequence[Mapping[str, Any]],
    events: Mapping[str, Sequence[int]],
    residual_memory: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    actual_by_period: Mapping[str, set[int]],
    config: PairwiseVerifierConfig,
) -> tuple[Any, list[str], int]:
    by_period = group_by_period(rows)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    candidates = build_candidates(periods, residual_memory, by_period, actual_by_period, config)
    evaluations = evaluate_candidates(candidates, actual_by_period, config.multiplier)
    features = compute_all_features(
        periods,
        candidates,
        evaluations,
        events,
        residual_memory,
        by_period,
        history,
        config,
    )
    _, training_pairs = walk_forward_pairwise(periods, candidates, features, evaluations, config)
    return _refit_full(periods, features, evaluations, config), periods, training_pairs


def _refit_full(
    periods: Sequence[str],
    features: Mapping[str, Mapping[tuple[int, ...], Sequence[float]]],
    evaluations: Mapping[str, Mapping[tuple[int, ...], Mapping[str, Any]]],
    config: PairwiseVerifierConfig,
) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, y = verifier.pairwise_dataset(periods, features, evaluations, config)
    classifier = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.05,
        max_depth=4,
        random_state=config.classifier_seed,
    )
    classifier.fit(x, y)
    return classifier


def _avg_shared_numbers(tickets: Sequence[Sequence[int]]) -> float:
    """组合内两两共享的号码数均值。这是 iid 下压低"至少中一注"概率的那个量。"""
    if len(tickets) < 2:
        return 0.0
    values = [
        len(set(first) & set(second))
        for index, first in enumerate(tickets)
        for second in tickets[index + 1:]
    ]
    return round(sum(values) / len(values), 6)


def _write_outputs(payload: Mapping[str, Any], output_dir: Path, target_period: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    portfolio = payload["portfolio"]
    flat = (portfolio.get("main") or []) + (portfolio.get("exploration") or [])
    main_ticket = flat[0] if flat else None
    exploration = flat[1:5]
    daily = {
        "schema_version": "1.0",
        "period": target_period,
        "decision_time": payload["generated_at"],
        "rules_fingerprint": payload["rules_fingerprint"],
        "abstain": bool(portfolio.get("abstain")),
        "abstain_reason": portfolio.get("abstain_reason"),
        "main": main_ticket,
        "exploration": exploration,
        "diagnostics": {
            "candidate_pool_size": payload["candidate_pool_size"],
            "verifier_top1_score": float(payload["top_k"][0]["score"]) if payload["top_k"] else None,
            "verifier_score_distribution_median": (
                float(statistics.median(row["score"] for row in payload["top_k"]))
                if payload["top_k"] else None
            ),
            "portfolio_avg_shared_numbers": _avg_shared_numbers(
                [row["ticket"] for row in [main_ticket, *exploration] if row]
            ),
            "live_gbm_scoring_seconds": payload["scoring_seconds"],
            "live_gbm_training_periods": payload["training_periods"],
            "live_gbm_model_trained_through": payload["model_trained_through"],
        },
        "source": "live_gbm_forecast",
    }
    generation_id = str(payload["generated_at"])
    artifacts = {
        "daily_forecast.json": {**daily, "generation_id": generation_id},
        "live_forecast.json": {**payload, "generation_id": generation_id},
    }
    temporary_sources: dict[str, Path] = {}
    token = generation_token(generation_id)
    for filename, artifact in artifacts.items():
        temporary = output_dir / f".{filename}.{token}.source"
        temporary.write_text(json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        temporary_sources[filename] = temporary
    try:
        publish_generation(temporary_sources, output_dir, generation_id=generation_id)
        validate_published_generation(output_dir, tuple(artifacts))
    finally:
        for temporary in temporary_sources.values():
            temporary.unlink(missing_ok=True)
