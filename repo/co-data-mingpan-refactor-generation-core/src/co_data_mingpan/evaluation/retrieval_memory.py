"""Retrieval-memory calibration for rank forecasts.

RET v2 treats prior forecast situations as labelled memories.  For each target
period, it compares the current rank-state to earlier rank-states, retrieves the
most similar prior periods, and softly adds their realised draw sets to the base
ranking score.  All event construction is walk-forward: period ``t`` can only
retrieve memories from periods strictly before ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.evaluation.walk_forward import RankingEvent

NUMBER_COUNT = len(KENO8_NUMBERS)
DEFAULT_MEMORY_COUNT = 32
DEFAULT_MIN_HISTORY = 30
DEFAULT_TEMPERATURE = 0.04
DEFAULT_BASE_WEIGHT = 1.0
DEFAULT_MEMORY_WEIGHT = 0.35
DEFAULT_SOURCE_WEIGHT = 0.10


@dataclass(frozen=True)
class RetrievalMemoryConfig:
    base_model: str = "gpt_data"
    source_model: str = "source_gate"
    output_model: str = "ret_v2_blend_gpt_data"
    feature_models: tuple[str, ...] = ("gpt_data", "source_gate", "gpt_data_residual", "table_source")
    memory_count: int = DEFAULT_MEMORY_COUNT
    min_history: int = DEFAULT_MIN_HISTORY
    similarity_temperature: float = DEFAULT_TEMPERATURE
    base_weight: float = DEFAULT_BASE_WEIGHT
    memory_weight: float = DEFAULT_MEMORY_WEIGHT
    source_weight: float = DEFAULT_SOURCE_WEIGHT


@dataclass(frozen=True)
class RetrievalDecision:
    period: str
    memory_periods: tuple[str, ...]
    mean_similarity: float
    max_similarity: float
    memory_mass: float


def rank_score_vector(ranking: Sequence[int]) -> tuple[float, ...]:
    scores = [0.0 for _ in KENO8_NUMBERS]
    for index, number in enumerate(ranking[:NUMBER_COUNT]):
        value = int(number)
        if 1 <= value <= NUMBER_COUNT:
            scores[value - 1] = float(NUMBER_COUNT - index) / float(NUMBER_COUNT)
    return tuple(scores)


def feature_vector(rankings: Mapping[str, Sequence[int]], feature_models: Sequence[str]) -> tuple[float, ...]:
    values: list[float] = []
    for name in feature_models:
        values.extend(rank_score_vector(rankings[name]))
    return tuple(values)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return float(dot / (left_norm * right_norm))


def softmax_memory(scored: Sequence[tuple[str, float]], *, temperature: float) -> tuple[tuple[str, float, float], ...]:
    if not scored:
        return ()
    temp = max(float(temperature), 1e-9)
    max_score = max(score for _period, score in scored)
    weights = [(period, score, math.exp((score - max_score) / temp)) for period, score in scored]
    total = sum(weight for _period, _score, weight in weights)
    if total <= 0.0:
        share = 1.0 / float(len(weights))
        return tuple((period, score, share) for period, score, _weight in weights)
    return tuple((period, score, weight / total) for period, score, weight in weights)


def common_periods(events_by_name: Mapping[str, Sequence[RankingEvent]], models: Sequence[str]) -> tuple[str, ...]:
    period_sets = [{event.period for event in events_by_name[name]} for name in models]
    if not period_sets:
        return ()
    return tuple(sorted(set.intersection(*period_sets), key=int))


def event_index(events_by_name: Mapping[str, Sequence[RankingEvent]]) -> dict[tuple[str, str], RankingEvent]:
    return {(model, event.period): event for model, rows in events_by_name.items() for event in rows}


def rank_from_scores(scores: Sequence[float]) -> tuple[int, ...]:
    return tuple(sorted(KENO8_NUMBERS, key=lambda number: (-float(scores[number - 1]), number)))


def blend_scores(
    *,
    base_ranking: Sequence[int],
    source_ranking: Sequence[int] | None,
    memory_scores: Sequence[float],
    config: RetrievalMemoryConfig,
) -> tuple[int, ...]:
    base = rank_score_vector(base_ranking)
    source = rank_score_vector(source_ranking or ())
    scores = [
        config.base_weight * base[index]
        + config.source_weight * source[index]
        + config.memory_weight * float(memory_scores[index])
        for index in range(NUMBER_COUNT)
    ]
    return rank_from_scores(scores)


def memory_scores(
    *,
    memories: Sequence[tuple[str, float, float]],
    actual_by_period: Mapping[str, frozenset[int]],
) -> tuple[float, ...]:
    scores = [0.0 for _number in KENO8_NUMBERS]
    for period, _similarity, weight in memories:
        for number in actual_by_period[period]:
            value = int(number)
            if 1 <= value <= NUMBER_COUNT:
                scores[value - 1] += float(weight)
    return tuple(scores)


def select_memories(
    *,
    query: Sequence[float],
    prior_periods: Sequence[str],
    features_by_period: Mapping[str, Sequence[float]],
    config: RetrievalMemoryConfig,
) -> tuple[tuple[str, float, float], ...]:
    scored = [(period, cosine_similarity(query, features_by_period[period])) for period in prior_periods]
    best = sorted(scored, key=lambda row: (-row[1], int(row[0])))[: max(1, int(config.memory_count))]
    return softmax_memory(best, temperature=config.similarity_temperature)


def decision_from_memories(period: str, memories: Sequence[tuple[str, float, float]]) -> RetrievalDecision:
    similarities = [similarity for _period, similarity, _weight in memories]
    return RetrievalDecision(
        period=period,
        memory_periods=tuple(memory_period for memory_period, _similarity, _weight in memories),
        mean_similarity=round(sum(similarities) / len(similarities), 6) if similarities else 0.0,
        max_similarity=round(max(similarities), 6) if similarities else 0.0,
        memory_mass=round(sum(weight for _period, _similarity, weight in memories), 6),
    )


def build_ret_v2_events(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    *,
    config: RetrievalMemoryConfig = RetrievalMemoryConfig(),
) -> tuple[tuple[RankingEvent, ...], tuple[RetrievalDecision, ...]]:
    models = tuple(dict.fromkeys((config.base_model, config.source_model, *config.feature_models)))
    periods = common_periods(events_by_name, models)
    by = event_index(events_by_name)
    features = {
        period: feature_vector({name: by[(name, period)].ranked for name in config.feature_models}, config.feature_models)
        for period in periods
    }
    actual = {period: by[(config.base_model, period)].actual for period in periods}
    rows: list[RankingEvent] = []
    decisions: list[RetrievalDecision] = []
    for index, period in enumerate(periods):
        base_event = by[(config.base_model, period)]
        memories = ()
        if index >= config.min_history:
            memories = select_memories(query=features[period], prior_periods=periods[:index], features_by_period=features, config=config)
        ranking = blend_scores(
            base_ranking=base_event.ranked,
            source_ranking=by[(config.source_model, period)].ranked,
            memory_scores=memory_scores(memories=memories, actual_by_period=actual),
            config=config,
        )
        rows.append(RankingEvent(period=period, model=config.output_model, ranked=ranking, actual=base_event.actual))
        decisions.append(decision_from_memories(period, memories))
    return tuple(rows), tuple(decisions)


def current_ret_v2_ranking(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    current_by_name: Mapping[str, Sequence[int]],
    *,
    config: RetrievalMemoryConfig = RetrievalMemoryConfig(),
) -> tuple[tuple[int, ...], RetrievalDecision]:
    periods = common_periods(events_by_name, (config.base_model, *config.feature_models))
    by = event_index(events_by_name)
    features = {
        period: feature_vector({name: by[(name, period)].ranked for name in config.feature_models}, config.feature_models)
        for period in periods
    }
    actual = {period: by[(config.base_model, period)].actual for period in periods}
    query = feature_vector(current_by_name, config.feature_models)
    memories = select_memories(query=query, prior_periods=periods, features_by_period=features, config=config)
    ranking = blend_scores(
        base_ranking=current_by_name[config.base_model],
        source_ranking=current_by_name.get(config.source_model),
        memory_scores=memory_scores(memories=memories, actual_by_period=actual),
        config=config,
    )
    return ranking, decision_from_memories("current", memories)


def retrieval_summary(decisions: Sequence[RetrievalDecision]) -> dict[str, Any]:
    with_memory = [decision for decision in decisions if decision.memory_periods]
    return {
        "count": len(decisions),
        "with_memory": len(with_memory),
        "avg_mean_similarity": round(sum(row.mean_similarity for row in with_memory) / len(with_memory), 6) if with_memory else 0.0,
        "avg_max_similarity": round(sum(row.max_similarity for row in with_memory) / len(with_memory), 6) if with_memory else 0.0,
        "tail": [decision.__dict__ for decision in decisions[-20:]],
    }
