"""Shared forward-generation assembly for verifier consumers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.domain.candidates import CandidateBuildRequest, CandidateBuilder
from co_data_mingpan.domain.features import FeatureBuilder, FeatureBuildRequest, FeatureVector
from co_data_mingpan.evaluation.expanded_ticket_pool import CandidatePoolConfig, CandidateTicket
from co_data_mingpan.evaluation.ticket_pattern_mining import build_co_occurrence_tables

PATTERN_WINDOW = 120
NUMBER_UNIVERSE_SIZE = 80


@dataclass(frozen=True)
class ForwardBuildRequest:
    target_period: str
    upstream_rankings: Mapping[str, Sequence[int]]
    current_upstream_ranking: Sequence[int]
    residual_memory: Mapping[str, Any]
    train_rows: Sequence[Mapping[str, Any]]
    actual_by_period: Mapping[str, set[int]]
    candidate_config: CandidatePoolConfig
    feature_index: tuple[str, ...]


@dataclass(frozen=True)
class ForwardBuildResult:
    candidates: tuple[CandidateTicket, ...]
    features: Mapping[tuple[int, ...], FeatureVector]
    pattern_window: tuple[str | None, str | None]


@dataclass(frozen=True)
class ForwardServices:
    candidate_builder: CandidateBuilder
    feature_builder: FeatureBuilder


def build_forward_inputs(
    request: ForwardBuildRequest,
    services: ForwardServices,
) -> ForwardBuildResult:
    """Assemble the open period's candidates and features from real inputs only.

    Nothing here is invented for the target period: the residual slots come from
    the producer's own forward output, the cadence and hit4+ history come from
    settled periods, and the co-occurrence tables are built strictly before the
    target. A feature that cannot be computed this way does not exist any more.
    """
    upstream = validated_upstream_ranking(request.current_upstream_ranking)
    residual_rankings = current_residual_rankings(
        request.residual_memory,
        request.target_period,
        request.actual_by_period,
    )
    training_rows = group_policy_rows(request.train_rows)
    pattern_tables, pattern_window = pattern_inputs(
        request.actual_by_period,
        request.target_period,
    )
    candidates = services.candidate_builder.build(CandidateBuildRequest(
        period=request.target_period,
        residual_ranking=tuple(residual_rankings[0]),
        source_gate_ranking=tuple(residual_rankings[1]),
        past_hit4plus_tickets=past_hit4plus_tickets(
            training_rows,
            request.target_period,
            request.candidate_config.cadence_lookback,
        ),
        pattern_tables=pattern_tables,
        config=request.candidate_config,
    )).candidates
    feature_request = _feature_request(
        request,
        candidates=candidates,
        residual_rankings=residual_rankings,
        upstream=upstream,
        pattern_tables=pattern_tables,
    )
    return ForwardBuildResult(
        candidates=candidates,
        features=services.feature_builder.build(feature_request).features,
        pattern_window=pattern_window,
    )


def _feature_request(
    request: ForwardBuildRequest,
    *,
    candidates: tuple[CandidateTicket, ...],
    residual_rankings: Sequence[Sequence[int]],
    upstream: tuple[int, ...],
    pattern_tables: Any,
) -> FeatureBuildRequest:
    residual_memory = json.loads(json.dumps(request.residual_memory))
    residual_memory["historical_rankings_by_period"][request.target_period] = residual_rankings
    return FeatureBuildRequest(
        period=request.target_period,
        candidates=candidates,
        events={**request.upstream_rankings, request.target_period: upstream},
        residual_memory=residual_memory,
        policy_rows=group_policy_rows(request.train_rows),
        pattern_tables=pattern_tables,
        feature_index=request.feature_index,
    )


def validated_upstream_ranking(ranking: Sequence[int]) -> tuple[int, ...]:
    """The producer's own ranking for the open period, checked for parity.

    Settled periods carry a full permutation of 1..80 from the base-events
    producer; the open period must carry the same shape from that producer's
    ``current_by_name`` slot, never a substitute assembled from daily lines.
    """
    numbers = tuple(int(number) for number in ranking)
    if sorted(numbers) != list(range(1, NUMBER_UNIVERSE_SIZE + 1)):
        raise ValueError(
            f"current upstream ranking must be a permutation of 1..{NUMBER_UNIVERSE_SIZE}, "
            f"got {len(numbers)} numbers ({len(set(numbers))} distinct)"
        )
    return numbers


def current_residual_rankings(
    residual_memory: Mapping[str, Any],
    target_period: str,
    actual_by_period: Mapping[str, set[int]],
) -> tuple[tuple[int, ...], ...]:
    """Return the producer's own forward slots for the open period.

    ``historical_rankings_by_period[P]`` and ``current_rankings`` are emitted by one
    generator, so serving ``current_rankings`` keeps the training slot semantics
    (protected_augmented / residual_tail_only / underpredicted_pool) instead of
    substituting unrelated daily lines.
    """
    historical = _historical_rankings(residual_memory)
    _assert_trained_through_target(historical, target_period, actual_by_period)
    current = residual_memory.get("current_rankings")
    if not isinstance(current, Sequence) or isinstance(current, (str, bytes)):
        raise TypeError("residual memory missing current_rankings")
    _assert_slot_parity(current, historical[max(historical, key=int)])
    return tuple(tuple(int(number) for number in slot) for slot in current)


def _historical_rankings(residual_memory: Mapping[str, Any]) -> Mapping[str, Sequence[Sequence[int]]]:
    historical = residual_memory.get("historical_rankings_by_period")
    if not isinstance(historical, Mapping) or not historical:
        raise TypeError("residual memory missing historical_rankings_by_period")
    return historical


def _assert_trained_through_target(
    historical: Mapping[str, Any],
    target_period: str,
    actual_by_period: Mapping[str, set[int]],
) -> None:
    settled_before = [period for period in actual_by_period if int(period) < int(target_period)]
    if not settled_before:
        raise ValueError(f"no settled period precedes target {target_period}")
    trained_through = max(historical, key=int)
    newest_settled = max(settled_before, key=int)
    if int(trained_through) != int(newest_settled):
        raise ValueError(
            f"residual memory is trained through {trained_through} but the newest settled "
            f"period before target {target_period} is {newest_settled}; current_rankings "
            "describe the period right after the training cutoff, so the derivative refresh "
            "must run before this forecast"
        )


def _assert_slot_parity(
    current: Sequence[Sequence[int]],
    reference: Sequence[Sequence[int]],
) -> None:
    if len(current) != len(reference):
        raise ValueError(
            f"current_rankings has {len(current)} slots but historical periods have "
            f"{len(reference)}; forward features would not match training semantics"
        )
    for index, (slot, expected) in enumerate(zip(current, reference)):
        if len(slot) != len(expected):
            raise ValueError(
                f"current_rankings slot {index} holds {len(slot)} numbers but the historical "
                f"slot holds {len(expected)}; forward features would not match training semantics"
            )


def pattern_inputs(
    actual_by_period: Mapping[str, set[int]],
    target_period: str,
) -> tuple[Any, tuple[str | None, str | None]]:
    periods = [
        period
        for period in sorted(actual_by_period, key=int)
        if int(period) < int(target_period)
    ][-PATTERN_WINDOW:]
    tables = build_co_occurrence_tables(
        [actual_by_period[period] for period in periods],
        triple_top_k=1000,
    )
    window = (periods[0], periods[-1]) if periods else (None, None)
    return tables, window


def group_policy_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["period"]), {})[str(row["policy"])] = dict(row)
    return grouped


def past_hit4plus_tickets(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    period: str,
    lookback: int,
) -> tuple[tuple[int, ...], ...]:
    periods = sorted((item for item in by_period if int(item) < int(period)), key=int)[-lookback:]
    return tuple(
        tuple(int(number) for number in row["ticket"])
        for past in periods
        for row in by_period[past].values()
        if int(row["hits"]) >= 4
    )
