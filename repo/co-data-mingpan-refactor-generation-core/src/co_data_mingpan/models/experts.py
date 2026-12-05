"""Interpretable expert score functions for small Keno8 MoE fusion."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.sources.models import NumberSource

ALL_NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
NUMBER_COUNT = len(ALL_NUMBERS)


@dataclass(frozen=True)
class ExpertScores:
    name: str
    scores: np.ndarray
    metadata: Mapping[str, object] | None = None


def empty_scores(fill: float = 0.0) -> np.ndarray:
    return np.full(NUMBER_COUNT, fill, dtype=np.float64)


def normalize(scores: Sequence[float]) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.shape != (NUMBER_COUNT,):
        raise ValueError(f"expected {NUMBER_COUNT} scores, got {arr.shape}")
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def ranking_from_scores(scores: Sequence[float]) -> tuple[int, ...]:
    arr = np.asarray(scores, dtype=np.float64)
    return tuple(number for _, number in sorted(zip(-arr, ALL_NUMBERS), key=lambda item: (item[0], item[1])))


def scores_from_ranking(ranking: Sequence[int], base: float = 1.0) -> np.ndarray:
    scores = empty_scores()
    max_rank = max(len(ranking), 1)
    for rank, number in enumerate(ranking, start=1):
        if KENO8_MIN_NUMBER <= int(number) <= KENO8_MAX_NUMBER:
            scores[int(number) - KENO8_MIN_NUMBER] = base * (max_rank - rank + 1) / max_rank
    return scores


def frequency_expert(draws: Sequence[Draw], window: int = 32) -> ExpertScores:
    counter: Counter[int] = Counter()
    for draw in draws[-window:]:
        counter.update(draw.numbers)
    return ExpertScores(
        name=f"expert_hot_w{window}",
        scores=normalize([counter.get(number, 0) for number in ALL_NUMBERS]),
        metadata={"window": window},
    )


def cold_expert(draws: Sequence[Draw], window: int = 32) -> ExpertScores:
    hot = frequency_expert(draws, window).scores
    return ExpertScores(name=f"expert_cold_w{window}", scores=1.0 - hot, metadata={"window": window})


def omission_expert(draws: Sequence[Draw]) -> ExpertScores:
    last_seen = {number: -1 for number in ALL_NUMBERS}
    for index, draw in enumerate(draws):
        for number in draw.numbers:
            last_seen[number] = index
    tail = len(draws)
    gaps = [tail - last_seen[number] for number in ALL_NUMBERS]
    return ExpertScores(name="expert_omission_gap", scores=normalize(gaps), metadata=None)


def neighbor_expert(base_ranking: Sequence[int], radius: int = 1, top_n: int = 12) -> ExpertScores:
    scores = empty_scores()
    ranked = list(dict.fromkeys(int(number) for number in base_ranking[:top_n]))
    for number in ranked:
        for candidate in range(max(KENO8_MIN_NUMBER, number - radius), min(KENO8_MAX_NUMBER, number + radius) + 1):
            if candidate == number:
                scores[candidate - KENO8_MIN_NUMBER] += 0.4
            else:
                scores[candidate - KENO8_MIN_NUMBER] += 1.0 / (1.0 + abs(candidate - number))
    return ExpertScores(name=f"expert_neighbor_r{radius}", scores=normalize(scores), metadata={"top_n": top_n})


def zone_balance_expert(reference_scores: Sequence[float] | None = None, zone_size: int = 10) -> ExpertScores:
    ref = normalize(reference_scores) if reference_scores is not None else np.ones(NUMBER_COUNT, dtype=np.float64)
    scores = empty_scores()
    # Penalize zones already dominant in reference scores; this encourages coverage.
    zone_totals: dict[int, float] = {}
    for number, value in zip(ALL_NUMBERS, ref):
        zone = (number - 1) // zone_size
        zone_totals[zone] = zone_totals.get(zone, 0.0) + float(value)
    max_total = max(zone_totals.values()) if zone_totals else 1.0
    for number in ALL_NUMBERS:
        zone = (number - 1) // zone_size
        within = (number - 1) % zone_size
        middle_prior = 1.0 / (1.0 + abs(within - (zone_size - 1) / 2.0))
        scores[number - KENO8_MIN_NUMBER] = (1.0 - zone_totals.get(zone, 0.0) / max_total) + 0.1 * middle_prior
    return ExpertScores(name="expert_zone_balance", scores=normalize(scores), metadata={"zone_size": zone_size})


def source_rank_expert(source: NumberSource) -> ExpertScores:
    return ExpertScores(
        name=f"expert_source_{source.name}",
        scores=normalize(scores_from_ranking(source.ranked_numbers)),
        metadata={"family": source.family, "period": source.period},
    )


def mtp_probability_expert(probabilities: Sequence[float], name: str = "expert_mtp_probability") -> ExpertScores:
    return ExpertScores(name=name, scores=normalize(probabilities), metadata=None)


def build_default_experts(
    draws: Sequence[Draw],
    current_sources: Sequence[NumberSource] = (),
    mtp_probabilities: Sequence[float] | None = None,
) -> tuple[ExpertScores, ...]:
    experts: list[ExpertScores] = [
        frequency_expert(draws, 16),
        frequency_expert(draws, 32),
        cold_expert(draws, 32),
        omission_expert(draws),
    ]
    if current_sources:
        fusion = next((source for source in current_sources if source.name == "fusion_line"), current_sources[0])
        experts.append(neighbor_expert(fusion.ranked_numbers, radius=1, top_n=12))
        experts.append(zone_balance_expert(scores_from_ranking(fusion.ranked_numbers)))
        experts.extend(source_rank_expert(source) for source in current_sources)
    else:
        experts.append(zone_balance_expert())
    if mtp_probabilities is not None:
        experts.insert(0, mtp_probability_expert(mtp_probabilities))
    return tuple(experts)
