"""Per-number calibration cards and controlled mingpan companion rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.retrieval_memory import NUMBER_COUNT, rank_score_vector, rank_from_scores

DEFAULT_PRIOR = 0.25
DEFAULT_SMOOTHING = 12.0
DEFAULT_CALIBRATION_WINDOW = 120


@dataclass(frozen=True)
class CalibrationCardConfig:
    base_model: str = "gpt_data"
    gate_model: str = "source_gate"
    mingpan_model: str = "mingpan_line"
    output_model: str = "calibrated_mingpan_companion"
    calibration_window: int = DEFAULT_CALIBRATION_WINDOW
    min_history: int = 40
    prior: float = DEFAULT_PRIOR
    smoothing: float = DEFAULT_SMOOTHING
    base_weight: float = 1.0
    gate_weight: float = 0.08
    calibrated_lift_weight: float = 1.6
    triple_bonus: float = 0.24
    confirmed_bonus: float = 0.12
    width_bonus: float = 0.02
    protected_front: int = 5


@dataclass(frozen=True)
class CalibrationDecision:
    period: str
    trained_periods: int
    avg_calibrated_probability: float
    mingpan_false_positive_rate: float


def rank_position_map(ranking: Sequence[int]) -> dict[int, int]:
    return {int(number): index + 1 for index, number in enumerate(ranking[:NUMBER_COUNT])}


def rank_bin(position: int | None) -> str:
    if position is None:
        return "rest"
    if position <= 5:
        return "top5"
    if position <= 12:
        return "top12"
    if position <= 20:
        return "top20"
    return "rest"


def period_bins(rankings: Mapping[str, Sequence[int]], *, config: CalibrationCardConfig) -> dict[int, tuple[str, str, str]]:
    maps = {
        config.base_model: rank_position_map(rankings[config.base_model]),
        config.gate_model: rank_position_map(rankings[config.gate_model]),
        config.mingpan_model: rank_position_map(rankings[config.mingpan_model]),
    }
    return {
        number: (
            rank_bin(maps[config.base_model].get(number)),
            rank_bin(maps[config.gate_model].get(number)),
            rank_bin(maps[config.mingpan_model].get(number)),
        )
        for number in KENO8_NUMBERS
    }


def common_periods(events_by_name: Mapping[str, Sequence[RankingEvent]], models: Sequence[str]) -> tuple[str, ...]:
    period_sets = [{event.period for event in events_by_name[name]} for name in models]
    if not period_sets:
        return ()
    return tuple(sorted(set.intersection(*period_sets), key=int))


def event_index(events_by_name: Mapping[str, Sequence[RankingEvent]]) -> dict[tuple[str, str], RankingEvent]:
    return {(name, event.period): event for name, rows in events_by_name.items() for event in rows}


def calibration_counts(
    *,
    periods: Sequence[str],
    by: Mapping[tuple[str, str], RankingEvent],
    config: CalibrationCardConfig,
) -> dict[tuple[str, str, str], list[float]]:
    counts: dict[tuple[str, str, str], list[float]] = {}
    for period in periods:
        rankings = {name: by[(name, period)].ranked for name in (config.base_model, config.gate_model, config.mingpan_model)}
        actual = by[(config.base_model, period)].actual
        for number, key in period_bins(rankings, config=config).items():
            row = counts.setdefault(key, [0.0, 0.0])
            row[0] += 1.0
            row[1] += 1.0 if number in actual else 0.0
    return counts


def calibrated_probability(
    key: tuple[str, str, str],
    counts: Mapping[tuple[str, str, str], Sequence[float]],
    *,
    config: CalibrationCardConfig,
) -> float:
    total, hits = counts.get(key, (0.0, 0.0))
    prior_mass = config.prior * config.smoothing
    return float((hits + prior_mass) / (total + config.smoothing))


def mingpan_false_positive_rate(
    *,
    periods: Sequence[str],
    by: Mapping[tuple[str, str], RankingEvent],
    config: CalibrationCardConfig,
) -> float:
    misses = 0
    total = 0
    for period in periods:
        event = by[(config.mingpan_model, period)]
        actual = by[(config.base_model, period)].actual
        for number in event.ranked[:5]:
            total += 1
            misses += 0 if int(number) in actual else 1
    return float(misses / total) if total else 0.0


def controlled_mingpan_bonus(
    *,
    number: int,
    rankings: Mapping[str, Sequence[int]],
    false_positive_rate: float,
    config: CalibrationCardConfig,
) -> float:
    base_top20 = set(rankings[config.base_model][:20])
    gate_top20 = set(rankings[config.gate_model][:20])
    mingpan_top20 = set(rankings[config.mingpan_model][:20])
    if number not in mingpan_top20:
        return 0.0
    reliability = max(0.0, 1.0 - false_positive_rate)
    mingpan_score = rank_score_vector(rankings[config.mingpan_model])[number - 1]
    if number in base_top20 and number in gate_top20:
        return config.triple_bonus * reliability * mingpan_score
    if number in base_top20 or number in gate_top20:
        return config.confirmed_bonus * reliability * mingpan_score
    return config.width_bonus * reliability * mingpan_score


def protect_front(
    *,
    ranked: Sequence[int],
    rankings: Mapping[str, Sequence[int]],
    config: CalibrationCardConfig,
) -> tuple[int, ...]:
    base_gate = set(rankings[config.base_model][:20]) | set(rankings[config.gate_model][:20])
    mingpan = set(rankings[config.mingpan_model][:20])
    protected = []
    delayed = []
    for number in ranked:
        target = delayed if int(number) in mingpan and int(number) not in base_gate and len(protected) < config.protected_front else protected
        target.append(int(number))
    return tuple([*protected[: config.protected_front], *delayed, *protected[config.protected_front:]])


def score_period(
    *,
    rankings: Mapping[str, Sequence[int]],
    counts: Mapping[tuple[str, str, str], Sequence[float]],
    false_positive_rate: float,
    config: CalibrationCardConfig,
) -> tuple[tuple[int, ...], float]:
    bins = period_bins(rankings, config=config)
    base = rank_score_vector(rankings[config.base_model])
    gate = rank_score_vector(rankings[config.gate_model])
    probabilities = []
    scores = []
    for number in KENO8_NUMBERS:
        probability = calibrated_probability(bins[number], counts, config=config)
        probabilities.append(probability)
        lift = probability - config.prior
        bonus = controlled_mingpan_bonus(number=number, rankings=rankings, false_positive_rate=false_positive_rate, config=config)
        scores.append(config.base_weight * base[number - 1] + config.gate_weight * gate[number - 1] + config.calibrated_lift_weight * lift + bonus)
    ranked = protect_front(ranked=rank_from_scores(scores), rankings=rankings, config=config)
    return ranked, sum(probabilities) / len(probabilities)


def build_calibrated_events(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    *,
    config: CalibrationCardConfig = CalibrationCardConfig(),
) -> tuple[tuple[RankingEvent, ...], tuple[CalibrationDecision, ...]]:
    models = (config.base_model, config.gate_model, config.mingpan_model)
    periods = common_periods(events_by_name, models)
    by = event_index(events_by_name)
    rows: list[RankingEvent] = []
    decisions: list[CalibrationDecision] = []
    for index, period in enumerate(periods):
        start = max(0, index - int(config.calibration_window))
        train_periods = periods[start:index]
        rankings = {name: by[(name, period)].ranked for name in models}
        counts = calibration_counts(periods=train_periods, by=by, config=config)
        false_positive = mingpan_false_positive_rate(periods=train_periods, by=by, config=config)
        ranked, avg_probability = score_period(rankings=rankings, counts=counts, false_positive_rate=false_positive, config=config)
        if index < config.min_history:
            ranked = by[(config.base_model, period)].ranked
        rows.append(RankingEvent(period=period, model=config.output_model, ranked=ranked, actual=by[(config.base_model, period)].actual))
        decisions.append(
            CalibrationDecision(
                period=period,
                trained_periods=len(train_periods),
                avg_calibrated_probability=round(avg_probability, 6),
                mingpan_false_positive_rate=round(false_positive, 6),
            )
        )
    return tuple(rows), tuple(decisions)


def current_calibrated_ranking(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    current_by_name: Mapping[str, Sequence[int]],
    *,
    config: CalibrationCardConfig = CalibrationCardConfig(),
) -> tuple[tuple[int, ...], CalibrationDecision]:
    models = (config.base_model, config.gate_model, config.mingpan_model)
    periods = common_periods(events_by_name, models)
    by = event_index(events_by_name)
    train_periods = periods[-int(config.calibration_window) :]
    counts = calibration_counts(periods=train_periods, by=by, config=config)
    false_positive = mingpan_false_positive_rate(periods=train_periods, by=by, config=config)
    rankings = {name: current_by_name[name] for name in models}
    ranked, avg_probability = score_period(rankings=rankings, counts=counts, false_positive_rate=false_positive, config=config)
    return ranked, CalibrationDecision("current", len(train_periods), round(avg_probability, 6), round(false_positive, 6))


def calibration_summary(decisions: Sequence[CalibrationDecision]) -> dict[str, Any]:
    mature = [decision for decision in decisions if decision.trained_periods > 0]
    return {
        "count": len(decisions),
        "mature_count": len(mature),
        "avg_mingpan_false_positive_rate": round(sum(row.mingpan_false_positive_rate for row in mature) / len(mature), 6) if mature else 0.0,
        "tail": [decision.__dict__ for decision in decisions[-20:]],
    }
