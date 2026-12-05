"""Dynamic rank-composition policies for LotteryGPT.

The existing experiments show that a fixed ``front8_gate_fill_data`` can improve
front precision but sometimes hurts the most recent top5.  This module keeps the
successful idea but makes the front depth a low-variance, auditable decision
based only on information available before the target period.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.fusion.metrics import hit_count


@dataclass(frozen=True)
class DynamicFrontDepthConfig:
    base_model: str = "gpt_data"
    front_model: str = "source_gate"
    output_model: str = "dynamic_front_depth_gpt_data"
    allowed_depths: tuple[int, ...] = (0, 5, 8, 12)
    default_depth: int = 5
    rolling_short: int = 20
    rolling_medium: int = 40
    rolling_long: int = 80
    min_history: int = 30
    safe_overlap20: int = 8
    disagreement_overlap20: int = 5
    gate_top8_lift_threshold: float = 0.05
    gate_top5_weak_threshold: float = -0.12
    gate_top5_strong_threshold: float = 0.05
    ret_alignment_bonus_threshold: float = 0.0


@dataclass(frozen=True)
class FrontDepthDecision:
    period: str
    depth: int
    reason: str
    confidence: float
    diagnostics: dict[str, float]


def merge_front(front: Sequence[int], back: Sequence[int], front_size: int) -> tuple[int, ...]:
    values: list[int] = []
    seen: set[int] = set()
    for number in [*front[: max(0, int(front_size))], *back, *KENO8_NUMBERS]:
        value = int(number)
        if value not in seen:
            values.append(value)
            seen.add(value)
    return tuple(values)


def overlap_count(left: Sequence[int], right: Sequence[int], cut: int) -> int:
    return len(set(int(value) for value in left[:cut]) & set(int(value) for value in right[:cut]))


def rank_distance(left: Sequence[int], right: Sequence[int], cut: int = 20) -> float:
    """Average absolute rank displacement on the union of both top-k lists."""
    left_pos = {int(value): index for index, value in enumerate(left[:cut])}
    right_pos = {int(value): index for index, value in enumerate(right[:cut])}
    numbers = set(left_pos) | set(right_pos)
    if not numbers:
        return 0.0
    missing = cut + 1
    return sum(abs(left_pos.get(number, missing) - right_pos.get(number, missing)) for number in numbers) / len(numbers)


def common_periods(events_by_name: Mapping[str, Sequence[RankingEvent]], models: Sequence[str]) -> tuple[str, ...]:
    sets = [{event.period for event in events_by_name[model]} for model in models]
    if not sets:
        return ()
    return tuple(sorted(set.intersection(*sets), key=int))


def index_events(events: Sequence[RankingEvent]) -> dict[tuple[str, str], RankingEvent]:
    return {(event.model, event.period): event for event in events}


def rolling_hit_avg(
    by_model_period: Mapping[tuple[str, str], RankingEvent],
    *,
    model: str,
    periods: Sequence[str],
    current_index: int,
    cut: int,
    window: int,
) -> float:
    start = max(0, current_index - int(window))
    scope = periods[start:current_index]
    hits = [hit_count(by_model_period[(model, period)].ranked[:cut], by_model_period[(model, period)].actual) for period in scope if (model, period) in by_model_period]
    return float(mean(hits)) if hits else 0.0


def decide_depth(
    *,
    period: str,
    history_count: int,
    base_ranking: Sequence[int],
    front_ranking: Sequence[int],
    diagnostics: Mapping[str, float],
    config: DynamicFrontDepthConfig = DynamicFrontDepthConfig(),
) -> FrontDepthDecision:
    """Choose how many front slots should be delegated to source_gate.

    The rule deliberately has few degrees of freedom.  It is meant to be a
    safer replacement for a learned gate on a small, noisy dataset.
    """
    if history_count < config.min_history:
        return FrontDepthDecision(
            period=period,
            depth=0,
            reason="warmup_use_primary_only",
            confidence=0.55,
            diagnostics=dict(diagnostics),
        )

    overlap20 = overlap_count(base_ranking, front_ranking, 20)
    overlap8 = overlap_count(base_ranking, front_ranking, 8)
    distance20 = rank_distance(base_ranking, front_ranking, 20)
    gate_lift_top8_40 = float(diagnostics.get("gate_lift_top8_40", 0.0))
    gate_lift_top5_20 = float(diagnostics.get("gate_lift_top5_20", 0.0))
    gate_lift_top12_40 = float(diagnostics.get("gate_lift_top12_40", 0.0))
    ret_alignment = float(diagnostics.get("ret_alignment", 0.0))

    merged_diag = dict(diagnostics)
    merged_diag.update({"overlap20": float(overlap20), "overlap8": float(overlap8), "rank_distance20": float(distance20)})

    if gate_lift_top5_20 <= config.gate_top5_weak_threshold or overlap20 < config.disagreement_overlap20:
        return FrontDepthDecision(
            period=period,
            depth=0,
            reason="front_recent_top5_weak_or_high_disagreement",
            confidence=0.72,
            diagnostics=merged_diag,
        )

    if gate_lift_top8_40 >= config.gate_top8_lift_threshold and overlap20 >= config.safe_overlap20:
        depth = 8
        reason = "front_top8_lift_with_safe_overlap"
        confidence = 0.74
        if gate_lift_top5_20 >= config.gate_top5_strong_threshold and overlap8 >= 3:
            depth = 12 if 12 in config.allowed_depths and gate_lift_top12_40 > 0 else 8
            reason = "front_top5_and_top8_confirmed"
            confidence = 0.78
        if ret_alignment > config.ret_alignment_bonus_threshold and depth < 8:
            depth = 8
            reason += "+ret_aligned"
        return FrontDepthDecision(period=period, depth=depth, reason=reason, confidence=confidence, diagnostics=merged_diag)

    if overlap20 >= config.safe_overlap20 and gate_lift_top5_20 > -0.05:
        return FrontDepthDecision(
            period=period,
            depth=5,
            reason="moderate_front_companion",
            confidence=0.63,
            diagnostics=merged_diag,
        )

    return FrontDepthDecision(
        period=period,
        depth=0,
        reason="primary_width_preferred",
        confidence=0.60,
        diagnostics=merged_diag,
    )


def build_dynamic_front_events(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    *,
    config: DynamicFrontDepthConfig = DynamicFrontDepthConfig(),
) -> tuple[tuple[RankingEvent, ...], tuple[FrontDepthDecision, ...]]:
    """Create walk-forward dynamic front-fill events without future leakage."""
    base = tuple(events_by_name[config.base_model])
    front = tuple(events_by_name[config.front_model])
    rows = [*base, *front]
    by = index_events(rows)
    periods = common_periods(events_by_name, (config.base_model, config.front_model))
    out: list[RankingEvent] = []
    decisions: list[FrontDepthDecision] = []
    for index, period in enumerate(periods):
        base_event = by[(config.base_model, period)]
        front_event = by[(config.front_model, period)]
        diagnostics = {
            "gate_lift_top5_20": rolling_hit_avg(by, model=config.front_model, periods=periods, current_index=index, cut=5, window=config.rolling_short)
            - rolling_hit_avg(by, model=config.base_model, periods=periods, current_index=index, cut=5, window=config.rolling_short),
            "gate_lift_top8_40": rolling_hit_avg(by, model=config.front_model, periods=periods, current_index=index, cut=8, window=config.rolling_medium)
            - rolling_hit_avg(by, model=config.base_model, periods=periods, current_index=index, cut=8, window=config.rolling_medium),
            "gate_lift_top12_40": rolling_hit_avg(by, model=config.front_model, periods=periods, current_index=index, cut=12, window=config.rolling_medium)
            - rolling_hit_avg(by, model=config.base_model, periods=periods, current_index=index, cut=12, window=config.rolling_medium),
        }
        decision = decide_depth(
            period=period,
            history_count=index,
            base_ranking=base_event.ranked,
            front_ranking=front_event.ranked,
            diagnostics=diagnostics,
            config=config,
        )
        ranking = merge_front(front_event.ranked, base_event.ranked, decision.depth)
        out.append(RankingEvent(period, config.output_model, ranking, base_event.actual))
        decisions.append(decision)
    return tuple(out), tuple(decisions)


def current_dynamic_ranking(
    *,
    current_base: Sequence[int],
    current_front: Sequence[int],
    decisions: Sequence[FrontDepthDecision],
    config: DynamicFrontDepthConfig = DynamicFrontDepthConfig(),
) -> tuple[tuple[int, ...], FrontDepthDecision]:
    """Apply the most recent decision style to current unlabelled rankings."""
    if decisions:
        latest = decisions[-1]
        depth = latest.depth
        reason = f"current_uses_latest_backtest_decision:{latest.reason}"
        confidence = latest.confidence
        diagnostics = dict(latest.diagnostics)
    else:
        depth = config.default_depth
        reason = "current_default_depth"
        confidence = 0.55
        diagnostics = {}
    decision = FrontDepthDecision(period="current", depth=depth, reason=reason, confidence=confidence, diagnostics=diagnostics)
    return merge_front(current_front, current_base, depth), decision


def decision_summary(decisions: Sequence[FrontDepthDecision]) -> dict[str, Any]:
    if not decisions:
        return {"count": 0, "depth_counts": {}, "reason_counts": {}}
    depth_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for decision in decisions:
        depth_counts[str(decision.depth)] = depth_counts.get(str(decision.depth), 0) + 1
        reason_counts[decision.reason] = reason_counts.get(decision.reason, 0) + 1
    return {
        "count": len(decisions),
        "depth_counts": depth_counts,
        "reason_counts": reason_counts,
        "avg_confidence": round(mean(decision.confidence for decision in decisions), 6),
        "tail": [decision.__dict__ for decision in decisions[-20:]],
    }
