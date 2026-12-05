"""Xuan5 ticket selection from a ranked top20 candidate pool."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.evaluation.roi import BASE_STAKE, PAYOUT_TABLES
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.xuan5_calibration import (
    calibrated_probabilities,
    consensus_counts,
    required_models,
)
from co_data_mingpan.evaluation.xuan5_models import (
    DEFAULT_CALIBRATION_WINDOW,
    DEFAULT_MIN_HISTORY,
    PolicyContext,
    TOP_POOL_SIZE,
    TicketDecision,
    TicketFeatures,
    Xuan5TicketPolicyConfig,
)
from co_data_mingpan.evaluation.xuan5_reporting import (
    PLAY,
    actual_index,
    common_periods,
    current_payload,
    evaluate_decision,
    event_index,
    recent_decisions,
    score_table,
    summarize_rows,
)
from co_data_mingpan.evaluation.xuan5_scoring import (
    ANCHOR_DEPTH,
    BACKFILL_START,
    FRONT_DEPTH,
    ScoreWeights,
    anchor_spread_score,
    anti_false_positive_score,
    candidate_sort_key,
    consensus_score,
    hit4_stable_score,
    neighbor_score,
    top3_fill2_score,
    top4_fill1_score,
)
from co_data_mingpan.evaluation.xuan5_ticket_math import (
    count_in,
    hit_probabilities_5,
    odd_even_score,
    product,
    rank_position_map,
    span_score,
    tail_score,
    unique_fill,
    zone_score,
)

TICKET_SIZE = 5
DEFAULT_MULTIPLIER = 5
POLICIES = (
    "raw_top5",
    "front8_top5",
    "top4_fill1",
    "top3_fill2",
    "anchor_spread",
    "consensus_ticket",
    "neighbor_ticket",
    "anti_false_positive",
    "poisson_ev",
    "hit4_stable",
)
_SEARCH_POLICIES = tuple(policy for policy in POLICIES if policy not in {"raw_top5", "front8_top5"})


def evaluate_xuan5_ticket_policies(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    *,
    config: Xuan5TicketPolicyConfig = Xuan5TicketPolicyConfig(),
    multiplier: int = DEFAULT_MULTIPLIER,
    window: int | None = None,
) -> dict[str, Any]:
    decisions = build_policy_decisions(events_by_name, config=config)
    return evaluate_xuan5_ticket_decisions(
        decisions,
        events_by_name,
        config=config,
        multiplier=multiplier,
        window=window,
    )


def evaluate_xuan5_ticket_decisions(
    decisions: Sequence[TicketDecision],
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    *,
    config: Xuan5TicketPolicyConfig = Xuan5TicketPolicyConfig(),
    multiplier: int = DEFAULT_MULTIPLIER,
    window: int | None = None,
) -> dict[str, Any]:
    scoped = recent_decisions(decisions, window)
    actual = actual_index(events_by_name, config.base_model)
    rows = [evaluate_decision(decision, actual[decision.period], multiplier) for decision in scoped]
    summaries = summarize_rows(rows)
    return {
        "window": window,
        "period_count": len(sorted({row["period"] for row in rows})),
        "multiplier": int(multiplier),
        "summary": summaries,
        "score_table": score_table(summaries),
    }


def current_xuan5_policy_tickets(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    current_by_name: Mapping[str, Sequence[int]],
    *,
    config: Xuan5TicketPolicyConfig = Xuan5TicketPolicyConfig(),
    multiplier: int = DEFAULT_MULTIPLIER,
) -> list[dict[str, Any]]:
    periods = common_periods(events_by_name, required_models(config))
    by = event_index(events_by_name)
    train_periods = periods[-int(config.calibration_window) :]
    probabilities = calibrated_probabilities(train_periods, by, current_by_name, config=config)
    rankings = {name: tuple(current_by_name[name]) for name in required_models(config)}
    decisions = choose_policy_tickets("current", rankings, probabilities, config=config)
    return [current_payload(decision, multiplier) for decision in decisions]


def build_policy_decisions(
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    *,
    config: Xuan5TicketPolicyConfig,
    worker_count: int = 1,
) -> tuple[TicketDecision, ...]:
    models = required_models(config)
    periods = common_periods(events_by_name, models)
    by = event_index(events_by_name)
    jobs = []
    for index, period in enumerate(periods):
        train = periods[max(0, index - int(config.calibration_window)) : index]
        rankings = {name: by[(name, period)].ranked for name in models}
        probabilities = calibrated_probabilities(train, by, rankings, config=config)
        jobs.append((period, rankings, probabilities, config))
    if worker_count <= 1:
        groups = map(_choose_policy_job, jobs)
        return tuple(decision for group in groups for decision in group)
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        groups = executor.map(_choose_policy_job, jobs, chunksize=1)
        return tuple(decision for group in groups for decision in group)


def _choose_policy_job(job: tuple[str, Mapping[str, Sequence[int]], Mapping[int, float], Xuan5TicketPolicyConfig]):
    period, rankings, probabilities, config = job
    return choose_policy_tickets(period, rankings, probabilities, config=config)


def choose_policy_tickets(
    period: str,
    rankings: Mapping[str, Sequence[int]],
    probabilities: Mapping[int, float],
    *,
    config: Xuan5TicketPolicyConfig,
) -> tuple[TicketDecision, ...]:
    base = tuple(int(number) for number in rankings[config.base_model][: config.top_pool_size])
    if len(base) < config.top_pool_size:
        raise ValueError("base ranking is shorter than top_pool_size")
    context = policy_context(rankings, probabilities, config)
    raw = make_decision(period, "raw_top5", tuple(sorted(base[:TICKET_SIZE])), context=context, score=0.0)
    front = front8_decision(period, context)
    best = best_search_tickets(base, context)
    decisions = [raw, front]
    for policy in _SEARCH_POLICIES:
        value = best[policy]
        if value is None:
            raise ValueError(f"no candidate ticket for policy {policy}")
        score, features = value
        decisions.append(TicketDecision(period, policy, features.ticket, round(float(score), 6), features))
    return tuple(decisions)


def best_search_tickets(
    base: tuple[int, ...],
    context: PolicyContext,
) -> dict[str, tuple[float, TicketFeatures] | None]:
    best: dict[str, tuple[float, TicketFeatures] | None] = {policy: None for policy in _SEARCH_POLICIES}
    weights = context.config.score_weights
    for ticket in combinations(base, TICKET_SIZE):
        features = ticket_features(ticket, context)
        scored = score_search_policies(features, weights)
        for policy, score in scored.items():
            update_best(best, policy, features=features, score=score)
    return best


def score_search_policies(features: TicketFeatures, weights: ScoreWeights) -> dict[str, float]:
    return {
        "top4_fill1": top4_fill1_score(features, weights),
        "top3_fill2": top3_fill2_score(features, weights),
        "anchor_spread": anchor_spread_score(features, weights),
        "consensus_ticket": consensus_score(features, weights),
        "neighbor_ticket": neighbor_score(features, weights),
        "anti_false_positive": anti_false_positive_score(features, weights),
        "poisson_ev": features.ev_roi,
        "hit4_stable": hit4_stable_score(features, weights),
    }


def front8_decision(
    period: str,
    context: PolicyContext,
) -> TicketDecision:
    rankings = context.rankings
    config = context.config
    front = unique_fill(rankings[config.front_model], rankings[config.base_model])[:TICKET_SIZE]
    return make_decision(period, "front8_top5", tuple(sorted(front)), context=context, score=0.0)


def make_decision(
    period: str,
    policy: str,
    ticket: tuple[int, ...],
    *,
    context: PolicyContext,
    score: float,
) -> TicketDecision:
    features = ticket_features(ticket, context)
    return TicketDecision(period, policy, features.ticket, round(float(score), 6), features)


def update_best(
    best: dict[str, tuple[float, TicketFeatures] | None],
    policy: str,
    *,
    features: TicketFeatures,
    score: float,
) -> None:
    current = best[policy]
    candidate_key = candidate_sort_key(score, features)
    if current is None or candidate_key > candidate_sort_key(*current):
        best[policy] = (float(score), features)


def ticket_features(
    ticket: Sequence[int],
    context: PolicyContext,
) -> TicketFeatures:
    values = normalize_xuan5_ticket(ticket)
    probs = [float(context.probabilities[number]) for number in values]
    probabilities = hit_probabilities_5(probs)
    rank_positions = [context.base_map[number] for number in values]
    payouts = PAYOUT_TABLES[PLAY]
    expected_prize = sum(probabilities[hits] * payouts.get(hits, 0.0) for hits in range(TICKET_SIZE + 1))
    return TicketFeatures(
        ticket=values,
        rank_sum=sum(rank_positions),
        rank_product=product(rank_positions),
        consensus_sum=sum(context.consensus[number] for number in values),
        anchor_count=count_in(values, context.rankings[context.config.base_model][:ANCHOR_DEPTH]),
        front5_count=count_in(values, context.rankings[context.config.base_model][:FRONT_DEPTH]),
        backfill_count=sum(context.base_map[number] > BACKFILL_START for number in values),
        neighbor_count=sum(number in context.neighbor_numbers for number in values),
        mingpan_only_count=sum(number in context.mingpan_only for number in values),
        ret_only_count=sum(number in context.ret_only for number in values),
        zone_score=zone_score(values),
        odd_even_score=odd_even_score(values),
        span_score=span_score(values),
        tail_score=tail_score(values),
        ev_roi=round(float((expected_prize - BASE_STAKE) / BASE_STAKE), 6),
        prob_ge3=round(float(probabilities[3] + probabilities[4] + probabilities[5]), 8),
        prob_ge4=round(float(probabilities[4] + probabilities[5]), 8),
        prob_hit5=round(float(probabilities[5]), 10),
    )


def policy_context(
    rankings: Mapping[str, Sequence[int]],
    probabilities: Mapping[int, float],
    config: Xuan5TicketPolicyConfig,
) -> PolicyContext:
    return PolicyContext(
        rankings=rankings,
        probabilities=probabilities,
        config=config,
        base_map=rank_position_map(rankings[config.base_model]),
        consensus=consensus_counts(rankings, config),
        neighbor_numbers=neighbor_numbers(rankings, config),
        mingpan_only=only_numbers(
            rankings,
            config.mingpan_model,
            (config.base_model, config.residual_model, config.ret_model),
            top_pool_size=config.top_pool_size,
        ),
        ret_only=only_numbers(
            rankings,
            config.ret_model,
            (config.base_model, config.residual_model, config.mingpan_model),
            top_pool_size=config.top_pool_size,
        ),
    )


def normalize_xuan5_ticket(ticket: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sorted(int(number) for number in ticket))
    if len(set(values)) != TICKET_SIZE:
        raise ValueError(f"xuan5 ticket must contain five unique numbers: {ticket}")
    return values


def neighbor_numbers(rankings: Mapping[str, Sequence[int]], config: Xuan5TicketPolicyConfig) -> frozenset[int]:
    pool = int(config.top_pool_size)
    companion = set(rankings[config.front_model][:pool]) | set(rankings[config.residual_model][:pool])
    neighbors = set()
    for anchor in rankings[config.base_model][:8]:
        for number in (int(anchor) - 1, int(anchor) + 1):
            if KENO8_MIN_NUMBER <= number <= KENO8_MAX_NUMBER and number in companion:
                neighbors.add(number)
    return frozenset(neighbors)


def only_numbers(
    rankings: Mapping[str, Sequence[int]],
    model: str,
    controls: Sequence[str],
    *,
    top_pool_size: int = TOP_POOL_SIZE,
) -> frozenset[int]:
    pool = int(top_pool_size)
    target = set(rankings[model][:pool])
    control = set().union(*(set(rankings[name][:pool]) for name in controls))
    return frozenset(target - control)
