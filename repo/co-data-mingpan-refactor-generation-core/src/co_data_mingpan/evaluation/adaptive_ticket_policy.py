"""Rolling policy selector for already-built xuan5 ticket decisions."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any, Mapping, Sequence

from co_data_mingpan.evaluation.xuan5_ticket_math import max_drawdown, ratio


@dataclass(frozen=True)
class AdaptiveTicketPolicyConfig:
    output_policy: str = "adaptive_xuan5_policy"
    default_policy: str = "raw_top5"
    candidate_policies: tuple[str, ...] = ("raw_top5", "poisson_ev", "top3_fill2", "top4_fill1", "front8_top5")
    calibration_window: int = 60
    min_history: int = 40
    margin: float = 0.0


def build_adaptive_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: AdaptiveTicketPolicyConfig = AdaptiveTicketPolicyConfig(),
) -> tuple[dict[str, Any], ...]:
    validate_config(config)
    by_period = group_rows(rows, required_policies=config.candidate_policies)
    periods = tuple(sorted(by_period, key=int))
    selected = []
    for index, period in enumerate(periods):
        train_periods = periods[max(0, index - int(config.calibration_window)) : index]
        policy = choose_policy(by_period, train_periods, config=config)
        selected.append(adapt_row(by_period[period][policy], policy, config.output_policy))
    return tuple(selected)


def choose_current_policy(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: AdaptiveTicketPolicyConfig = AdaptiveTicketPolicyConfig(),
) -> str:
    validate_config(config)
    by_period = group_rows(rows, required_policies=config.candidate_policies)
    periods = tuple(sorted(by_period, key=int))
    train_periods = periods[-int(config.calibration_window) :]
    return choose_policy(by_period, train_periods, config=config)


def choose_policy(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    train_periods: Sequence[str],
    *,
    config: AdaptiveTicketPolicyConfig,
) -> str:
    validate_config(config)
    if len(train_periods) < int(config.min_history):
        return config.default_policy
    scores = {policy: policy_score(by_period, train_periods, policy) for policy in config.candidate_policies}
    default_score = scores[config.default_policy]
    best_policy, best_score = max(scores.items(), key=lambda item: item[1])
    if best_policy != config.default_policy and best_score[0] < default_score[0] + float(config.margin):
        return config.default_policy
    return best_policy


def policy_score(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    periods: Sequence[str],
    policy: str,
) -> tuple[float, int, float, float]:
    rows = [by_period[period][policy] for period in periods]
    no_hit5 = [net_without_hit5(row) for row in rows]
    hit4 = sum(int(row["hits"]) == 4 for row in rows)
    avg_hits = mean(float(row["hits"]) for row in rows)
    drawdown = max_drawdown(no_hit5)
    return (mean(no_hit5), hit4, avg_hits, -drawdown)


def validate_config(config: AdaptiveTicketPolicyConfig) -> None:
    if config.default_policy not in config.candidate_policies:
        raise ValueError(f"default_policy must be included in candidate_policies: {config.default_policy}")


def group_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    required_policies: Sequence[str] = AdaptiveTicketPolicyConfig().candidate_policies,
) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["period"]), {})[str(row["policy"])] = row
    required = {str(policy) for policy in required_policies}
    missing = {period: sorted(required - set(policy_rows)) for period, policy_rows in grouped.items() if required - set(policy_rows)}
    if missing:
        raise KeyError(f"missing policy rows for adaptive selector: {missing}")
    return grouped


def adapt_row(row: Mapping[str, Any], selected_policy: str, output_policy: str) -> dict[str, Any]:
    result = dict(row)
    result["selected_policy"] = selected_policy
    result["policy"] = output_policy
    return result


def net_without_hit5(row: Mapping[str, Any]) -> float:
    return float(row["gross_prize"]) - float(row["hit5_gross"]) - float(row["stake"])


def adaptive_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for row in rows:
        selected = str(row.get("selected_policy", row.get("policy")))
        counts[selected] = counts.get(selected, 0) + 1
    total = sum(counts.values())
    return {
        "period_count": total,
        "selection_counts": dict(sorted(counts.items())),
        "selection_rates": {key: ratio(value, total) for key, value in sorted(counts.items())},
    }
