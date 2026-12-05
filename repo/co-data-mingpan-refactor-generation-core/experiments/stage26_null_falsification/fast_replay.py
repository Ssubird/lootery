"""Fast rows-only selector replay helpers for Stage26 null permutations."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

NetFn = Callable[[Mapping[str, Any]], float]
HitFn = Callable[[Mapping[str, Any], str], int]
StakeFn = Callable[[Mapping[str, Any]], float]
RatioFn = Callable[[float, float], float]


def prefix(values: Sequence[float]) -> list[float]:
    result = [0.0]
    total = 0.0
    for value in values:
        total += float(value)
        result.append(total)
    return result


def ordered_policy_series(
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
    order: Sequence[str],
    policies: Sequence[str],
    net_fn: NetFn,
    hit_fn: HitFn,
    stake_fn: StakeFn,
) -> dict[str, dict[str, list[float]]]:
    series: dict[str, dict[str, list[float]]] = {}
    for policy in sorted(policies):
        rows = [by_period[period][policy] for period in order]
        nets = [net_fn(row) for row in rows]
        hits = [float(hit_fn(row, "hits")) for row in rows]
        hit4 = [1.0 if hit == 4 else 0.0 for hit in hits]
        stakes = [stake_fn(row) for row in rows]
        series[policy] = {
            "nets": nets,
            "hits": hits,
            "stakes": stakes,
            "net_prefix": prefix(nets),
            "hit_prefix": prefix(hits),
            "hit4_prefix": prefix(hit4),
        }
    return series


def range_drawdown(values: Sequence[float], start: int, end: int) -> float:
    equity = peak = worst = 0.0
    for value in values[start:end]:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return float(worst)


def cached_policy_score(
    series: Mapping[str, Mapping[str, Sequence[float]]],
    cache: dict[tuple[str, int, int], tuple[float, int, float, float]],
    policy: str,
    start: int,
    end: int,
) -> tuple[float, int, float, float]:
    key = (policy, start, end)
    if key in cache:
        return cache[key]
    count = end - start
    if count <= 0:
        raise ValueError("policy score window must be non-empty")
    item = series[policy]
    net_mean = (item["net_prefix"][end] - item["net_prefix"][start]) / count
    hit4 = int(item["hit4_prefix"][end] - item["hit4_prefix"][start])
    hit_mean = (item["hit_prefix"][end] - item["hit_prefix"][start]) / count
    score = (float(net_mean), hit4, float(hit_mean), -range_drawdown(item["nets"], start, end))
    cache[key] = score
    return score


def choose_policy_fast(
    series: Mapping[str, Mapping[str, Sequence[float]]],
    cache: dict[tuple[str, int, int], tuple[float, int, float, float]],
    index: int,
    spec: Any,
) -> str:
    start = max(0, index - spec.calibration_window)
    if index - start < spec.min_history:
        return "raw_top5"
    scores = {policy: cached_policy_score(series, cache, policy, start, index) for policy in spec.candidate_policies}
    default_score = scores["raw_top5"]
    best_policy, best_score = max(scores.items(), key=lambda item: item[1])
    if best_policy != "raw_top5" and best_score[0] < default_score[0] + spec.margin:
        return "raw_top5"
    return best_policy


def selector_last60_null_metric(
    series: Mapping[str, Mapping[str, Sequence[float]]],
    spec: Any,
    ratio_fn: RatioFn,
) -> dict[str, float]:
    cache: dict[tuple[str, int, int], tuple[float, int, float, float]] = {}
    length = len(next(iter(series.values()))["nets"])
    nets: list[float] = []
    stakes: list[float] = []
    hit4_plus = 0
    for index in range(length - 60, length):
        policy = choose_policy_fast(series, cache, index, spec)
        nets.append(float(series[policy]["nets"][index]))
        stakes.append(float(series[policy]["stakes"][index]))
        hit4_plus += int(float(series[policy]["hits"][index]) >= 4)
    return {"roi_no_hit5": ratio_fn(sum(nets), sum(stakes)), "hit4_plus_periods": float(hit4_plus)}


def selector_return_roi_series(
    series: Mapping[str, Mapping[str, Sequence[float]]],
    spec: Any,
    ratio_fn: RatioFn,
) -> list[float]:
    cache: dict[tuple[str, int, int], tuple[float, int, float, float]] = {}
    length = len(next(iter(series.values()))["nets"])
    returns: list[float] = []
    for index in range(length):
        policy = choose_policy_fast(series, cache, index, spec)
        returns.append(ratio_fn(float(series[policy]["nets"][index]), float(series[policy]["stakes"][index])))
    return returns
