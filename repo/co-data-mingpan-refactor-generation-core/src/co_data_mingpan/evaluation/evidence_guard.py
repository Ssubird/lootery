"""Evidence guards for LotteryGPT rank experiments.

This module intentionally stays model-agnostic.  It consumes historical
``RankingEvent`` rows and answers the questions that matter after many
experiments have already been tried:

* Is a candidate better than the current primary on identical periods?
* Does the edge survive rolling windows and bootstrap resampling?
* How much of ROI depends on the rare hit-5 tail event?
* Do simple placebo transformations destroy the measured edge?

The implementation uses only stdlib + existing project objects so it can run in
small Windows / 3060Ti environments without extra scientific dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import random
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

from co_data_mingpan.constants import BASE_STAKE, KENO8_NUMBERS, XUAN5_PRIZES
from co_data_mingpan.evaluation.common import max_drawdown_from_equity
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.fusion.metrics import hit_count

DEFAULT_CUTS: tuple[int, ...] = (5, 8, 12, 20)


@dataclass(frozen=True)
class EvidenceConfig:
    """Configuration for compact evidence reports."""

    cuts: tuple[int, ...] = DEFAULT_CUTS
    windows: tuple[int, ...] = (60, 120, 240)
    primary: str = "gpt_data"
    bootstrap_rounds: int = 2000
    bootstrap_seed: int = 20260516
    multiplier: int = 5


def sorted_periods(events: Sequence[RankingEvent]) -> tuple[str, ...]:
    return tuple(sorted({event.period for event in events}, key=int))


def recent_events(events: Sequence[RankingEvent], window: int | None) -> tuple[RankingEvent, ...]:
    if not window:
        return tuple(events)
    keep = set(sorted_periods(events)[-int(window) :])
    return tuple(event for event in events if event.period in keep)


def events_by_model_period(events: Sequence[RankingEvent]) -> dict[tuple[str, str], RankingEvent]:
    return {(event.model, event.period): event for event in events}


def common_model_periods(events: Sequence[RankingEvent], models: Sequence[str]) -> tuple[str, ...]:
    by = events_by_model_period(events)
    periods = [period for period in sorted_periods(events) if all((model, period) in by for model in models)]
    return tuple(periods)


def hit_series(events: Sequence[RankingEvent], model: str, cut: int, periods: Sequence[str] | None = None) -> tuple[int, ...]:
    by = events_by_model_period(events)
    scope = tuple(periods) if periods is not None else tuple(period for period in sorted_periods(events) if (model, period) in by)
    return tuple(hit_count(by[(model, period)].ranked[:cut], by[(model, period)].actual) for period in scope)


def paired_deltas(events: Sequence[RankingEvent], model: str, baseline: str, cut: int) -> tuple[int, ...]:
    periods = common_model_periods(events, (model, baseline))
    model_hits = hit_series(events, model, cut, periods)
    base_hits = hit_series(events, baseline, cut, periods)
    return tuple(left - right for left, right in zip(model_hits, base_hits))


def mean_or_zero(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def quantile(values: Sequence[float], q: float) -> float:
    rows = sorted(float(value) for value in values)
    if not rows:
        return 0.0
    if len(rows) == 1:
        return rows[0]
    pos = max(0.0, min(1.0, q)) * (len(rows) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return rows[lo]
    return rows[lo] * (hi - pos) + rows[hi] * (pos - lo)


def metric_block(values: Sequence[int], *, thresholds: Sequence[int] = (1, 2, 3, 4, 5)) -> dict[str, Any]:
    rows = tuple(int(value) for value in values)
    block: dict[str, Any] = {
        "n": len(rows),
        "avg": round(mean_or_zero(rows), 6),
        "std": round(pstdev(rows), 6) if len(rows) > 1 else 0.0,
        "min": min(rows) if rows else 0,
        "max": max(rows) if rows else 0,
    }
    for threshold in thresholds:
        block[f"ge{threshold}"] = round(sum(value >= threshold for value in rows) / len(rows), 6) if rows else 0.0
    return block


def ranking_evidence_summary(
    events: Sequence[RankingEvent],
    *,
    cuts: Sequence[int] = DEFAULT_CUTS,
    primary: str = "gpt_data",
) -> dict[str, Any]:
    """Summarize rank quality and paired lift for all models in ``events``."""
    models = sorted({event.model for event in events})
    result: dict[str, Any] = {"models": {}, "paired_lift_vs_primary": {}}
    for model in models:
        row: dict[str, Any] = {"period_count": len({event.period for event in events if event.model == model})}
        for cut in cuts:
            row[f"top{cut}"] = metric_block(hit_series(events, model, int(cut)))
        result["models"][model] = row
    if primary in models:
        for model in models:
            if model == primary:
                continue
            lift: dict[str, Any] = {}
            for cut in cuts:
                deltas = paired_deltas(events, model, primary, int(cut))
                lift[f"top{cut}"] = {
                    "n": len(deltas),
                    "avg_delta": round(mean_or_zero(deltas), 6),
                    "sum_delta": int(sum(deltas)),
                    "win_rate": round(sum(delta > 0 for delta in deltas) / len(deltas), 6) if deltas else 0.0,
                    "loss_rate": round(sum(delta < 0 for delta in deltas) / len(deltas), 6) if deltas else 0.0,
                }
            result["paired_lift_vs_primary"][model] = lift
    return result


def bootstrap_delta_ci(
    events: Sequence[RankingEvent],
    model: str,
    baseline: str,
    cut: int,
    *,
    rounds: int = 2000,
    seed: int = 20260516,
    block_size: int = 1,
) -> dict[str, Any]:
    """Bootstrap the paired hit delta on identical periods.

    ``block_size`` > 1 samples contiguous chunks of periods and is useful when
    adjacent periods are suspected to be correlated.  The default keeps the
    report simple and deterministic.
    """
    periods = common_model_periods(events, (model, baseline))
    if not periods:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0], "p_gt0": 0.0}
    deltas = paired_deltas(events, model, baseline, cut)
    rng = random.Random(seed)
    samples: list[float] = []
    n = len(deltas)
    size = max(1, int(block_size))
    for _ in range(max(1, int(rounds))):
        picked: list[int] = []
        while len(picked) < n:
            start = rng.randrange(0, n)
            for offset in range(size):
                picked.append(deltas[(start + offset) % n])
                if len(picked) >= n:
                    break
        samples.append(mean_or_zero(picked))
    return {
        "n": n,
        "observed_mean": round(mean_or_zero(deltas), 6),
        "bootstrap_mean": round(mean_or_zero(samples), 6),
        "ci95": [round(quantile(samples, 0.025), 6), round(quantile(samples, 0.975), 6)],
        "p_gt0": round(sum(value > 0 for value in samples) / len(samples), 6),
        "p_lt0": round(sum(value < 0 for value in samples) / len(samples), 6),
    }


def xuan5_single_roi(events: Sequence[RankingEvent], *, multiplier: int = 5, cut: int = 5) -> dict[str, Any]:
    """Evaluate one Xuan5 ticket per event using the first ``cut`` ranks."""
    stake = BASE_STAKE * float(multiplier)
    rows = sorted(events, key=lambda event: int(event.period))
    gross_values: list[float] = []
    net_values: list[float] = []
    hit_values: list[int] = []
    for event in rows:
        hits = hit_count(event.ranked[:cut], event.actual)
        hit_values.append(hits)
        gross = float(XUAN5_PRIZES.get(hits, 0.0)) * float(multiplier)
        gross_values.append(gross)
        net_values.append(gross - stake)
    total_stake = stake * len(rows)
    total_gross = sum(gross_values)
    total_net = sum(net_values)
    gross_without_hit5 = sum(0.0 if hits >= 5 else gross for hits, gross in zip(hit_values, gross_values))
    trim_top1_gross = total_gross - (max(gross_values) if gross_values else 0.0)
    top3_gross_share = sum(sorted(gross_values, reverse=True)[:3]) / total_gross if total_gross > 0 else 0.0
    cumulative = []
    acc = 0.0
    for net in net_values:
        acc += net
        cumulative.append(acc)
    drawdown = max_drawdown_from_equity(cumulative)
    return {
        "period_count": len(rows),
        "stake": round(total_stake, 4),
        "gross_prize": round(total_gross, 4),
        "net_profit": round(total_net, 4),
        "roi": round(total_net / total_stake, 6) if total_stake else 0.0,
        "gross_without_hit5": round(gross_without_hit5, 4),
        "net_without_hit5": round(gross_without_hit5 - total_stake, 4),
        "roi_without_hit5": round((gross_without_hit5 - total_stake) / total_stake, 6) if total_stake else 0.0,
        "net_trim_top1_gross": round(trim_top1_gross - total_stake, 4),
        "roi_trim_top1_gross": round((trim_top1_gross - total_stake) / total_stake, 6) if total_stake else 0.0,
        "max_drawdown": round(drawdown, 4),
        "top3_gross_share": round(top3_gross_share, 6),
        "positive_period_rate": round(sum(net > 0 for net in net_values) / len(net_values), 6) if net_values else 0.0,
        "hit5_count": sum(value == 5 for value in hit_values),
        "hit4_count": sum(value == 4 for value in hit_values),
        "hit3_count": sum(value == 3 for value in hit_values),
        "hit_distribution": {str(hits): hit_values.count(hits) for hits in range(6)},
    }


def roi_summary_by_model(events: Sequence[RankingEvent], *, multiplier: int = 5, models: Sequence[str] | None = None) -> dict[str, Any]:
    keep = set(models) if models else None
    result = {}
    for model in sorted({event.model for event in events}):
        if keep is not None and model not in keep:
            continue
        result[model] = xuan5_single_roi([event for event in events if event.model == model], multiplier=multiplier)
    return result


def deterministic_random_ranking(period: str, *, salt: str = "evidence_guard") -> tuple[int, ...]:
    scored = []
    for number in KENO8_NUMBERS:
        digest = hashlib.sha256(f"{period}:{number}:{salt}".encode("utf-8")).hexdigest()
        scored.append((digest, number))
    return tuple(number for _digest, number in sorted(scored))


def add_random_baseline(events: Sequence[RankingEvent], *, model: str = "random_seeded") -> tuple[RankingEvent, ...]:
    reference: dict[str, RankingEvent] = {}
    for event in sorted(events, key=lambda row: int(row.period)):
        reference.setdefault(event.period, event)
    rows = list(events)
    for period, event in reference.items():
        rows.append(RankingEvent(period, model, deterministic_random_ranking(period), event.actual))
    return tuple(rows)


def placebo_transform(
    events: Sequence[RankingEvent],
    *,
    mode: str,
    seed: int = 20260516,
    preserve_models: Iterable[str] = (),
) -> tuple[RankingEvent, ...]:
    """Build a deterministic placebo dataset.

    Supported modes:
    * ``label_shuffle``: shuffle actual draws across periods.
    * ``time_reverse``: reverse actual draws across the period axis.
    * ``source_rank_shuffle``: shuffle rankings for non-preserved models.
    """
    preserve = set(preserve_models)
    rows = sorted(events, key=lambda event: (int(event.period), event.model))
    periods = sorted_periods(rows)
    actual_by_period: dict[str, frozenset[int]] = {}
    for event in rows:
        actual_by_period.setdefault(event.period, event.actual)

    if mode == "label_shuffle":
        rng = random.Random(seed)
        shuffled = list(periods)
        rng.shuffle(shuffled)
        actual_map = {period: actual_by_period[other] for period, other in zip(periods, shuffled)}
        return tuple(RankingEvent(event.period, event.model, event.ranked, actual_map[event.period]) for event in rows)

    if mode == "time_reverse":
        reversed_periods = list(reversed(periods))
        actual_map = {period: actual_by_period[other] for period, other in zip(periods, reversed_periods)}
        return tuple(RankingEvent(event.period, event.model, event.ranked, actual_map[event.period]) for event in rows)

    if mode == "source_rank_shuffle":
        result = []
        for event in rows:
            if event.model in preserve:
                result.append(event)
            else:
                result.append(RankingEvent(event.period, event.model, deterministic_random_ranking(event.period, salt=f"{mode}:{event.model}:{seed}"), event.actual))
        return tuple(result)

    raise ValueError(f"unknown placebo mode: {mode}")


def evidence_report(
    events: Sequence[RankingEvent],
    *,
    config: EvidenceConfig = EvidenceConfig(),
    models: Sequence[str] | None = None,
    placebo_modes: Sequence[str] = ("label_shuffle", "time_reverse", "source_rank_shuffle"),
) -> dict[str, Any]:
    scoped = tuple(event for event in events if models is None or event.model in set(models))
    scoped = add_random_baseline(scoped)
    result: dict[str, Any] = {"windows": {}, "bootstrap": {}, "roi": {}, "placebo": {}}
    for window in config.windows:
        rows = recent_events(scoped, window)
        result["windows"][f"last{window}"] = ranking_evidence_summary(rows, cuts=config.cuts, primary=config.primary)
        result["roi"][f"last{window}"] = roi_summary_by_model(rows, multiplier=config.multiplier, models=models)
        for model in sorted({event.model for event in rows if event.model not in {config.primary, "random_seeded"}}):
            for cut in config.cuts:
                key = f"last{window}:{model}:top{cut}"
                result["bootstrap"][key] = bootstrap_delta_ci(
                    rows,
                    model,
                    config.primary,
                    int(cut),
                    rounds=config.bootstrap_rounds,
                    seed=config.bootstrap_seed + int(window) + int(cut),
                )
    for mode in placebo_modes:
        placebo = placebo_transform(scoped, mode=mode, seed=config.bootstrap_seed, preserve_models=(config.primary,))
        result["placebo"][mode] = ranking_evidence_summary(recent_events(placebo, max(config.windows)), cuts=config.cuts, primary=config.primary)
    result["config"] = {
        "cuts": list(config.cuts),
        "windows": list(config.windows),
        "primary": config.primary,
        "bootstrap_rounds": config.bootstrap_rounds,
        "multiplier": config.multiplier,
    }
    return result


def robust_rank_score(summary_row: Mapping[str, Any]) -> float:
    return (
        0.12 * float(summary_row.get("top5", {}).get("avg", 0.0))
        + 0.18 * float(summary_row.get("top8", {}).get("avg", 0.0))
        + 0.30 * float(summary_row.get("top12", {}).get("avg", 0.0))
        + 0.40 * float(summary_row.get("top20", {}).get("avg", 0.0))
    )


def score_table(report: Mapping[str, Any], *, window: str = "last240") -> list[dict[str, Any]]:
    models = report.get("windows", {}).get(window, {}).get("models", {})
    rows = []
    for model, metrics in models.items():
        rows.append(
            {
                "model": model,
                "robust_score": round(robust_rank_score(metrics), 6),
                "top5": metrics.get("top5", {}).get("avg", 0.0),
                "top8": metrics.get("top8", {}).get("avg", 0.0),
                "top12": metrics.get("top12", {}).get("avg", 0.0),
                "top20": metrics.get("top20", {}).get("avg", 0.0),
            }
        )
    return sorted(rows, key=lambda row: (row["robust_score"], row["top20"], row["top12"]), reverse=True)
