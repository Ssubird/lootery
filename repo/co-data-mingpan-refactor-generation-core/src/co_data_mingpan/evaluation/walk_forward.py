"""Walk-forward evaluation for ranked number sources and generated tickets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Any, Callable, Mapping, Sequence

from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.fusion.metrics import hit_count, hit_metric
from co_data_mingpan.sources.models import NumberSource

DEFAULT_CUTS: tuple[int, ...] = (8, 10, 12, 15, 20)


@dataclass(frozen=True)
class RankingEvent:
    period: str
    model: str
    ranked: tuple[int, ...]
    actual: frozenset[int]


@dataclass(frozen=True)
class TicketEvent:
    period: str
    model: str
    ticket: tuple[int, ...]
    actual: frozenset[int]
    ticket_index: int = 0


def evaluate_ranking(ranked: Sequence[int], actual: frozenset[int], cuts: Sequence[int] = DEFAULT_CUTS) -> dict[str, int]:
    return {f"top{cut}": hit_count(ranked[:cut], actual) for cut in cuts}


def evaluate_ticket(ticket: Sequence[int], actual: frozenset[int]) -> int:
    return hit_count(ticket, actual)


def ranking_summary(events: Sequence[RankingEvent], cuts: Sequence[int] = DEFAULT_CUTS) -> dict[str, Any]:
    by_model: dict[str, list[RankingEvent]] = defaultdict(list)
    for event in events:
        by_model[event.model].append(event)
    result: dict[str, Any] = {}
    for model, rows in sorted(by_model.items()):
        model_result: dict[str, Any] = {"period_count": len(rows)}
        for cut in cuts:
            hits = [hit_count(row.ranked[:cut], row.actual) for row in rows]
            metric = hit_metric(hits)
            metric["std"] = round(pstdev(hits), 4) if len(hits) > 1 else 0.0
            model_result[f"top{cut}"] = metric
        result[model] = model_result
    return result


def ticket_summary(events: Sequence[TicketEvent]) -> dict[str, Any]:
    by_model_period: dict[str, dict[str, list[TicketEvent]]] = defaultdict(lambda: defaultdict(list))
    for event in events:
        by_model_period[event.model][event.period].append(event)

    result: dict[str, Any] = {}
    for model, period_rows in sorted(by_model_period.items()):
        best_hits = []
        avg_hits = []
        zero_portfolios = 0
        for period, rows in sorted(period_rows.items(), key=lambda item: int(item[0])):
            hits = [hit_count(row.ticket, row.actual) for row in rows]
            if not hits:
                continue
            best_hits.append(max(hits))
            avg_hits.append(mean(hits))
            zero_portfolios += int(max(hits) == 0)
        result[model] = {
            "period_count": len(period_rows),
            "best_ticket": hit_metric(best_hits),
            "avg_ticket_hit": round(mean(avg_hits), 4) if avg_hits else 0.0,
            "zero_best_portfolios": zero_portfolios,
        }
    return result


def events_from_sources(sources: Sequence[NumberSource]) -> list[RankingEvent]:
    events = []
    for source in sources:
        if not source.actual_numbers:
            continue
        events.append(
            RankingEvent(
                period=source.period,
                model=source.name,
                ranked=source.ranked_numbers,
                actual=source.actual_numbers,
            )
        )
    return events


def recent_events(events: Sequence[RankingEvent], window: int | None) -> list[RankingEvent]:
    if not window:
        return list(events)
    periods = sorted({event.period for event in events}, key=int)[-window:]
    keep = set(periods)
    return [event for event in events if event.period in keep]


def walk_forward_rankers(
    draws: Sequence[Draw],
    rankers: Mapping[str, Callable[[Sequence[Draw], str], Sequence[int]]],
    min_train_periods: int = 24,
) -> list[RankingEvent]:
    """Evaluate arbitrary ranker callables without future leakage."""
    ordered = sorted(draws, key=lambda draw: int(draw.period))
    if len(ordered) <= min_train_periods:
        return []
    events: list[RankingEvent] = []
    for index in range(max(1, min_train_periods), len(ordered)):
        train = ordered[:index]
        target = ordered[index]
        for name, ranker in sorted(rankers.items()):
            ranked = tuple(int(value) for value in ranker(train, target.period))
            events.append(RankingEvent(target.period, name, ranked, target.numbers))
    return events


def pairwise_lift(
    events: Sequence[RankingEvent],
    model: str,
    baseline: str,
    cut: int = 12,
) -> dict[str, Any]:
    """Compare two models on identical periods."""
    by_model_period = {(event.model, event.period): event for event in events}
    periods = sorted(
        {
            period
            for name, period in by_model_period
            if name == model and (baseline, period) in by_model_period
        },
        key=int,
    )
    deltas = []
    for period in periods:
        left = hit_count(by_model_period[(model, period)].ranked[:cut], by_model_period[(model, period)].actual)
        right = hit_count(by_model_period[(baseline, period)].ranked[:cut], by_model_period[(baseline, period)].actual)
        deltas.append(left - right)
    if not deltas:
        return {"n": 0, "avg_delta": 0.0, "win_rate": 0.0, "loss_rate": 0.0}
    return {
        "n": len(deltas),
        "avg_delta": round(mean(deltas), 4),
        "sum_delta": sum(deltas),
        "win_rate": round(sum(delta > 0 for delta in deltas) / len(deltas), 4),
        "loss_rate": round(sum(delta < 0 for delta in deltas) / len(deltas), 4),
        "tie_rate": round(sum(delta == 0 for delta in deltas) / len(deltas), 4),
    }


def ranking_report(
    events: Sequence[RankingEvent],
    cuts: Sequence[int] = DEFAULT_CUTS,
    window: int | None = None,
    baseline_name: str | None = "baseline_random_seeded",
) -> dict[str, Any]:
    scoped = recent_events(events, window)
    summary = ranking_summary(scoped, cuts)
    lifts: dict[str, Any] = {}
    if baseline_name:
        model_names = sorted({event.model for event in scoped if event.model != baseline_name})
        for model in model_names:
            for cut in cuts:
                lifts[f"{model}_vs_{baseline_name}_top{cut}"] = pairwise_lift(scoped, model, baseline_name, cut)
    periods = sorted({event.period for event in scoped}, key=int)
    return {
        "window": window,
        "period_count": len(periods),
        "first_period": periods[0] if periods else None,
        "last_period": periods[-1] if periods else None,
        "cuts": list(cuts),
        "summary": summary,
        "pairwise_lift": lifts,
    }


def markdown_ranking_report(report: Mapping[str, Any], max_models: int = 40) -> str:
    lines = ["# Stage0 Walk-forward Baseline Report", ""]
    lines.append(f"period_count: {report.get('period_count')}")
    lines.append(f"period_range: {report.get('first_period')} -> {report.get('last_period')}")
    lines.append("")
    lines.append("| model | top8 avg | top12 avg | top20 avg | top12 ge4 | top20 ge5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    rows = []
    for model, metrics in (report.get("summary") or {}).items():
        def cell(path: str, default: object = 0) -> object:
            key, sub = path.split(".")
            return metrics.get(key, {}).get(sub, default)
        rows.append((
            model,
            cell("top8.avg"),
            cell("top12.avg"),
            cell("top20.avg"),
            cell("top12.ge4"),
            cell("top20.ge5"),
        ))
    # Sort by top12 then top20 average.  Missing values are treated as zero.
    rows.sort(key=lambda row: (float(row[2] or 0), float(row[3] or 0)), reverse=True)
    for model, top8, top12, top20, top12_ge4, top20_ge5 in rows[:max_models]:
        lines.append(f"| {model} | {top8} | {top12} | {top20} | {top12_ge4} | {top20_ge5} |")
    lines.append("")
    return "\n".join(lines)
