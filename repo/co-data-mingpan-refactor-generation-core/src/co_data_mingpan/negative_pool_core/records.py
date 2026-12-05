"""Stage61 - optimize the negative pool before using it downstream.

The target is not ROI.  It asks a narrower question first: can the first
negative-pool numbers avoid the actual draw more often than the raw anti pool?
Temporal features use only draws strictly before the predicted period.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core.common import (
    NUMBER_UNIVERSE,
    SupportState,
    complete_ranking,
    delta as _delta,
    mean_value as _mean,
    pool_hits as _pool_hits,
    support_state as _support_state,
)

DRAW_SIZE = 20
TRAIN_FRACTION = 0.5
ROLLING_WARMUP = 120
GAP_CAP = 60
SCORE_WEIGHTS = (-1.0, -0.5, 0.0, 0.5, 1.0)
SMALL_WEIGHTS = (-0.5, 0.0, 0.5)


@dataclass(frozen=True)
class Stage61Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class Draw:
    period: str
    numbers: frozenset[int]


@dataclass(frozen=True)
class TemporalContext:
    previous_draw: frozenset[int]
    recent5: Mapping[int, int]
    recent30: Mapping[int, int]
    gap: Mapping[int, int]


@dataclass(frozen=True)
class Record:
    period: str
    actual: frozenset[int]
    top_k: tuple[Mapping[str, Any], ...]
    state: SupportState
    temporal: TemporalContext


@dataclass(frozen=True)
class NegativeVariant:
    name: str
    family: str
    pool_size: int
    build: Callable[[Record], tuple[int, ...]]


def run(config: Stage61Config) -> dict[str, Any]:
    history_rows = _load_history_rows(config.history_path)
    records = _load_records(config.stage39_report_path, history_rows)
    variants = _variants()
    hit_matrix = _hit_matrix(records, variants)
    split = _split_validation(hit_matrix, variants)
    rolling = _rolling_selector(hit_matrix, variants)
    payload = {
        "stage": "stage61_negative_pool_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "optimize_negative_pool_miss_rate_before_pruning",
        "config": _config_payload(config),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "theoretical_random": {str(size): _random_theory(size) for size in (10, 20)},
        "full_benchmark": _full_benchmark(hit_matrix, variants),
        "split_validation": split,
        "rolling_selector": rolling,
        "pruning_check": _pruning_check(records, variants, split),
        "forward": _forward(config.live_forecast_path, history_rows, variants, split),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage61Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "rolling_warmup": ROLLING_WARMUP,
        "gap_cap": GAP_CAP,
    }


def _load_history_rows(path: Path) -> list[Draw]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    draws = [
        Draw(period=str(row["period"]), numbers=frozenset(int(number) for number in row["numbers"]))
        for row in rows
        if row.get("period") and row.get("numbers")
    ]
    return sorted(draws, key=lambda row: int(row.period))


def _load_records(path: Path, history_rows: Sequence[Draw]) -> list[Record]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual_by_period = {row.period: row.numbers for row in history_rows}
    records: list[Record] = []
    for decision in payload.get("decisions") or []:
        period = str(decision.get("period"))
        actual = actual_by_period.get(period)
        top_k = tuple(decision.get("top_k") or [])
        if not actual or not top_k:
            continue
        records.append(
            Record(
                period=period,
                actual=actual,
                top_k=top_k,
                state=_support_state(top_k),
                temporal=_temporal_context(period, history_rows),
            )
        )
    return sorted(records, key=lambda row: int(row.period))


def _temporal_context(period: str, history_rows: Sequence[Draw]) -> TemporalContext:
    index_by_period = {row.period: index for index, row in enumerate(history_rows)}
    if period not in index_by_period:
        raise ValueError(f"period missing from history: {period}")
    index = index_by_period[period]
    previous = history_rows[index - 1].numbers if index > 0 else frozenset()
    return TemporalContext(
        previous_draw=previous,
        recent5=_recent_counts(history_rows, end=index, window=5),
        recent30=_recent_counts(history_rows, end=index, window=30),
        gap=_gaps(history_rows, end=index),
    )


def _recent_counts(history_rows: Sequence[Draw], *, end: int, window: int) -> dict[int, int]:
    counts = {number: 0 for number in NUMBER_UNIVERSE}
    for draw in history_rows[max(0, end - window) : end]:
        for number in draw.numbers:
            counts[number] += 1
    return counts


def _gaps(history_rows: Sequence[Draw], *, end: int) -> dict[int, int]:
    gaps = {number: GAP_CAP for number in NUMBER_UNIVERSE}
    for distance, draw in enumerate(reversed(history_rows[:end]), start=1):
        for number in draw.numbers:
            if gaps[number] == GAP_CAP:
                gaps[number] = min(distance, GAP_CAP)
        if all(value != GAP_CAP for value in gaps.values()):
            break
    return gaps


def _variants() -> list[NegativeVariant]:
    variants = _fixed_variants()
    for pool_size in (10, 20):
        for last_w in SCORE_WEIGHTS:
            for recent5_w in SMALL_WEIGHTS:
                for recent30_w in SMALL_WEIGHTS:
                    for gap_w in SMALL_WEIGHTS:
                        weights = (last_w, recent5_w, recent30_w, gap_w)
                        variants.append(_scored_variant(pool_size=pool_size, weights=weights))
    return variants


def _fixed_variants() -> list[NegativeVariant]:
    return [
        NegativeVariant("anti10_raw", "model_anti", 10, lambda row: row.state.anti[:10]),
        NegativeVariant("anti20_raw", "model_anti", 20, lambda row: row.state.anti[:20]),
        NegativeVariant("anti10_exclude_last", "last_draw_filter", 10, lambda row: _exclude_last(row, 10)),
        NegativeVariant("anti20_exclude_last", "last_draw_filter", 20, lambda row: _exclude_last(row, 20)),
        NegativeVariant("last10_low_support", "last_draw_only", 10, lambda row: _last_only(row, 10)),
        NegativeVariant("last20_low_support", "last_draw_only", 20, lambda row: _last_only(row, 20)),
        NegativeVariant("recent30_cold10", "recent_frequency", 10, lambda row: _recent_order(row, 10, reverse=False)),
        NegativeVariant("recent30_hot10", "recent_frequency", 10, lambda row: _recent_order(row, 10, reverse=True)),
    ]


def _scored_variant(*, pool_size: int, weights: tuple[float, float, float, float]) -> NegativeVariant:
    last_w, recent5_w, recent30_w, gap_w = weights
    name = f"score{pool_size}_l{_w(last_w)}_r5{_w(recent5_w)}_r30{_w(recent30_w)}_g{_w(gap_w)}"
    return NegativeVariant(name, "weighted_temporal", pool_size, lambda row, w=weights, s=pool_size: _score_pool(row, s, w))


def _w(value: float) -> str:
    return str(value).replace("-", "m").replace(".", "p")


def _exclude_last(row: Record, pool_size: int) -> tuple[int, ...]:
    previous = set(row.temporal.previous_draw)
    return tuple(number for number in row.state.anti if number not in previous)[:pool_size]


def _last_only(row: Record, pool_size: int) -> tuple[int, ...]:
    previous = set(row.temporal.previous_draw)
    chosen = [number for number in row.state.anti if number in previous]
    tail = [number for number in row.state.anti if number not in previous]
    return tuple((chosen + tail)[:pool_size])


def _recent_order(row: Record, pool_size: int, *, reverse: bool) -> tuple[int, ...]:
    return tuple(sorted(NUMBER_UNIVERSE, key=lambda n: _recent_key(row, n, reverse=reverse)))[:pool_size]


def _recent_key(row: Record, number: int, *, reverse: bool) -> tuple[float, float, int]:
    frequency = float(row.temporal.recent30[number])
    score = -frequency if reverse else frequency
    return (score, row.state.support[number], number)


def _score_pool(row: Record, pool_size: int, weights: tuple[float, float, float, float]) -> tuple[int, ...]:
    support_max = max(max(row.state.support.values()), 1.0)
    scored = [
        (number, _negative_score(row, number, support_max=support_max, weights=weights))
        for number in NUMBER_UNIVERSE
    ]
    return tuple(number for number, _ in sorted(scored, key=lambda item: (-item[1], item[0]))[:pool_size])


def _negative_score(
    row: Record,
    number: int,
    *,
    support_max: float,
    weights: tuple[float, float, float, float],
) -> float:
    last_w, recent5_w, recent30_w, gap_w = weights
    model_low = 1.0 - (float(row.state.support[number]) / support_max)
    last = 1.0 if number in row.temporal.previous_draw else 0.0
    recent5 = float(row.temporal.recent5[number]) / 5.0
    recent30 = float(row.temporal.recent30[number]) / 30.0
    gap = min(float(row.temporal.gap[number]), float(GAP_CAP)) / float(GAP_CAP)
    return model_low + last_w * last + recent5_w * recent5 + recent30_w * recent30 + gap_w * gap


def _hit_matrix(records: Sequence[Record], variants: Sequence[NegativeVariant]) -> dict[str, list[int]]:
    return {
        variant.name: [_pool_hits(variant.build(record), record.actual) for record in records]
        for variant in variants
    }


def _full_benchmark(
    hit_matrix: Mapping[str, Sequence[int]],
    variants: Sequence[NegativeVariant],
) -> dict[str, list[dict[str, Any]]]:
    by_size: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        by_size.setdefault(str(variant.pool_size), []).append(_miss_summary(hit_matrix[variant.name], variant=variant))
    return {
        size: sorted(rows, key=lambda row: (-row["zero_rate"], row["avg_hits"], row["name"]))[:25]
        for size, rows in by_size.items()
    }


def _split_validation(
    hit_matrix: Mapping[str, Sequence[int]],
    variants: Sequence[NegativeVariant],
) -> dict[str, Any]:
    split_index = int(len(next(iter(hit_matrix.values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split_index, "test_periods": len(next(iter(hit_matrix.values()))) - split_index, "by_pool_size": {}}
    for pool_size in sorted({variant.pool_size for variant in variants}):
        candidates = [variant for variant in variants if variant.pool_size == pool_size]
        best = max(candidates, key=lambda variant: _objective(hit_matrix[variant.name][:split_index]))
        baseline = _variant_by_name(candidates, f"anti{pool_size}_raw")
        out["by_pool_size"][str(pool_size)] = {
            "selected": best.name,
            "selected_family": best.family,
            "train": _miss_summary(hit_matrix[best.name][:split_index], variant=best),
            "test": _miss_summary(hit_matrix[best.name][split_index:], variant=best),
            "baseline_test": _miss_summary(hit_matrix[baseline.name][split_index:], variant=baseline),
            "test_delta_vs_baseline": _negative_delta(hit_matrix[best.name][split_index:], hit_matrix[baseline.name][split_index:]),
        }
    return out


def _rolling_selector(
    hit_matrix: Mapping[str, Sequence[int]],
    variants: Sequence[NegativeVariant],
) -> dict[str, Any]:
    out: dict[str, Any] = {"warmup": ROLLING_WARMUP, "by_pool_size": {}}
    for pool_size in sorted({variant.pool_size for variant in variants}):
        candidates = [variant for variant in variants if variant.pool_size == pool_size]
        selected_hits: list[int] = []
        baseline_hits: list[int] = []
        selected_names: dict[str, int] = {}
        baseline = _variant_by_name(candidates, f"anti{pool_size}_raw")
        for index in range(ROLLING_WARMUP, len(next(iter(hit_matrix.values())))):
            best = max(candidates, key=lambda variant: _objective(hit_matrix[variant.name][:index]))
            selected_names[best.name] = selected_names.get(best.name, 0) + 1
            selected_hits.append(int(hit_matrix[best.name][index]))
            baseline_hits.append(int(hit_matrix[baseline.name][index]))
        out["by_pool_size"][str(pool_size)] = _rolling_summary(selected_hits, baseline_hits, selected_names)
    return out


def _objective(hits: Sequence[int]) -> tuple[float, float, float]:
    if not hits:
        return (0.0, 0.0, 0.0)
    zero_rate = sum(hit == 0 for hit in hits) / len(hits)
    le1_rate = sum(hit <= 1 for hit in hits) / len(hits)
    return (zero_rate, le1_rate, -_mean(hits))


def _variant_by_name(variants: Sequence[NegativeVariant], name: str) -> NegativeVariant:
    for variant in variants:
        if variant.name == name:
            return variant
    raise ValueError(f"missing variant: {name}")


def _miss_summary(hits: Sequence[int], *, variant: NegativeVariant) -> dict[str, Any]:
    exact = {str(value): hits.count(value) for value in sorted(set(hits))}
    return {
        "name": variant.name,
        "family": variant.family,
        "pool_size": variant.pool_size,
        "period_count": len(hits),
        "avg_hits": round(_mean(hits), 6),
        "zero_count": sum(hit == 0 for hit in hits),
        "zero_rate": round(sum(hit == 0 for hit in hits) / len(hits), 6) if hits else 0.0,
        "le1_count": sum(hit <= 1 for hit in hits),
        "le1_rate": round(sum(hit <= 1 for hit in hits) / len(hits), 6) if hits else 0.0,
        "max_hits": max(hits) if hits else 0,
        "exact": exact,
    }


def _negative_delta(left_hits: Sequence[int], right_hits: Sequence[int]) -> dict[str, Any]:
    base = _delta(right_hits, left_hits)
    return {
        "mean_hits_reduction": base["mean_diff"],
        "selected_more_misses": base["left_better"],
        "equal": base["equal"],
        "baseline_more_misses": base["right_better"],
    }


def _rolling_summary(selected_hits: Sequence[int], baseline_hits: Sequence[int], names: Mapping[str, int]) -> dict[str, Any]:
    selected = NegativeVariant("rolling_selected", "rolling", 0, lambda row: ())
    baseline = NegativeVariant("baseline_anti", "baseline", 0, lambda row: ())
    return {
        "selected": _miss_summary(selected_hits, variant=selected),
        "baseline": _miss_summary(baseline_hits, variant=baseline),
        "delta_vs_baseline": _negative_delta(selected_hits, baseline_hits),
        "selected_name_counts": dict(sorted(names.items(), key=lambda item: (-item[1], item[0]))[:10]),
    }


def _pruning_check(
    records: Sequence[Record],
    variants: Sequence[NegativeVariant],
    split: Mapping[str, Any],
) -> dict[str, Any]:
    split_index = int(len(records) * TRAIN_FRACTION)
    out: dict[str, Any] = {}
    for pool_size in ("10", "20"):
        variant = _variant_by_name(variants, split["by_pool_size"][pool_size]["selected"])
        baseline_hits = _positive_hits(records[split_index:], negative_builder=lambda row: ())
        selected_hits = _positive_hits(records[split_index:], negative_builder=variant.build)
        out[pool_size] = {
            "selected_negative": variant.name,
            "test_positive_pool_delta": {
                size: _delta(selected_hits[size], baseline_hits[size])
                for size in ("20", "30", "40")
            },
        }
    return out


def _positive_hits(
    records: Sequence[Record],
    *,
    negative_builder: Callable[[Record], Sequence[int]],
) -> dict[str, list[int]]:
    rows = {"20": [], "30": [], "40": []}
    for record in records:
        blocked = set(negative_builder(record))
        ranking = complete_ranking(tuple(number for number in record.state.positive if number not in blocked))
        for size in (20, 30, 40):
            rows[str(size)].append(_pool_hits(ranking[:size], record.actual))
    return rows


def _forward(
    path: Path,
    history_rows: Sequence[Draw],
    variants: Sequence[NegativeVariant],
    split: Mapping[str, Any],
) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    period = str(live.get("period"))
    state = _support_state(live.get("top_k") or [])
    record = Record(period=period, actual=frozenset(), top_k=tuple(live.get("top_k") or []), state=state, temporal=_forward_context(history_rows))
    by_size: dict[str, Any] = {}
    for pool_size in ("10", "20"):
        variant = _variant_by_name(variants, split["by_pool_size"][pool_size]["selected"])
        raw = _variant_by_name(variants, f"anti{pool_size}_raw")
        by_size[pool_size] = {
            "selected_variant": variant.name,
            "selected_negative_pool": list(variant.build(record)),
            "raw_anti_pool": list(raw.build(record)),
        }
    return {"target_period": period, "by_pool_size": by_size}


def _forward_context(history_rows: Sequence[Draw]) -> TemporalContext:
    return TemporalContext(
        previous_draw=history_rows[-1].numbers,
        recent5=_recent_counts(history_rows, end=len(history_rows), window=5),
        recent30=_recent_counts(history_rows, end=len(history_rows), window=30),
        gap=_gaps(history_rows, end=len(history_rows)),
    )


def _random_theory(pool_size: int) -> dict[str, Any]:
    zero = math.comb(len(NUMBER_UNIVERSE) - pool_size, DRAW_SIZE) / math.comb(len(NUMBER_UNIVERSE), DRAW_SIZE)
    return {"pool_size": pool_size, "zero_rate": round(zero, 6), "expected_hits": round(pool_size * DRAW_SIZE / len(NUMBER_UNIVERSE), 6)}


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = {"production_allowed": False, "by_pool_size": {}}
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        test = row["test"]
        baseline = row["baseline_test"]
        useful = float(test["zero_rate"]) > float(baseline["zero_rate"]) and float(test["avg_hits"]) <= float(baseline["avg_hits"])
        result["by_pool_size"][pool_size] = {
            "status": "candidate_shadow" if useful else "not_promoted",
            "selected_variant": row["selected"],
            "test_zero_rate": test["zero_rate"],
            "baseline_zero_rate": baseline["zero_rate"],
            "avg_hits": test["avg_hits"],
            "baseline_avg_hits": baseline["avg_hits"],
        }
    return result


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage61_negative_pool_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage61_negative_pool_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage61 - Negative Pool Optimizer", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})", ""]
    lines += ["## Split Validation", "", "| pool | selected | test zero | baseline zero | test avg hits | baseline avg |", "|---|---|---:|---:|---:|---:|"]
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        lines.append(
            f"| {pool_size} | {row['selected']} | {row['test']['zero_rate']:.3f} | "
            f"{row['baseline_test']['zero_rate']:.3f} | {row['test']['avg_hits']:.3f} | {row['baseline_test']['avg_hits']:.3f} |"
        )
    lines += ["", "## Pruning Check", ""]
    for pool_size, row in payload["pruning_check"].items():
        parts = ", ".join(
            f"pool{size} {delta['mean_diff']:+.3f}"
            for size, delta in row["test_positive_pool_delta"].items()
        )
        lines.append(f"- neg{pool_size} `{row['selected_negative']}`: {parts}")
    lines += ["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"]
    for pool_size, row in payload["forward"]["by_pool_size"].items():
        lines.append(f"- neg{pool_size} `{row['selected_variant']}`: `{_fmt(row['selected_negative_pool'])}`")
    return "\n".join(lines).rstrip() + "\n"


def _fmt(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def _parse_args(argv: Sequence[str] | None = None) -> Stage61Config:
    parser = argparse.ArgumentParser(description="Stage61 negative-pool optimizer")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument(
        "--live-forecast",
        type=Path,
        default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v95_stage61_negative_pool_optimizer_20260526",
    )
    args = parser.parse_args(argv)
    return Stage61Config(
        history_path=args.history,
        stage39_report_path=args.stage39_report,
        live_forecast_path=args.live_forecast,
        output_dir=args.output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage61] split:")
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        print(
            f"  neg{pool_size}: {row['selected']} zero={row['test']['zero_rate']:.3f} "
            f"baseline={row['baseline_test']['zero_rate']:.3f} avg={row['test']['avg_hits']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
