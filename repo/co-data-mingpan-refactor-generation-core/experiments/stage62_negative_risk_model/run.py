"""Stage62 - rolling target-encoded risk model for negative pools."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v96_stage62_negative_risk_model_20260526"
FEATURE_SMOOTHING_PRIOR = 0.25


@dataclass(frozen=True)
class Stage62Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class Selector:
    name: str
    family: str
    pool_size: int
    build: Callable[[int, stage61.Record, Sequence[stage61.Record], "RiskCache"], tuple[int, ...]]


class RiskCache:
    def __init__(self, records: Sequence[stage61.Record]) -> None:
        self.records = tuple(records)
        self._stats: dict[tuple[int, int | None], tuple[dict[tuple[str, int], list[int]], float]] = {}

    def stats(self, *, index: int, window: int | None) -> tuple[dict[tuple[str, int], list[int]], float]:
        key = (int(index), window)
        if key not in self._stats:
            self._stats[key] = _build_stats(self.records, index=index, window=window)
        return self._stats[key]


def run(config: Stage62Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    selectors = _selectors()
    hit_matrix = _hit_matrix(records, selectors)
    split = _split_validation(hit_matrix, selectors)
    payload = {
        "stage": "stage62_negative_risk_model",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "rolling_feature_risk_model_can_improve_negative_pool_miss_rate",
        "config": _config_payload(config),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "full_benchmark": _full_benchmark(hit_matrix, selectors),
        "split_validation": split,
        "rolling_after_warmup": _rolling_after_warmup(hit_matrix, selectors),
        "pruning_check": _pruning_check(records, selectors, split),
        "forward": _forward(config.live_forecast_path, history_rows, records, selectors, split),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage62Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "feature_smoothing_prior": FEATURE_SMOOTHING_PRIOR,
    }


def _selectors() -> list[Selector]:
    selectors = _fixed_selectors()
    for pool_size in (10, 20):
        for window in (60, 120, None):
            for alpha in (20.0, 50.0, 100.0):
                selectors.append(_risk_selector(pool_size=pool_size, window=window, alpha=alpha))
    return selectors


def _fixed_selectors() -> list[Selector]:
    variants = {variant.name: variant for variant in stage61._variants()}
    names = (
        "anti10_raw",
        "anti10_exclude_last",
        "last10_low_support",
        "recent30_hot10",
        "recent30_cold10",
        "anti20_raw",
        "anti20_exclude_last",
        "last20_low_support",
    )
    return [
        Selector(name=name, family=variants[name].family, pool_size=variants[name].pool_size, build=_fixed_builder(variants[name]))
        for name in names
    ]


def _fixed_builder(variant: stage61.NegativeVariant) -> Callable[[int, stage61.Record, Sequence[stage61.Record], RiskCache], tuple[int, ...]]:
    return lambda index, row, records, cache: variant.build(row)


def _risk_selector(*, pool_size: int, window: int | None, alpha: float) -> Selector:
    window_name = "cum" if window is None else str(window)
    name = f"risk{pool_size}_w{window_name}_a{int(alpha)}"
    return Selector(
        name=name,
        family="target_encoded_risk",
        pool_size=pool_size,
        build=lambda index, row, records, cache, w=window, a=alpha, k=pool_size: _risk_pool(
            row=row,
            index=index,
            cache=cache,
            window=w,
            alpha=a,
            pool_size=k,
        ),
    )


def _build_stats(
    records: Sequence[stage61.Record],
    *,
    index: int,
    window: int | None,
) -> tuple[dict[tuple[str, int], list[int]], float]:
    start = 0 if window is None else max(0, index - window)
    stats: dict[tuple[str, int], list[int]] = {}
    hits = 0
    total = 0
    for row in records[start:index]:
        actual = set(row.actual)
        anti_rank = _anti_rank(row)
        for number in stage61.NUMBER_UNIVERSE:
            label = int(number in actual)
            hits += label
            total += 1
            for feature in _features(row, number, anti_rank):
                bucket = stats.setdefault(feature, [0, 0])
                bucket[0] += label
                bucket[1] += 1
    prior = hits / total if total else FEATURE_SMOOTHING_PRIOR
    return stats, prior


def _risk_pool(
    *,
    row: stage61.Record,
    index: int,
    cache: RiskCache,
    window: int | None,
    alpha: float,
    pool_size: int,
) -> tuple[int, ...]:
    stats, prior = cache.stats(index=index, window=window)
    anti_rank = _anti_rank(row)
    scored = [
        (_risk_score(row, number, stats=stats, prior=prior, alpha=alpha, anti_rank=anti_rank), anti_rank[number], number)
        for number in stage61.NUMBER_UNIVERSE
    ]
    return tuple(number for _, _, number in sorted(scored)[:pool_size])


def _risk_score(
    row: stage61.Record,
    number: int,
    *,
    stats: Mapping[tuple[str, int], Sequence[int]],
    prior: float,
    alpha: float,
    anti_rank: Mapping[int, int],
) -> float:
    risk = 0.0
    for feature in _features(row, number, anti_rank):
        hits, total = stats.get(feature, (0, 0))
        probability = (float(hits) + float(alpha) * float(prior)) / (float(total) + float(alpha))
        risk += math.log(max(probability, 1e-9))
    return risk


def _features(row: stage61.Record, number: int, anti_rank: Mapping[int, int]) -> tuple[tuple[str, int], ...]:
    gap = row.temporal.gap[number]
    return (
        ("anti_decile", anti_rank[number] // 10),
        ("last", int(number in row.temporal.previous_draw)),
        ("recent5", min(int(row.temporal.recent5[number]), 2)),
        ("recent30", min(int(row.temporal.recent30[number]) // 2, 5)),
        ("gap", 0 if gap <= 3 else 1 if gap <= 10 else 2 if gap <= 30 else 3),
    )


def _anti_rank(row: stage61.Record) -> dict[int, int]:
    return {number: index for index, number in enumerate(row.state.anti)}


def _hit_matrix(records: Sequence[stage61.Record], selectors: Sequence[Selector]) -> dict[str, list[int]]:
    cache = RiskCache(records)
    return {
        selector.name: [
            stage61._pool_hits(selector.build(index, row, records, cache), row.actual)
            for index, row in enumerate(records)
        ]
        for selector in selectors
    }


def _full_benchmark(
    hit_matrix: Mapping[str, Sequence[int]],
    selectors: Sequence[Selector],
) -> dict[str, list[dict[str, Any]]]:
    by_size: dict[str, list[dict[str, Any]]] = {}
    for selector in selectors:
        by_size.setdefault(str(selector.pool_size), []).append(_summary(hit_matrix[selector.name], selector))
    return {
        size: sorted(rows, key=lambda row: (-row["zero_rate"], -row["le1_rate"], row["avg_hits"], row["name"]))[:20]
        for size, rows in by_size.items()
    }


def _split_validation(hit_matrix: Mapping[str, Sequence[int]], selectors: Sequence[Selector]) -> dict[str, Any]:
    split_index = int(len(next(iter(hit_matrix.values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split_index, "test_periods": len(next(iter(hit_matrix.values()))) - split_index, "by_pool_size": {}}
    for pool_size in sorted({selector.pool_size for selector in selectors}):
        candidates = [selector for selector in selectors if selector.pool_size == pool_size]
        best = max(candidates, key=lambda selector: _objective(hit_matrix[selector.name][:split_index]))
        baseline = _selector_by_name(candidates, f"anti{pool_size}_raw")
        out["by_pool_size"][str(pool_size)] = {
            "selected": best.name,
            "selected_family": best.family,
            "train": _summary(hit_matrix[best.name][:split_index], best),
            "test": _summary(hit_matrix[best.name][split_index:], best),
            "baseline_test": _summary(hit_matrix[baseline.name][split_index:], baseline),
            "test_delta_vs_baseline": _negative_delta(hit_matrix[best.name][split_index:], hit_matrix[baseline.name][split_index:]),
            "top_test_oracle": _test_oracle_rows(hit_matrix, candidates, split_index),
        }
    return out


def _rolling_after_warmup(hit_matrix: Mapping[str, Sequence[int]], selectors: Sequence[Selector]) -> dict[str, Any]:
    out: dict[str, Any] = {"warmup": 120, "by_pool_size": {}}
    for pool_size in sorted({selector.pool_size for selector in selectors}):
        candidates = [selector for selector in selectors if selector.pool_size == pool_size]
        baseline = _selector_by_name(candidates, f"anti{pool_size}_raw")
        selected_hits: list[int] = []
        baseline_hits: list[int] = []
        names: dict[str, int] = {}
        for index in range(120, len(next(iter(hit_matrix.values())))):
            best = max(candidates, key=lambda selector: _objective(hit_matrix[selector.name][:index]))
            names[best.name] = names.get(best.name, 0) + 1
            selected_hits.append(int(hit_matrix[best.name][index]))
            baseline_hits.append(int(hit_matrix[baseline.name][index]))
        out["by_pool_size"][str(pool_size)] = {
            "selected": _summary(selected_hits, Selector("rolling_selected", "rolling", pool_size, lambda i, r, rs, c: ())),
            "baseline": _summary(baseline_hits, baseline),
            "delta_vs_baseline": _negative_delta(selected_hits, baseline_hits),
            "selected_name_counts": dict(sorted(names.items(), key=lambda item: (-item[1], item[0]))[:10]),
        }
    return out


def _objective(hits: Sequence[int]) -> tuple[float, float, float]:
    if not hits:
        return (0.0, 0.0, 0.0)
    zero_rate = sum(hit == 0 for hit in hits) / len(hits)
    le1_rate = sum(hit <= 1 for hit in hits) / len(hits)
    return (zero_rate, le1_rate, -stage61._mean(hits))


def _selector_by_name(selectors: Sequence[Selector], name: str) -> Selector:
    for selector in selectors:
        if selector.name == name:
            return selector
    raise ValueError(f"missing selector: {name}")


def _summary(hits: Sequence[int], selector: Selector) -> dict[str, Any]:
    return {
        "name": selector.name,
        "family": selector.family,
        "pool_size": selector.pool_size,
        "period_count": len(hits),
        "avg_hits": round(stage61._mean(hits), 6),
        "zero_count": sum(hit == 0 for hit in hits),
        "zero_rate": round(sum(hit == 0 for hit in hits) / len(hits), 6) if hits else 0.0,
        "le1_count": sum(hit <= 1 for hit in hits),
        "le1_rate": round(sum(hit <= 1 for hit in hits) / len(hits), 6) if hits else 0.0,
        "max_hits": max(hits) if hits else 0,
    }


def _negative_delta(left_hits: Sequence[int], right_hits: Sequence[int]) -> dict[str, Any]:
    diffs = [int(right) - int(left) for left, right in zip(left_hits, right_hits)]
    return {
        "mean_hits_reduction": round(stage61._mean(diffs), 6),
        "selected_more_misses": sum(diff > 0 for diff in diffs),
        "equal": sum(diff == 0 for diff in diffs),
        "baseline_more_misses": sum(diff < 0 for diff in diffs),
    }


def _test_oracle_rows(
    hit_matrix: Mapping[str, Sequence[int]],
    selectors: Sequence[Selector],
    split_index: int,
) -> list[dict[str, Any]]:
    rows = [_summary(hit_matrix[selector.name][split_index:], selector) for selector in selectors]
    return sorted(rows, key=lambda row: (-row["zero_rate"], -row["le1_rate"], row["avg_hits"], row["name"]))[:10]


def _pruning_check(
    records: Sequence[stage61.Record],
    selectors: Sequence[Selector],
    split: Mapping[str, Any],
) -> dict[str, Any]:
    cache = RiskCache(records)
    split_index = int(len(records) * TRAIN_FRACTION)
    out: dict[str, Any] = {}
    for pool_size, row in split["by_pool_size"].items():
        selector = _selector_by_name(selectors, row["selected"])
        baseline_hits = _positive_hits(records, selector=None, cache=cache, start=split_index)
        selected_hits = _positive_hits(records, selector=selector, cache=cache, start=split_index)
        out[pool_size] = {
            "selected_negative": selector.name,
            "test_positive_pool_delta": {
                size: stage61._delta(selected_hits[size], baseline_hits[size])
                for size in ("20", "30", "40")
            },
        }
    return out


def _positive_hits(
    records: Sequence[stage61.Record],
    *,
    selector: Selector | None,
    cache: RiskCache,
    start: int,
) -> dict[str, list[int]]:
    rows = {"20": [], "30": [], "40": []}
    for index, record in enumerate(records[start:], start=start):
        blocked = set(selector.build(index, record, records, cache)) if selector else set()
        ranking = stage61.complete_ranking(tuple(number for number in record.state.positive if number not in blocked))
        for size in (20, 30, 40):
            rows[str(size)].append(stage61._pool_hits(ranking[:size], record.actual))
    return rows


def _forward(
    path: Path,
    history_rows: Sequence[stage61.Draw],
    records: Sequence[stage61.Record],
    selectors: Sequence[Selector],
    split: Mapping[str, Any],
) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    temporal = stage61._forward_context(history_rows)
    record = stage61.Record(
        period=str(live.get("period")),
        actual=frozenset(),
        top_k=tuple(live.get("top_k") or []),
        state=stage61._support_state(live.get("top_k") or []),
        temporal=temporal,
    )
    cache = RiskCache(tuple(records) + (record,))
    index = len(records)
    return {
        "target_period": record.period,
        "by_pool_size": {
            pool_size: _forward_row(pool_size, split, selectors, index, record, tuple(records) + (record,), cache)
            for pool_size in ("10", "20")
        },
    }


def _forward_row(
    pool_size: str,
    split: Mapping[str, Any],
    selectors: Sequence[Selector],
    index: int,
    record: stage61.Record,
    records: Sequence[stage61.Record],
    cache: RiskCache,
) -> dict[str, Any]:
    selected = _selector_by_name(selectors, split["by_pool_size"][pool_size]["selected"])
    baseline = _selector_by_name(selectors, f"anti{pool_size}_raw")
    return {
        "selected_variant": selected.name,
        "selected_negative_pool": list(selected.build(index, record, records, cache)),
        "raw_anti_pool": list(baseline.build(index, record, records, cache)),
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = {"production_allowed": False, "by_pool_size": {}}
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        test = row["test"]
        baseline = row["baseline_test"]
        useful = float(test["zero_rate"]) > float(baseline["zero_rate"]) and float(test["avg_hits"]) < float(baseline["avg_hits"])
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
    (output_dir / "stage62_negative_risk_model_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage62_negative_risk_model_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage62 - Negative Risk Model", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})", ""]
    lines += ["## Split Validation", "", "| pool | selected | test zero | baseline zero | test avg | baseline avg |", "|---|---|---:|---:|---:|---:|"]
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        lines.append(
            f"| {pool_size} | {row['selected']} | {row['test']['zero_rate']:.3f} | "
            f"{row['baseline_test']['zero_rate']:.3f} | {row['test']['avg_hits']:.3f} | {row['baseline_test']['avg_hits']:.3f} |"
        )
    lines += ["", "## Test Oracle Top", ""]
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        top = row["top_test_oracle"][0]
        lines.append(f"- neg{pool_size}: `{top['name']}` zero `{top['zero_rate']:.3f}`, avg `{top['avg_hits']:.3f}`")
    lines += ["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"]
    for pool_size, row in payload["forward"]["by_pool_size"].items():
        lines.append(f"- neg{pool_size} `{row['selected_variant']}`: `{_fmt(row['selected_negative_pool'])}`")
    return "\n".join(lines).rstrip() + "\n"


def _fmt(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def _parse_args(argv: Sequence[str] | None = None) -> Stage62Config:
    parser = argparse.ArgumentParser(description="Stage62 negative risk model")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage62Config(
        history_path=args.history,
        stage39_report_path=args.stage39_report,
        live_forecast_path=args.live_forecast,
        output_dir=args.output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage62] split:")
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        print(
            f"  neg{pool_size}: {row['selected']} zero={row['test']['zero_rate']:.3f} "
            f"baseline={row['baseline_test']['zero_rate']:.3f} avg={row['test']['avg_hits']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
