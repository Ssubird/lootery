"""Stage59 — big-pool optimizer.

This shadow experiment targets the upstream pool hit count. It compares plain
model top-N pools against simple diversity constraints and tests whether
quota selection survives out-of-sample validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

NUMBER_UNIVERSE = tuple(range(1, 81))
ZONES = ((1, 20), (21, 40), (41, 60), (61, 80))
TRAIN_FRACTION = 0.5
ROLLING_WARMUP = 120


@dataclass(frozen=True)
class Stage59Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class Record:
    period: str
    actual: frozenset[int]
    positive: tuple[int, ...]
    anti: tuple[int, ...]


@dataclass(frozen=True)
class Variant:
    name: str
    pool_size: int
    family: str
    build: Callable[[Record], tuple[int, ...]]


def run(config: Stage59Config) -> dict[str, Any]:
    history = _load_history(config.history_path)
    records = _load_records(config.stage39_report_path, history)
    variants = _variants()
    hit_matrix = _hit_matrix(records, variants)
    full = _full_benchmark(records, variants, hit_matrix)
    split = _split_validation(records, variants, hit_matrix)
    rolling = _rolling_selector(records, variants, hit_matrix)
    forward = _forward(config.live_forecast_path, variants, split)
    payload = {
        "stage": "stage59_big_pool_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "history_path": str(config.history_path),
            "stage39_report_path": str(config.stage39_report_path),
            "live_forecast_path": str(config.live_forecast_path),
            "train_fraction": TRAIN_FRACTION,
            "rolling_warmup": ROLLING_WARMUP,
        },
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "full_benchmark": full,
        "split_validation": split,
        "rolling_selector": rolling,
        "forward": forward,
        "verdict": _verdict(split, rolling),
    }
    _write(payload, config.output_dir)
    return payload


def _load_history(path: Path) -> dict[str, frozenset[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["period"]): frozenset(int(n) for n in row["numbers"])
        for row in rows
        if row.get("period") and row.get("numbers")
    }


def _load_records(path: Path, history: Mapping[str, frozenset[int]]) -> list[Record]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[Record] = []
    for decision in payload.get("decisions") or []:
        period = str(decision.get("period"))
        actual = history.get(period)
        top_k = decision.get("top_k") or []
        if not actual or not top_k:
            continue
        positive, anti = _support_order(top_k)
        rows.append(Record(period=period, actual=actual, positive=positive, anti=anti))
    rows.sort(key=lambda row: int(row.period))
    return rows


def _support_order(top_k: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    support = {number: 0.0 for number in NUMBER_UNIVERSE}
    count = {number: 0 for number in NUMBER_UNIVERSE}
    total = max(1, len(top_k))
    for index, entry in enumerate(top_k):
        weight = float(entry.get("score") or entry.get("verifier_score") or 0.0)
        if weight <= 0:
            weight = (total - index) / total
        for number in entry.get("ticket") or []:
            num = int(number)
            support[num] += weight
            count[num] += 1
    positive = tuple(sorted(NUMBER_UNIVERSE, key=lambda n: (-support[n], -count[n], n)))
    anti = tuple(sorted(NUMBER_UNIVERSE, key=lambda n: (support[n], count[n], n)))
    return positive, anti


def _variants() -> list[Variant]:
    variants = [
        Variant("top20", 20, "baseline", lambda row: row.positive[:20]),
        Variant("top30", 30, "baseline", lambda row: row.positive[:30]),
        Variant("top40", 40, "baseline", lambda row: row.positive[:40]),
        Variant("top20_excl_anti20", 20, "negative_exclusion", lambda row: _exclude_anti(row, 20, 5)),
        Variant("top30_excl_anti20", 30, "negative_exclusion", lambda row: _exclude_anti(row, 30, 5)),
        Variant("top40_excl_anti20", 40, "negative_exclusion", lambda row: _exclude_anti(row, 40, 5)),
        Variant("tail20_2each", 20, "tail_quota", lambda row: _tail_quota(row.positive, [2] * 10)),
        Variant("tail30_3each", 30, "tail_quota", lambda row: _tail_quota(row.positive, [3] * 10)),
    ]
    variants.extend(_zone_variants(20, low=2, high=8))
    variants.extend(_zone_variants(30, low=4, high=11))
    variants.extend(_parity_variants(20, odd_low=6, odd_high=14))
    variants.extend(_parity_variants(30, odd_low=10, odd_high=22))
    return variants


def _exclude_anti(row: Record, count: int, per_zone: int) -> tuple[int, ...]:
    blocked = set(_zone_take(row.anti, [per_zone] * len(ZONES)))
    return tuple(number for number in row.positive if number not in blocked)[:count]


def _zone_variants(pool_size: int, *, low: int, high: int) -> list[Variant]:
    out: list[Variant] = []
    for quotas in product(range(low, high + 1), repeat=4):
        if sum(quotas) != pool_size:
            continue
        name = f"zone{pool_size}_{'_'.join(str(q) for q in quotas)}"
        out.append(Variant(name, pool_size, "zone_quota", lambda row, q=quotas: _zone_take(row.positive, q)))
    return out


def _parity_variants(pool_size: int, *, odd_low: int, odd_high: int) -> list[Variant]:
    out: list[Variant] = []
    for odd_count in range(odd_low, odd_high + 1):
        even_count = pool_size - odd_count
        if even_count < 0:
            continue
        name = f"parity{pool_size}_odd{odd_count}"
        out.append(Variant(name, pool_size, "parity_quota", lambda row, o=odd_count, e=even_count: _parity_take(row.positive, o, e)))
    return out


def _zone_take(ranking: Sequence[int], quotas: Sequence[int]) -> tuple[int, ...]:
    values: list[int] = []
    for (low, high), quota in zip(ZONES, quotas):
        zone_values = [number for number in ranking if low <= number <= high]
        values.extend(zone_values[: int(quota)])
    return tuple(values)


def _parity_take(ranking: Sequence[int], odd_count: int, even_count: int) -> tuple[int, ...]:
    odd = [number for number in ranking if number % 2 == 1][:odd_count]
    even = [number for number in ranking if number % 2 == 0][:even_count]
    return tuple(odd + even)


def _tail_quota(ranking: Sequence[int], quotas: Sequence[int]) -> tuple[int, ...]:
    values: list[int] = []
    for tail, quota in enumerate(quotas):
        tail_values = [number for number in ranking if number % 10 == tail]
        values.extend(tail_values[: int(quota)])
    return tuple(values)


def _hit_matrix(records: Sequence[Record], variants: Sequence[Variant]) -> dict[str, list[int]]:
    return {
        variant.name: [_hits(variant.build(record), record.actual) for record in records]
        for variant in variants
    }


def _full_benchmark(
    records: Sequence[Record],
    variants: Sequence[Variant],
    hit_matrix: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    by_size: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        summary = _summary(hit_matrix[variant.name], variant=variant)
        by_size.setdefault(str(variant.pool_size), []).append(summary)
    return {
        size: sorted(rows, key=lambda row: (-row["avg_hits"], -row["ge5"], row["name"]))[:20]
        for size, rows in by_size.items()
    }


def _split_validation(
    records: Sequence[Record],
    variants: Sequence[Variant],
    hit_matrix: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    split_index = int(len(records) * TRAIN_FRACTION)
    test = list(records[split_index:])
    out: dict[str, Any] = {"train_periods": split_index, "test_periods": len(test), "by_pool_size": {}}
    for pool_size in sorted({variant.pool_size for variant in variants}):
        candidates = [variant for variant in variants if variant.pool_size == pool_size]
        best = max(candidates, key=lambda variant: _slice_mean(hit_matrix[variant.name], 0, split_index))
        baseline = _variant_by_name(candidates, f"top{pool_size}")
        out["by_pool_size"][str(pool_size)] = {
            "selected": best.name,
            "selected_family": best.family,
            "train": _summary(hit_matrix[best.name][:split_index], variant=best),
            "test": _summary(hit_matrix[best.name][split_index:], variant=best),
            "baseline_test": _summary(hit_matrix[baseline.name][split_index:], variant=baseline),
            "test_delta_vs_baseline": _delta_from_hits(
                hit_matrix[best.name][split_index:],
                hit_matrix[baseline.name][split_index:],
            ),
        }
    return out


def _rolling_selector(
    records: Sequence[Record],
    variants: Sequence[Variant],
    hit_matrix: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    out: dict[str, Any] = {"warmup": ROLLING_WARMUP, "by_pool_size": {}}
    prefixes = {name: _prefix_sums(hits) for name, hits in hit_matrix.items()}
    for pool_size in sorted({variant.pool_size for variant in variants}):
        candidates = [variant for variant in variants if variant.pool_size == pool_size]
        baseline = _variant_by_name(candidates, f"top{pool_size}")
        selected_hits: list[int] = []
        baseline_hits: list[int] = []
        selected_names: dict[str, int] = {}
        for index in range(ROLLING_WARMUP, len(records)):
            best = max(candidates, key=lambda variant: prefixes[variant.name][index] / index)
            selected_names[best.name] = selected_names.get(best.name, 0) + 1
            selected_hits.append(int(hit_matrix[best.name][index]))
            baseline_hits.append(int(hit_matrix[baseline.name][index]))
        out["by_pool_size"][str(pool_size)] = _selector_summary(selected_hits, baseline_hits, selected_names)
    return out


def _variant_by_name(variants: Sequence[Variant], name: str) -> Variant:
    for variant in variants:
        if variant.name == name:
            return variant
    raise ValueError(f"missing variant: {name}")


def _prefix_sums(hits: Sequence[int]) -> list[int]:
    values = [0]
    total = 0
    for hit in hits:
        total += int(hit)
        values.append(total)
    return values


def _slice_mean(hits: Sequence[int], start: int, end: int) -> float:
    chunk = hits[start:end]
    return mean(chunk) if chunk else 0.0


def _summary(hits: Sequence[int], *, variant: Variant) -> dict[str, Any]:
    return {
        "name": variant.name,
        "family": variant.family,
        "pool_size": variant.pool_size,
        "period_count": len(hits),
        "avg_hits": round(mean(hits), 6) if hits else 0.0,
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits),
        "ge6": sum(hit >= 6 for hit in hits),
        "min": min(hits) if hits else 0,
        "max": max(hits) if hits else 0,
    }


def _delta_from_hits(left_hits: Sequence[int], right_hits: Sequence[int]) -> dict[str, Any]:
    diffs = [int(left) - int(right) for left, right in zip(left_hits, right_hits)]
    return {
        "mean_diff": round(mean(diffs), 6) if diffs else 0.0,
        "left_better": sum(diff > 0 for diff in diffs),
        "equal": sum(diff == 0 for diff in diffs),
        "right_better": sum(diff < 0 for diff in diffs),
    }


def _selector_summary(selected_hits: Sequence[int], baseline_hits: Sequence[int], names: Mapping[str, int]) -> dict[str, Any]:
    diffs = [left - right for left, right in zip(selected_hits, baseline_hits)]
    selected_variant = Variant("rolling_selected", 0, "rolling", lambda row: ())
    baseline_variant = Variant("baseline", 0, "baseline", lambda row: ())
    return {
        "period_count": len(selected_hits),
        "selected": _summary(selected_hits, variant=selected_variant),
        "baseline": _summary(baseline_hits, variant=baseline_variant),
        "delta_vs_baseline": {
            "mean_diff": round(mean(diffs), 6) if diffs else 0.0,
            "left_better": sum(diff > 0 for diff in diffs),
            "equal": sum(diff == 0 for diff in diffs),
            "right_better": sum(diff < 0 for diff in diffs),
        },
        "selected_name_counts": dict(sorted(names.items(), key=lambda item: (-item[1], item[0]))[:10]),
    }


def _hits(pool: Sequence[int], actual: frozenset[int]) -> int:
    return len(set(int(number) for number in pool) & set(actual))


def _forward(path: Path, variants: Sequence[Variant], split: Mapping[str, Any]) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    positive, anti = _support_order(live.get("top_k") or [])
    record = Record(period=str(live.get("period")), actual=frozenset(), positive=positive, anti=anti)
    pools: dict[str, Any] = {}
    for pool_size in ("20", "30", "40"):
        row = split["by_pool_size"][pool_size]
        selected = _variant_by_name(variants, row["selected"])
        baseline = _variant_by_name(variants, f"top{pool_size}")
        pools[pool_size] = {
            "selected_variant": selected.name,
            "selected_pool": list(selected.build(record)),
            "baseline_pool": list(baseline.build(record)),
        }
    return {"target_period": record.period, "pools": pools}


def _verdict(split: Mapping[str, Any], rolling: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"production_allowed": False, "by_pool_size": {}}
    for pool_size in ("20", "30", "40"):
        split_delta = float(split["by_pool_size"][pool_size]["test_delta_vs_baseline"]["mean_diff"])
        rolling_delta = float(rolling["by_pool_size"][pool_size]["delta_vs_baseline"]["mean_diff"])
        status = "candidate_shadow" if split_delta > 0 and rolling_delta > 0 else "not_promoted"
        result["by_pool_size"][pool_size] = {
            "status": status,
            "split_test_delta": split_delta,
            "rolling_delta": rolling_delta,
            "selected_variant": split["by_pool_size"][pool_size]["selected"],
        }
    return result


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage59_big_pool_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage59_big_pool_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage59 — 大池命中优化", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} – {payload['last_period']})", ""]
    lines += ["## Split Validation", "", "| pool | selected | family | train avg | test avg | baseline avg | delta |", "|---|---|---|---:|---:|---:|---:|"]
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        lines.append(
            f"| {pool_size} | {row['selected']} | {row['selected_family']} | "
            f"{row['train']['avg_hits']:.3f} | {row['test']['avg_hits']:.3f} | "
            f"{row['baseline_test']['avg_hits']:.3f} | {row['test_delta_vs_baseline']['mean_diff']:+.3f} |"
        )
    lines += ["", "## Rolling Selector", "", "| pool | selected avg | baseline avg | delta | top selected |", "|---|---:|---:|---:|---|"]
    for pool_size, row in payload["rolling_selector"]["by_pool_size"].items():
        names = ", ".join(f"{name}:{count}" for name, count in row["selected_name_counts"].items())
        lines.append(
            f"| {pool_size} | {row['selected']['avg_hits']:.3f} | {row['baseline']['avg_hits']:.3f} | "
            f"{row['delta_vs_baseline']['mean_diff']:+.3f} | {names} |"
        )
    lines += ["", "## Forward", ""]
    for pool_size, row in payload["forward"]["pools"].items():
        lines.append(f"- pool{pool_size} selected `{row['selected_variant']}`: `{_fmt_pool(row['selected_pool'])}`")
    return "\n".join(lines).rstrip() + "\n"


def _fmt_pool(pool: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in pool)


def _parse_args(argv: Sequence[str] | None = None) -> Stage59Config:
    parser = argparse.ArgumentParser(description="Stage59 big-pool optimizer")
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
        default=ROOT / "reports" / "experiments" / "v93_stage59_big_pool_optimizer_20260526",
    )
    args = parser.parse_args(argv)
    return Stage59Config(
        history_path=args.history,
        stage39_report_path=args.stage39_report,
        live_forecast_path=args.live_forecast,
        output_dir=args.output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage59] split deltas:")
    for pool_size, row in payload["split_validation"]["by_pool_size"].items():
        print(f"  pool{pool_size}: {row['selected']} delta={row['test_delta_vs_baseline']['mean_diff']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
