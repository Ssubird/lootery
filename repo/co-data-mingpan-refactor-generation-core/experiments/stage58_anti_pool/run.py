"""Stage58A — complete anti-pool experiment.

The experiment tests a separate "号池1" idea: build a pool from numbers that
the current model supports least, with zone balancing, then compare it against
positive model pools and deterministic random balanced pools.

This is a shadow experiment only. It does not modify production decisions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

NUMBER_UNIVERSE = tuple(range(1, 81))
ZONES = ((1, 20), (21, 40), (41, 60), (61, 80))
BOOTSTRAP_REPLICATES = 5000


@dataclass(frozen=True)
class Stage58Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    archive_root: Path
    output_dir: Path
    recent_archive_limit: int = 10


@dataclass(frozen=True)
class DecisionRecord:
    period: str
    actual: frozenset[int]
    top_k: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class SupportRanking:
    positive: tuple[int, ...]
    anti: tuple[int, ...]
    support: Mapping[int, float]
    count: Mapping[int, int]
    zero_score_tickets: int


PoolBuilder = Callable[[SupportRanking, str], tuple[int, ...]]


def run(config: Stage58Config) -> dict[str, Any]:
    history = _load_history(config.history_path)
    stage39_records = _load_stage39_records(config.stage39_report_path, history)
    archive_records = _load_archive_records(config.archive_root, history, config.recent_archive_limit)
    variants = _variant_builders()
    historical = _evaluate_dataset("stage39_240_oos", stage39_records, variants)
    recent = _evaluate_dataset("recent_archive_settled", archive_records, variants)
    forward = _build_forward(config.live_forecast_path, variants)
    payload = {
        "stage": "stage58_anti_pool",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "complete_reverse_pool_1_from_low_model_support_with_zone_balance",
        "config": {
            "history_path": str(config.history_path),
            "stage39_report_path": str(config.stage39_report_path),
            "live_forecast_path": str(config.live_forecast_path),
            "archive_root": str(config.archive_root),
            "recent_archive_limit": config.recent_archive_limit,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "historical": historical,
        "recent_archive": recent,
        "forward": forward,
        "verdict": _verdict(historical),
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _load_history(path: Path) -> dict[str, frozenset[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["period"]): frozenset(int(n) for n in row["numbers"])
        for row in rows
        if row.get("period") and row.get("numbers")
    }


def _load_stage39_records(path: Path, history: Mapping[str, frozenset[int]]) -> list[DecisionRecord]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records: list[DecisionRecord] = []
    for item in payload.get("decisions") or []:
        period = str(item.get("period"))
        actual = history.get(period)
        top_k = tuple(item.get("top_k") or [])
        if actual and top_k:
            records.append(DecisionRecord(period=period, actual=actual, top_k=top_k))
    records.sort(key=lambda row: int(row.period))
    return records


def _load_archive_records(root: Path, history: Mapping[str, frozenset[int]], limit: int) -> list[DecisionRecord]:
    records: list[DecisionRecord] = []
    for path in _archive_decision_paths(root):
        period = path.parent.name
        actual = history.get(period)
        if not actual:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        top_k = tuple(payload.get("top_k") or [])
        if top_k:
            records.append(DecisionRecord(period=period, actual=actual, top_k=top_k))
        if len(records) >= limit:
            break
    records.sort(key=lambda row: int(row.period))
    return records


def _archive_decision_paths(root: Path) -> list[Path]:
    def sort_key(path: Path) -> int:
        return int(path.parent.name) if path.parent.name.isdigit() else 0

    paths = [path for path in root.glob("*/stage52_decision.json") if path.parent.name.isdigit()]
    return sorted(paths, key=sort_key, reverse=True)


def _variant_builders() -> dict[str, PoolBuilder]:
    return {
        "positive_top12": lambda ranking, period: ranking.positive[:12],
        "positive_top20": lambda ranking, period: ranking.positive[:20],
        "positive_top30": lambda ranking, period: ranking.positive[:30],
        "positive_top12_excl_anti12": lambda ranking, period: _positive_excluding_anti(
            ranking, count=12, anti_per_zone=3,
        ),
        "positive_top20_excl_anti20": lambda ranking, period: _positive_excluding_anti(
            ranking, count=20, anti_per_zone=5,
        ),
        "positive_top30_excl_anti20": lambda ranking, period: _positive_excluding_anti(
            ranking, count=30, anti_per_zone=5,
        ),
        "anti_pool1_balanced12": lambda ranking, period: _balanced_pool(ranking.anti, per_zone=3),
        "anti_pool1_balanced20": lambda ranking, period: _balanced_pool(ranking.anti, per_zone=5),
        "anti_pool1_bottom12": lambda ranking, period: ranking.anti[:12],
        "anti_pool1_bottom20": lambda ranking, period: ranking.anti[:20],
        "random_balanced12": lambda ranking, period: _random_balanced(period, per_zone=3),
        "random_balanced20": lambda ranking, period: _random_balanced(period, per_zone=5),
    }


def _support_ranking(top_k: Sequence[Mapping[str, Any]]) -> SupportRanking:
    support = {number: 0.0 for number in NUMBER_UNIVERSE}
    count = {number: 0 for number in NUMBER_UNIVERSE}
    zero_score_tickets = 0
    total = max(1, len(top_k))
    for index, entry in enumerate(top_k):
        weight = _entry_weight(entry, index=index, total=total)
        zero_score_tickets += int(weight["used_rank_weight"])
        for number in entry.get("ticket") or []:
            num = int(number)
            support[num] = support.get(num, 0.0) + float(weight["value"])
            count[num] = count.get(num, 0) + 1
    positive = tuple(sorted(NUMBER_UNIVERSE, key=lambda n: (-support[n], -count[n], n)))
    anti = tuple(sorted(NUMBER_UNIVERSE, key=lambda n: (support[n], count[n], n)))
    return SupportRanking(positive=positive, anti=anti, support=support, count=count, zero_score_tickets=zero_score_tickets)


def _entry_weight(entry: Mapping[str, Any], *, index: int, total: int) -> dict[str, Any]:
    score = float(entry.get("score") or entry.get("verifier_score") or 0.0)
    if score > 0:
        return {"value": score, "used_rank_weight": False}
    rank_weight = (total - index) / total
    return {"value": rank_weight, "used_rank_weight": True}


def _balanced_pool(ranking: Sequence[int], *, per_zone: int) -> tuple[int, ...]:
    values: list[int] = []
    for low, high in ZONES:
        zone_values = [number for number in ranking if low <= number <= high]
        values.extend(zone_values[:per_zone])
    return tuple(values)


def _positive_excluding_anti(ranking: SupportRanking, *, count: int, anti_per_zone: int) -> tuple[int, ...]:
    blocked = set(_balanced_pool(ranking.anti, per_zone=anti_per_zone))
    return tuple(number for number in ranking.positive if number not in blocked)[:count]


def _random_balanced(period: str, *, per_zone: int) -> tuple[int, ...]:
    rng = random.Random(f"stage58_random_balanced_{period}_{per_zone}")
    values: list[int] = []
    for low, high in ZONES:
        zone = list(range(low, high + 1))
        rng.shuffle(zone)
        values.extend(sorted(zone[:per_zone]))
    return tuple(values)


def _evaluate_dataset(
    name: str,
    records: Sequence[DecisionRecord],
    variants: Mapping[str, PoolBuilder],
) -> dict[str, Any]:
    per_variant: dict[str, list[dict[str, Any]]] = {key: [] for key in variants}
    zero_score_tickets = 0
    for record in records:
        ranking = _support_ranking(record.top_k)
        zero_score_tickets += ranking.zero_score_tickets
        for key, builder in variants.items():
            pool = builder(ranking, record.period)
            hits = len(set(pool) & set(record.actual))
            per_variant[key].append({"period": record.period, "pool": list(pool), "hits": hits})
    summary = {key: _summarize_rows(rows) for key, rows in per_variant.items()}
    return {
        "name": name,
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "zero_score_tickets_rank_weighted": zero_score_tickets,
        "variants": summary,
        "paired": _paired_summary(per_variant),
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hits = [int(row["hits"]) for row in rows]
    exact = {str(value): hits.count(value) for value in sorted(set(hits))}
    return {
        "period_count": len(hits),
        "avg_hits": round(mean(hits), 6) if hits else 0.0,
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits),
        "zero": sum(hit == 0 for hit in hits),
        "min": min(hits) if hits else 0,
        "max": max(hits) if hits else 0,
        "exact": exact,
        "hits": hits,
    }


def _paired_summary(per_variant: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pairs = (
        ("positive_top12_excl_anti12", "positive_top12"),
        ("positive_top20_excl_anti20", "positive_top20"),
        ("positive_top30_excl_anti20", "positive_top30"),
        ("anti_pool1_balanced12", "positive_top12"),
        ("anti_pool1_balanced12", "random_balanced12"),
        ("anti_pool1_balanced20", "positive_top20"),
        ("anti_pool1_balanced20", "random_balanced20"),
        ("anti_pool1_bottom12", "positive_top12"),
    )
    for left, right in pairs:
        if left in per_variant and right in per_variant:
            out[f"{left}_vs_{right}"] = _paired_stats(per_variant[left], per_variant[right])
    return out


def _paired_stats(left_rows: Sequence[Mapping[str, Any]], right_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    left = [int(row["hits"]) for row in left_rows]
    right = [int(row["hits"]) for row in right_rows]
    diffs = [a - b for a, b in zip(left, right)]
    boot = _bootstrap_mean_diff(diffs)
    return {
        "n": len(diffs),
        "mean_diff": round(mean(diffs), 6) if diffs else 0.0,
        "left_better": sum(diff > 0 for diff in diffs),
        "equal": sum(diff == 0 for diff in diffs),
        "right_better": sum(diff < 0 for diff in diffs),
        "bootstrap_p_positive": boot["p_positive"],
        "bootstrap_ci90": [boot["p05"], boot["p95"]],
    }


def _bootstrap_mean_diff(diffs: Sequence[int]) -> dict[str, float]:
    if not diffs:
        return {"p05": 0.0, "p95": 0.0, "p_positive": 0.0}
    rng = random.Random("stage58_bootstrap")
    values: list[float] = []
    positives = 0
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        value = mean(sample)
        values.append(value)
        positives += int(value > 0)
    values.sort()
    return {
        "p05": round(values[int(0.05 * BOOTSTRAP_REPLICATES)], 6),
        "p95": round(values[int(0.95 * BOOTSTRAP_REPLICATES)], 6),
        "p_positive": round(positives / BOOTSTRAP_REPLICATES, 4),
    }


def _build_forward(path: Path, variants: Mapping[str, PoolBuilder]) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    ranking = _support_ranking(tuple(live.get("top_k") or []))
    pools = {key: list(builder(ranking, str(live.get("period")))) for key, builder in variants.items()}
    return {
        "target_period": str(live.get("period")),
        "ranking_source": str(path),
        "positive_top30": list(ranking.positive[:30]),
        "anti_bottom30": list(ranking.anti[:30]),
        "pools": pools,
    }


def _verdict(historical: Mapping[str, Any]) -> dict[str, Any]:
    variants = historical.get("variants") or {}
    paired = historical.get("paired") or {}
    anti = variants.get("anti_pool1_balanced12") or {}
    positive = variants.get("positive_top12") or {}
    test = paired.get("anti_pool1_balanced12_vs_positive_top12") or {}
    p_pos = float(test.get("bootstrap_p_positive") or 0.0)
    mean_diff = float(test.get("mean_diff") or 0.0)
    if mean_diff > 0 and p_pos >= 0.9:
        status = "candidate_shadow"
    elif mean_diff > 0:
        status = "weak_shadow"
    else:
        status = "not_promoted"
    return {
        "status": status,
        "primary": "anti_pool1_balanced12_vs_positive_top12",
        "mean_diff": mean_diff,
        "bootstrap_p_positive": p_pos,
        "anti_avg_hits": anti.get("avg_hits"),
        "positive_avg_hits": positive.get("avg_hits"),
        "negative_space_exclusion": _exclusion_verdict(historical),
        "production_allowed": False,
        "note": "Shadow-only. Complete reverse pool must beat positive and random pools in OOS before use.",
    }


def _exclusion_verdict(historical: Mapping[str, Any]) -> dict[str, Any]:
    paired = historical.get("paired") or {}
    checks = {
        "top12": paired.get("positive_top12_excl_anti12_vs_positive_top12") or {},
        "top20": paired.get("positive_top20_excl_anti20_vs_positive_top20") or {},
        "top30": paired.get("positive_top30_excl_anti20_vs_positive_top30") or {},
    }
    best_name = max(checks, key=lambda key: float(checks[key].get("mean_diff") or -999.0))
    best = checks[best_name]
    mean_diff = float(best.get("mean_diff") or 0.0)
    p_positive = float(best.get("bootstrap_p_positive") or 0.0)
    status = "candidate_shadow" if mean_diff > 0 and p_positive >= 0.9 else "not_promoted"
    return {
        "status": status,
        "best_pool_size": best_name,
        "mean_diff": mean_diff,
        "bootstrap_p_positive": p_positive,
        "checks": checks,
    }


def _write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage58_anti_pool_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage58_anti_pool_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage58A — 完全反向号池1", "", f"- generated_at: `{payload['generated_at']}`"]
    verdict = payload["verdict"]
    lines += [
        f"- verdict: `{verdict['status']}`",
        f"- primary mean_diff: `{verdict['mean_diff']}`",
        f"- bootstrap_p_positive: `{verdict['bootstrap_p_positive']}`",
        "",
    ]
    lines.extend(_dataset_markdown("240 期 OOS", payload["historical"]))
    lines.extend(_dataset_markdown("最近 archive", payload["recent_archive"]))
    forward = payload["forward"]
    lines += [
        "## Forward 号池",
        "",
        f"- target_period: `{forward['target_period']}`",
        f"- anti_pool1_balanced12: `{_fmt_pool(forward['pools']['anti_pool1_balanced12'])}`",
        f"- anti_pool1_balanced20: `{_fmt_pool(forward['pools']['anti_pool1_balanced20'])}`",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def _dataset_markdown(title: str, data: Mapping[str, Any]) -> list[str]:
    lines = [f"## {title}", "", f"- periods: `{data['period_count']}` ({data['first_period']} – {data['last_period']})", ""]
    lines += ["| variant | avg | ge3 | ge4 | ge5 | zero | min/max |", "|---|---:|---:|---:|---:|---:|---|"]
    for name, row in (data.get("variants") or {}).items():
        lines.append(
            f"| {name} | {row['avg_hits']:.3f} | {row['ge3']} | {row['ge4']} | "
            f"{row['ge5']} | {row['zero']} | {row['min']}/{row['max']} |"
        )
    lines += ["", "### Paired", "", "| compare | mean_diff | left/right/equal | p_positive | ci90 |", "|---|---:|---|---:|---|"]
    for name, row in (data.get("paired") or {}).items():
        lines.append(
            f"| {name} | {row['mean_diff']:+.3f} | {row['left_better']}/{row['right_better']}/{row['equal']} | "
            f"{row['bootstrap_p_positive']:.3f} | {row['bootstrap_ci90']} |"
        )
    lines.append("")
    return lines


def _fmt_pool(pool: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in pool)


def _parse_args(argv: Sequence[str] | None = None) -> Stage58Config:
    parser = argparse.ArgumentParser(description="Stage58A complete anti-pool experiment")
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
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v92_stage58_anti_pool_20260526",
    )
    parser.add_argument("--recent-archive-limit", type=int, default=10)
    args = parser.parse_args(argv)
    return Stage58Config(
        history_path=args.history,
        stage39_report_path=args.stage39_report,
        live_forecast_path=args.live_forecast,
        archive_root=args.archive_root,
        output_dir=args.output_dir,
        recent_archive_limit=args.recent_archive_limit,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    verdict = payload["verdict"]
    anti_pool = payload["forward"]["pools"]["anti_pool1_balanced12"]
    print(f"[stage58] verdict={verdict['status']} mean_diff={verdict['mean_diff']:+.3f}")
    print(f"[stage58] forward anti_pool1_balanced12={_fmt_pool(anti_pool)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
