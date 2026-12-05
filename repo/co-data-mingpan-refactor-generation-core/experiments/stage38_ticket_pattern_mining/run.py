"""Stage38: mine Keno8 co-occurrence patterns for ticket verifier features."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from math import comb
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.ticket_pattern_mining import (
    EXPECTED_PAIR_RATE,
    EXPECTED_TRIPLE_RATE,
    UNIVERSE,
    CoOccurrenceTables,
    build_co_occurrence_tables,
)

DEFAULT_HISTORY = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v66_pattern_mining_20260520"
G1_TARGET = (2, 9, 30, 35, 45, 50, 65, 66, 73, 76)
ROLLING_TOP_PAIRS = 200
RANDOM_BASELINE_SAMPLES = 1000


@dataclass(frozen=True)
class Stage38Config:
    history_path: Path
    output_dir: Path
    rolling_windows: tuple[int, ...]
    forensic_target: tuple[int, ...]
    triple_top_k: int
    random_seed: int


def run(config: Stage38Config) -> dict[str, Any]:
    records = load_history(config.history_path)
    actuals = [tuple(record["numbers"]) for record in records]
    tables = build_co_occurrence_tables(actuals, triple_top_k=config.triple_top_k)
    rolling = build_rolling(records, config.rolling_windows)
    forensic = forensic_target(config.forensic_target, records, random_seed=config.random_seed)
    payload = report_payload(config, records, tables, rolling, forensic)
    write_outputs(config.output_dir, tables, rolling, forensic, payload)
    return payload


def load_history(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"expected list history at {path}")
    records = sorted(data, key=lambda row: int(row["period"]))
    if len(records) != 1949:
        raise ValueError(f"expected 1949 history records, got {len(records)}")
    return [{"period": str(row["period"]), "numbers": sorted(map(int, row["numbers"]))} for row in records]


def build_rolling(records: Sequence[Mapping[str, Any]], windows: Sequence[int]) -> dict[str, dict[str, Any]]:
    actuals = [tuple(record["numbers"]) for record in records]
    rolling: dict[str, dict[str, Any]] = {}
    for window in windows:
        per_period: dict[str, Any] = {}
        for idx in range(int(window), len(records)):
            tables = build_co_occurrence_tables(actuals[idx - int(window) : idx], triple_top_k=0)
            per_period[str(records[idx]["period"])] = {
                "hub_score": {str(k): v for k, v in sorted(tables.hub_score.items())},
                "top_pairs": top_pairs(tables, n=ROLLING_TOP_PAIRS),
            }
        rolling[f"window_{int(window)}"] = per_period
    return rolling


def top_pairs(tables: CoOccurrenceTables, *, n: int) -> list[dict[str, Any]]:
    entries = [
        {"a": a, "b": b, "count": count, "lift": round(tables.pair_lift(a, b), 6)}
        for (a, b), count in tables.pair_freq.items()
    ]
    return sorted(entries, key=lambda row: (-row["lift"], row["a"], row["b"]))[: int(n)]


def pair_lift_matrix(tables: CoOccurrenceTables) -> list[dict[str, Any]]:
    rows = []
    for a in range(1, UNIVERSE + 1):
        for b in range(a + 1, UNIVERSE + 1):
            count = int(tables.pair_freq.get((a, b), 0))
            rows.append({"a": a, "b": b, "count": count, "lift": round(tables.pair_lift(a, b), 6)})
    return rows


def triple_lift_rows(tables: CoOccurrenceTables) -> list[dict[str, Any]]:
    rows = []
    for (a, b, c), count in tables.triple_freq.items():
        rows.append({"a": a, "b": b, "c": c, "count": int(count), "lift": round(tables.triple_lift(a, b, c), 6)})
    return rows


def forensic_target(
    target_ticket: Sequence[int],
    records: Sequence[Mapping[str, Any]],
    *,
    random_seed: int,
) -> dict[str, Any]:
    target = tuple(sorted(int(number) for number in target_ticket))
    hit_counts = {hits: 0 for hits in range(len(target) + 1)}
    hit10_periods = []
    for record in records:
        hits = len(set(target) & set(record["numbers"]))
        hit_counts[hits] += 1
        if hits == len(target):
            hit10_periods.append(str(record["period"]))
    expected_hit10 = len(records) * hit10_probability(len(target))
    baseline = random_ticket_baseline(records, len(target), random_seed=random_seed)
    return {
        "target_ticket": list(target),
        "period_count": len(records),
        "hit_distribution": {str(k): v for k, v in sorted(hit_counts.items())},
        "hit10_count": len(hit10_periods),
        "hit10_periods": hit10_periods,
        "expected_hit10": expected_hit10,
        "lift_vs_expected": len(hit10_periods) / expected_hit10 if expected_hit10 else 0.0,
        "random_baseline_1000_samples_max_hit10": baseline["max_hit10"],
        "random_baseline_samples": RANDOM_BASELINE_SAMPLES,
        "note": "G1 hit-10 is statistically anomalous; signal attribution is pair-wise co-occurrence network, not G1 itself.",
    }


def hit10_probability(ticket_size: int) -> float:
    return comb(UNIVERSE - ticket_size, 20 - ticket_size) / comb(UNIVERSE, 20)


def random_ticket_baseline(
    records: Sequence[Mapping[str, Any]],
    ticket_size: int,
    *,
    random_seed: int,
) -> dict[str, Any]:
    rng = random.Random(random_seed)
    max_hit10 = 0
    for _ in range(RANDOM_BASELINE_SAMPLES):
        ticket = set(rng.sample(range(1, UNIVERSE + 1), ticket_size))
        hit10 = sum(1 for record in records if ticket <= set(record["numbers"]))
        max_hit10 = max(max_hit10, hit10)
    return {"max_hit10": int(max_hit10)}


def report_payload(
    config: Stage38Config,
    records: Sequence[Mapping[str, Any]],
    tables: CoOccurrenceTables,
    rolling: Mapping[str, Mapping[str, Any]],
    forensic: Mapping[str, Any],
) -> dict[str, Any]:
    hub_top10 = sorted(tables.hub_score.items(), key=lambda item: (-item[1], item[0]))[:10]
    return {
        "stage": "stage38_ticket_pattern_mining",
        "config": {
            "history_path": str(config.history_path),
            "rolling_windows": list(config.rolling_windows),
            "triple_top_k": config.triple_top_k,
        },
        "period_count": len(records),
        "first_period": records[0]["period"],
        "last_period": records[-1]["period"],
        "expected_pair_rate": EXPECTED_PAIR_RATE,
        "expected_triple_rate": EXPECTED_TRIPLE_RATE,
        "pair_count": comb(UNIVERSE, 2),
        "triple_count_kept": len(tables.triple_freq),
        "top10_hubs": [{"number": int(n), "hot_pair_count": int(score)} for n, score in hub_top10],
        "rolling_period_counts": {window: len(values) for window, values in rolling.items()},
        "forensic_g1": forensic,
    }


def write_outputs(
    output_dir: Path,
    tables: CoOccurrenceTables,
    rolling: Mapping[str, Mapping[str, Any]],
    forensic: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pair_lift_matrix.json").write_text(json_dumps(pair_lift_matrix(tables)), encoding="utf-8")
    (output_dir / "hub_scores.json").write_text(json_dumps({str(k): v for k, v in sorted(tables.hub_score.items())}), encoding="utf-8")
    (output_dir / "triple_lift_top5000.json").write_text(json_dumps(triple_lift_rows(tables)), encoding="utf-8")
    rolling_dir = output_dir / "rolling_co_occurrence"
    rolling_dir.mkdir(exist_ok=True)
    for window, values in rolling.items():
        (rolling_dir / f"{window}.json").write_text(json_dumps(values), encoding="utf-8")
    (output_dir / "forensic_g1_report.json").write_text(json_dumps(forensic), encoding="utf-8")
    (output_dir / "stage38_pattern_mining_report.json").write_text(json_dumps(payload), encoding="utf-8")
    (output_dir / "stage38_pattern_mining_summary.md").write_text(markdown(payload), encoding="utf-8")


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage38 Ticket Pattern Mining",
        "",
        f"period_count: `{payload['period_count']}`",
        f"periods: `{payload['first_period']}..{payload['last_period']}`",
        f"pair_count: `{payload['pair_count']}`",
        f"triple_count_kept: `{payload['triple_count_kept']}`",
        "",
        "## Top Hubs",
        "",
        "| rank | number | hot_pair_count |",
        "|---:|---:|---:|",
    ]
    for idx, row in enumerate(payload["top10_hubs"], start=1):
        lines.append(f"| {idx} | {row['number']} | {row['hot_pair_count']} |")
    g1 = payload["forensic_g1"]
    lines.extend(
        [
            "",
            "## G1 Forensic",
            "",
            f"- hit10_count: `{g1['hit10_count']}`",
            f"- hit10_periods: `{', '.join(g1['hit10_periods'])}`",
            f"- expected_hit10: `{g1['expected_hit10']}`",
            f"- lift_vs_expected: `{g1['lift_vs_expected']}`",
            f"- random_baseline_1000_samples_max_hit10: `{g1['random_baseline_1000_samples_max_hit10']}`",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one window is required")
    return values


def parse_ticket(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.replace(" ", ",").split(",") if part.strip())
    if not values:
        raise ValueError("forensic target cannot be empty")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Stage38Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rolling-windows", default="60,120,240")
    parser.add_argument("--forensic-target", default=",".join(str(n) for n in G1_TARGET))
    parser.add_argument("--triple-top-k", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=1)
    args = parser.parse_args(argv)
    return Stage38Config(
        history_path=args.history,
        output_dir=args.output_dir,
        rolling_windows=parse_ints(args.rolling_windows),
        forensic_target=parse_ticket(args.forensic_target),
        triple_top_k=int(args.triple_top_k),
        random_seed=int(args.random_seed),
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
