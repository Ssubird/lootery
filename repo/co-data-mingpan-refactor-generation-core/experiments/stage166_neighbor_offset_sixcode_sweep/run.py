#!/usr/bin/env python3
"""Stage166: rolling six-code neighbor-offset sweep around strong rule tickets."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STAGE162_RUN = ROOT / "experiments" / "stage162_repeat_offset_dual_channel" / "run.py"
CURRENT_REPORT = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
STAGE_DIR = ROOT / "experiments" / "stage166_neighbor_offset_sixcode_sweep"
REPORT_PATH = STAGE_DIR / "neighbor_offset_sixcode_sweep.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

FIELD_MIN = 1
FIELD_MAX = 80
DRAW_COUNT = 20
TICKET_SIZE = 6
BASE_WARMUP_PERIODS = 8
MIN_TRAIN_PERIODS = 4
RECENT_LIMIT = 8
TOP_CONFIG_LIMIT = 16
NEXT_CONFIG_LIMIT = 8
MISS_HIT_LIMIT = 1
SMOOTH_TRIALS = 4.0
DRAW_PROBABILITY = DRAW_COUNT / FIELD_MAX
NEIGHBOR_DISTANCE = 1
HOT_WINDOW = 4
DELTA_VALUES = (-2, -1, 0, 1, 2)
SOURCE_MODES = ("repeat", "avg", "gate")
PROFILE_MODES = ("delta", "line_delta", "source_delta", "full")
PREV_MODES = {
    "none": (0.0, 0.0),
    "repeat": (0.25, 0.0),
    "neighbor": (0.0, 0.18),
    "repeat_neighbor": (0.2, 0.12),
}
HOT_WEIGHTS = (0.0, 0.04)
OFFSET_PENALTIES = (0.0, 0.02)
PROFILE_GROUPS = {
    "delta": ("delta",),
    "line_delta": ("delta", "line_delta"),
    "source_delta": ("delta", "source_delta"),
    "full": ("delta", "line_delta", "source_delta", "position_delta"),
}


@dataclass(frozen=True)
class ScoreConfig:
    source_mode: str
    profile_mode: str
    prev_mode: str
    hot_weight: float
    offset_penalty: float

    @property
    def name(self) -> str:
        hot = f"hot{self.hot_weight:.2f}".replace(".", "p")
        penalty = f"pen{self.offset_penalty:.2f}".replace(".", "p")
        return f"{self.source_mode}|{self.profile_mode}|{self.prev_mode}|{hot}|{penalty}"


@dataclass(frozen=True)
class Runtime:
    stage162: Any
    cases: list[Any]
    actuals: dict[str, set[int]]
    future_case: Any | None


@dataclass(frozen=True)
class CandidateSeed:
    number: int
    source: str
    variant: str
    line_index: int
    position: int
    delta: int
    base_number: int


@dataclass(frozen=True)
class ScoreContext:
    counters: dict[str, dict[str, list[int]]]
    config: ScoreConfig
    previous_actual: set[int]
    hot_counts: dict[int, int]


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_runtime() -> Runtime:
    stage162 = load_module("stage162_repeat_offset_dual_channel", STAGE162_RUN)
    stage155 = stage162.load_stage155()
    cases = stage162.load_cases(stage155)
    actuals_raw = stage155.load_actuals()
    actuals = {period: set(row["numbers"]) for period, row in actuals_raw.items()}
    future_case = load_future_case(stage162, stage155, actuals_raw)
    return Runtime(stage162, cases, actuals, future_case)


def load_future_case(stage162: Any, stage155: Any, actuals: dict[str, dict[str, Any]]) -> Any | None:
    if not CURRENT_REPORT.exists():
        return None
    payload = json.loads(CURRENT_REPORT.read_text(encoding="utf-8"))
    period = str((payload.get("target") or {}).get("period") or "")
    if not period or period in actuals:
        return None
    sources = stage155.extract_sources(period, payload)
    if not sources:
        raise RuntimeError(f"no current report sources: {CURRENT_REPORT}")
    report = {"period": period, "payload": payload, "sources": sources}
    previous = stage155.previous_actual_for(period, actuals)
    context = stage162.TicketBuildContext(stage155, period, set(), previous)
    tickets = [stage162.ticket_info(item, context) for item in stage155.period_variants(report, actuals)]
    return stage162.PeriodCase(period, tickets)


def generate_configs() -> list[ScoreConfig]:
    configs = []
    for source_mode in SOURCE_MODES:
        for profile_mode in PROFILE_MODES:
            for prev_mode in PREV_MODES:
                for hot_weight in HOT_WEIGHTS:
                    for penalty in OFFSET_PENALTIES:
                        configs.append(ScoreConfig(source_mode, profile_mode, prev_mode, hot_weight, penalty))
    return configs


def target_case(runtime: Runtime, index: int) -> Any:
    if index < len(runtime.cases):
        return runtime.cases[index]
    if runtime.future_case is None:
        raise RuntimeError("future case is not available")
    return runtime.future_case


def selected_tickets(runtime: Runtime, index: int, mode: str) -> list[Any]:
    case = target_case(runtime, index)
    if mode == "avg":
        return runtime.stage162.select_avg_base_top2(case)
    if mode == "gate" and index > 0:
        previous = target_case(runtime, index - 1)
        if repeat_max(runtime, previous) <= MISS_HIT_LIMIT:
            return runtime.stage162.select_avg_base_top2(case)
    return runtime.stage162.select_repeat_offset(case)


def repeat_max(runtime: Runtime, case: Any) -> int:
    return runtime.stage162.max_hits(runtime.stage162.select_repeat_offset(case))


def build_seeds(tickets: list[Any]) -> list[CandidateSeed]:
    seeds = []
    for line_index, ticket in enumerate(tickets):
        for position, base_number in enumerate(ticket.numbers):
            for delta in DELTA_VALUES:
                seeds.append(
                    CandidateSeed(
                        number=shift_number(int(base_number), delta),
                        source=str(ticket.source),
                        variant=str(ticket.variant),
                        line_index=line_index,
                        position=position,
                        delta=delta,
                        base_number=int(base_number),
                    )
                )
    return seeds


def shift_number(number: int, delta: int) -> int:
    width = FIELD_MAX - FIELD_MIN + 1
    return ((number - FIELD_MIN + delta) % width) + FIELD_MIN


def train_counters(runtime: Runtime, target_index: int, mode: str) -> dict[str, dict[str, list[int]]]:
    counters: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for index in range(BASE_WARMUP_PERIODS, target_index):
        period = runtime.cases[index].period
        actual = runtime.actuals[period]
        for seed in build_seeds(selected_tickets(runtime, index, mode)):
            update_counters(counters, seed, seed.number in actual)
    return counters


def update_counters(counters: dict[str, dict[str, list[int]]], seed: CandidateSeed, hit: bool) -> None:
    for group, key in seed_keys(seed).items():
        bucket = counters[group].setdefault(key, [0, 0])
        bucket[0] += int(hit)
        bucket[1] += 1


def seed_keys(seed: CandidateSeed) -> dict[str, str]:
    return {
        "delta": str(seed.delta),
        "line_delta": f"{seed.line_index}|{seed.delta}",
        "source_delta": f"{seed.source}|{seed.variant}|{seed.delta}",
        "position_delta": f"{seed.position}|{seed.delta}",
    }


def candidate_ticket(runtime: Runtime, index: int, config: ScoreConfig) -> dict[str, Any]:
    counters = train_counters(runtime, index, config.source_mode)
    tickets = selected_tickets(runtime, index, config.source_mode)
    context = ScoreContext(counters, config, previous_actual(runtime, index), hot_counts(runtime, index))
    scores = aggregate_scores(build_seeds(tickets), context)
    numbers = [number for number, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:TICKET_SIZE]]
    period = target_case(runtime, index).period
    actual = runtime.actuals.get(period, set())
    return {
        "period": period,
        "ticket": numbers,
        "copy_text": fmt(numbers),
        "hits": len(set(numbers) & actual) if actual else None,
        "source_tickets": [ticket_payload(ticket) for ticket in tickets],
    }


def previous_actual(runtime: Runtime, index: int) -> set[int]:
    if index <= 0:
        return set()
    return runtime.actuals.get(target_case(runtime, index - 1).period, set())


def hot_counts(runtime: Runtime, index: int) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    start = max(0, index - HOT_WINDOW)
    for case in runtime.cases[start:index]:
        for number in runtime.actuals[case.period]:
            counts[number] += 1
    return counts


def aggregate_scores(seeds: list[CandidateSeed], context: ScoreContext) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for seed in seeds:
        scores[seed.number] += seed_score(seed, context)
    return dict(scores)


def seed_score(seed: CandidateSeed, context: ScoreContext) -> float:
    prev_exact, prev_neighbor = PREV_MODES[context.config.prev_mode]
    score = profile_score(seed, context)
    score += prev_exact * int(seed.number in context.previous_actual)
    score += prev_neighbor * int(is_neighbor(seed.number, context.previous_actual))
    score += context.config.hot_weight * context.hot_counts.get(seed.number, 0)
    score -= context.config.offset_penalty * abs(seed.delta)
    return score


def profile_score(seed: CandidateSeed, context: ScoreContext) -> float:
    keys = seed_keys(seed)
    groups = PROFILE_GROUPS[context.config.profile_mode]
    values = [smooth_rate(context.counters, group, keys[group]) for group in groups]
    return statistics.mean(values)


def smooth_rate(counters: dict[str, dict[str, list[int]]], group: str, key: str) -> float:
    hits, trials = counters.get(group, {}).get(key, [0, 0])
    return (hits + DRAW_PROBABILITY * SMOOTH_TRIALS) / (trials + SMOOTH_TRIALS)


def is_neighbor(number: int, actual: set[int]) -> bool:
    return any(ring_distance(number, value) <= NEIGHBOR_DISTANCE for value in actual)


def ring_distance(left: int, right: int) -> int:
    return min((left - right) % FIELD_MAX, (right - left) % FIELD_MAX)


def evaluate_config(runtime: Runtime, config: ScoreConfig) -> dict[str, Any]:
    start_index = BASE_WARMUP_PERIODS + MIN_TRAIN_PERIODS
    rows = [candidate_ticket(runtime, index, config) for index in range(start_index, len(runtime.cases))]
    return {"config": asdict(config), "name": config.name, "summary": summarize(rows), "rows": rows}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [int(row["hits"]) for row in rows if row["hits"] is not None]
    return {
        "periods": len(values),
        "avg_hits": round(statistics.mean(values), 4) if values else 0.0,
        "lift_vs_random": round((statistics.mean(values) if values else 0.0) - random_expectation(), 4),
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "exact": {str(value): values.count(value) for value in range(TICKET_SIZE + 1)},
    }


def random_expectation() -> float:
    return TICKET_SIZE * DRAW_COUNT / FIELD_MAX


def rank_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(results, key=lambda row: (-row["summary"]["avg_hits"], -row["summary"]["ge4"], -row["summary"]["ge3"], row["name"]))


def build_payload() -> dict[str, Any]:
    runtime = build_runtime()
    results = rank_results([evaluate_config(runtime, config) for config in generate_configs()])
    next_rows = next_predictions(runtime, results)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "random_expectation": random_expectation(),
        "historical_periods": [case.period for case in runtime.cases],
        "future_period": runtime.future_case.period if runtime.future_case is not None else None,
        "config_count": len(results),
        "top_results": results[:TOP_CONFIG_LIMIT],
        "next_predictions": next_rows,
    }


def next_predictions(runtime: Runtime, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if runtime.future_case is None:
        return []
    rows = []
    next_index = len(runtime.cases)
    for result in results[:NEXT_CONFIG_LIMIT]:
        config = ScoreConfig(**result["config"])
        rows.append({"name": result["name"], "train_summary": result["summary"], **candidate_ticket(runtime, next_index, config)})
    return rows


def ticket_payload(ticket: Any) -> dict[str, Any]:
    return {"source": ticket.source, "variant": ticket.variant, "copy_text": fmt(ticket.numbers)}


def fmt(numbers: Any) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage166 Neighbor Offset Six-Code Sweep",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- random_expectation_6code: {payload['random_expectation']:.4f}",
        f"- historical_periods: {payload['historical_periods'][0]}..{payload['historical_periods'][-1]}",
        f"- future_period: {payload['future_period']}",
        f"- config_count: {payload['config_count']}",
        "",
        "## Top Rolling Configs",
        "",
        "| config | avg | lift | ge3 | ge4 | latest |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in payload["top_results"]:
        summary = row["summary"]
        latest = row["rows"][-1]
        lines.append(
            f"| {row['name']} | {summary['avg_hits']:.4f} | {summary['lift_vs_random']:.4f} | "
            f"{summary['ge3']} | {summary['ge4']} | {latest['copy_text']}({latest['hits']}) |"
        )
    lines.extend(["", "## Next Six-Code Candidates", "", "| config | ticket | train avg | source tickets |", "|---|---|---:|---|"])
    for row in payload["next_predictions"]:
        source = " / ".join(f"{item['source']}:{item['variant']} {item['copy_text']}" for item in row["source_tickets"])
        lines.append(f"| {row['name']} | {row['copy_text']} | {row['train_summary']['avg_hits']:.4f} | {source} |")
    lines.extend(["", "## Recent Best Config Rows", "", "| period | ticket | hits | source tickets |", "|---|---|---:|---|"])
    best = payload["top_results"][0]
    for row in best["rows"][-RECENT_LIMIT:]:
        source = " / ".join(f"{item['source']}:{item['variant']} {item['copy_text']}" for item in row["source_tickets"])
        lines.append(f"| {row['period']} | {row['copy_text']} | {row['hits']} | {source} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    payload = build_payload()
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
