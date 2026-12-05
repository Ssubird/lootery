#!/usr/bin/env python3
"""Stage163: sensitivity audit for the repeat-offset dual-channel rule."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STAGE162_RUN = ROOT / "experiments" / "stage162_repeat_offset_dual_channel" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage163_dual_channel_sensitivity"
REPORT_PATH = STAGE_DIR / "dual_channel_sensitivity.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
TOP_TICKETS = 2
TOP_CONFIG_LIMIT = 12
TRAIN_TOP_LIMIT = 50
RECENT_LIMIT = 8
RANK_PENALTY = 0.2
GENERIC_OVERLAP_WEIGHT = 3.0
OFFSET_BASE_BONUSES = {
    ("fusion", "minus1"): 8.0,
    ("data", "minus1"): 5.0,
    ("residual_attention", "prev_gap_push"): 4.0,
    ("data", "minus2"): 3.0,
    ("mingpan", "minus1"): 2.0,
}
OFFSET_PROFILES = {
    "balanced": OFFSET_BASE_BONUSES,
    "fusion_heavy": {**OFFSET_BASE_BONUSES, ("fusion", "minus1"): 10.0},
    "data_heavy": {**OFFSET_BASE_BONUSES, ("data", "minus1"): 7.0, ("data", "minus2"): 5.0},
}
SOURCE_PROFILES = {
    "none": {},
    "soft": {"mingpan": 3.0, "fusion": 2.0, "residual_attention": 1.0, "data": 1.0},
    "strong": {"mingpan": 5.0, "fusion": 4.0, "residual_attention": 3.0, "data": 2.0},
}
REPEAT_VARIANTS = {"base", "prev_touch_pull", "prev_gap_push"}
REPEAT_OVERLAP_GRID = (3.0, 4.0, 5.0, 6.0, 7.0)
REPEAT_NEIGHBOR_GRID = (0.0, 1.0, 2.0)
REPEAT_AVG_GRID = (0.0, 1.0)
OFFSET_NEIGHBOR_GRID = (1.0, 2.0, 3.0)
OFFSET_OVERLAP_GRID = (0.0, 1.0, 2.0)


@dataclass(frozen=True)
class Config:
    repeat_overlap_weight: float
    repeat_neighbor_weight: float
    repeat_avg_weight: float
    source_profile: str
    offset_neighbor_weight: float
    offset_overlap_weight: float
    offset_profile: str

    @property
    def name(self) -> str:
        parts = [
            f"ro{self.repeat_overlap_weight:g}",
            f"rn{self.repeat_neighbor_weight:g}",
            f"ra{self.repeat_avg_weight:g}",
            f"src-{self.source_profile}",
            f"on{self.offset_neighbor_weight:g}",
            f"oo{self.offset_overlap_weight:g}",
            f"off-{self.offset_profile}",
        ]
        return "|".join(parts)


@dataclass(frozen=True)
class ScoredTicket:
    score: float
    ticket: Any


@dataclass
class SelectionState:
    tickets: list[Any]
    used_sources: set[str]
    used_numbers: set[tuple[int, ...]]
    limit: int


ScoreFn = Callable[[Any], float]


def load_stage162() -> Any:
    spec = importlib.util.spec_from_file_location("stage162_repeat_offset_dual_channel", STAGE162_RUN)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {STAGE162_RUN}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def generate_configs() -> list[Config]:
    configs: list[Config] = []
    for repeat_overlap in REPEAT_OVERLAP_GRID:
        for repeat_neighbor in REPEAT_NEIGHBOR_GRID:
            for repeat_avg in REPEAT_AVG_GRID:
                configs.extend(profile_configs(repeat_overlap, repeat_neighbor, repeat_avg))
    return configs


def profile_configs(repeat_overlap: float, repeat_neighbor: float, repeat_avg: float) -> list[Config]:
    configs: list[Config] = []
    for source_profile in SOURCE_PROFILES:
        for offset_neighbor in OFFSET_NEIGHBOR_GRID:
            for offset_overlap in OFFSET_OVERLAP_GRID:
                for offset_profile in OFFSET_PROFILES:
                    configs.append(
                        Config(
                            repeat_overlap,
                            repeat_neighbor,
                            repeat_avg,
                            source_profile,
                            offset_neighbor,
                            offset_overlap,
                            offset_profile,
                        )
                    )
    return configs


def repeat_score(ticket: Any, config: Config) -> float:
    if ticket.variant not in REPEAT_VARIANTS:
        return -1.0
    source_bonus = SOURCE_PROFILES[config.source_profile].get(ticket.source, 0.0)
    return (
        ticket.ticket_prev_overlap * config.repeat_overlap_weight
        + ticket.ticket_prev_neighbor * config.repeat_neighbor_weight
        + ticket.declared_avg * config.repeat_avg_weight
        + source_bonus
        - ticket.source_rank * RANK_PENALTY
    )


def offset_score(ticket: Any, config: Config) -> float:
    bonus = OFFSET_PROFILES[config.offset_profile].get((ticket.source, ticket.variant))
    if bonus is None:
        return -1.0
    return (
        bonus
        + ticket.ticket_prev_neighbor * config.offset_neighbor_weight
        + ticket.ticket_prev_overlap * config.offset_overlap_weight
        + ticket.declared_avg
        - ticket.source_rank * RANK_PENALTY
    )


def generic_score(ticket: Any) -> float:
    return ticket.ticket_prev_overlap * GENERIC_OVERLAP_WEIGHT + ticket.ticket_prev_neighbor + ticket.declared_avg


def select_dual(case: Any, config: Config) -> list[Any]:
    state = SelectionState([], set(), set(), 1)
    add_best(state, case.tickets, lambda ticket: repeat_score(ticket, config))
    state.limit = TOP_TICKETS
    add_best(state, case.tickets, lambda ticket: offset_score(ticket, config))
    add_best(state, case.tickets, generic_score)
    return state.tickets


def add_best(state: SelectionState, candidates: list[Any], scorer: ScoreFn) -> None:
    if len(state.tickets) >= state.limit:
        return
    scored = [ScoredTicket(scorer(ticket), ticket) for ticket in candidates]
    for item in sorted(scored, key=lambda row: (-row.score, row.ticket.source, row.ticket.variant)):
        ticket = item.ticket
        if item.score < 0 or ticket.source in state.used_sources or ticket.numbers in state.used_numbers:
            continue
        state.tickets.append(ticket)
        state.used_sources.add(ticket.source)
        state.used_numbers.add(ticket.numbers)
        if len(state.tickets) >= state.limit:
            return


def evaluate_rows(cases: list[Any], config: Config) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        tickets = select_dual(case, config)
        rows.append({"period": case.period, "tickets": [ticket_payload(ticket) for ticket in tickets], "max_hits": max_hits(tickets)})
    return rows


def ticket_payload(ticket: Any) -> dict[str, Any]:
    return {
        "source": ticket.source,
        "variant": ticket.variant,
        "copy_text": fmt(ticket.numbers),
        "hits": ticket.hits,
        "ticket_prev_overlap": ticket.ticket_prev_overlap,
        "ticket_prev_neighbor": ticket.ticket_prev_neighbor,
        "declared_avg": round(ticket.declared_avg, 4),
    }


def max_hits(tickets: list[Any]) -> int:
    return max([ticket.hits for ticket in tickets], default=0)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [int(row["max_hits"]) for row in rows]
    return {
        "periods": len(values),
        "avg_max_hits": round(statistics.mean(values), 4) if values else 0.0,
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "exact": {str(value): values.count(value) for value in range(6)},
    }


def config_result(config: Config, train_cases: list[Any], latest_case: Any) -> dict[str, Any]:
    train_rows = evaluate_rows(train_cases, config)
    latest_rows = evaluate_rows([latest_case], config)
    return {
        "config": asdict(config),
        "name": config.name,
        "train_summary": summarize(train_rows),
        "latest": latest_rows[0],
        "train_score": train_score(summarize(train_rows)),
    }


def train_score(summary: dict[str, Any]) -> float:
    return summary["avg_max_hits"] * 10.0 + summary["ge3"] * 1.5 + summary["ge4"] * 3.0


def ticket_signature(ticket: dict[str, Any]) -> str:
    return f"{ticket['source']}|{ticket['variant']}|{ticket['copy_text']}|{ticket['hits']}"


def latest_both_ge4(result: dict[str, Any]) -> bool:
    hits = [int(ticket["hits"]) for ticket in result["latest"]["tickets"]]
    return len(hits) == TOP_TICKETS and min(hits) >= 4


def latest_max_ge4(result: dict[str, Any]) -> bool:
    return int(result["latest"]["max_hits"]) >= 4


def aggregate_robust(results: list[dict[str, Any]]) -> dict[str, Any]:
    both = [result for result in results if latest_both_ge4(result)]
    max4 = [result for result in results if latest_max_ge4(result)]
    return {
        "config_count": len(results),
        "latest_both_ge4_count": len(both),
        "latest_max_ge4_count": len(max4),
        "latest_both_ge4_avg_train": avg_train(both),
        "latest_max_ge4_avg_train": avg_train(max4),
        "both_ge4_ticket_frequency": ticket_frequency(both),
        "max_ge4_ticket_frequency": ticket_frequency(max4),
    }


def avg_train(results: list[dict[str, Any]]) -> float:
    values = [float(result["train_summary"]["avg_max_hits"]) for result in results]
    return round(statistics.mean(values), 4) if values else 0.0


def ticket_frequency(results: list[dict[str, Any]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for result in results:
        for ticket in result["latest"]["tickets"]:
            counter[ticket_signature(ticket)] += 1
    return dict(counter.most_common(12))


def parameter_tables(results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    tables: dict[str, list[dict[str, Any]]] = {}
    for field in Config.__dataclass_fields__:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            grouped[str(result["config"][field])].append(result)
        tables[field] = [parameter_row(value, rows) for value, rows in sorted(grouped.items())]
    return tables


def parameter_row(value: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "value": value,
        "count": len(results),
        "train_avg": avg_train(results),
        "latest_both_ge4": sum(latest_both_ge4(result) for result in results),
        "latest_max_ge4": sum(latest_max_ge4(result) for result in results),
    }


def build_payload(cases: list[Any]) -> dict[str, Any]:
    train_cases = cases[WARMUP_PERIODS:-1]
    latest_case = cases[-1]
    results = [config_result(config, train_cases, latest_case) for config in generate_configs()]
    sorted_by_train = sorted(results, key=lambda row: (-row["train_score"], -row["train_summary"]["avg_max_hits"], row["name"]))
    both = [result for result in results if latest_both_ge4(result)]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "periods": [case.period for case in cases],
        "train_periods": [case.period for case in train_cases],
        "latest_period": latest_case.period,
        "robustness": aggregate_robust(results),
        "top_by_train": sorted_by_train[:TOP_CONFIG_LIMIT],
        "top_train_latest_stats": latest_stats(sorted_by_train[:TRAIN_TOP_LIMIT]),
        "top_both_ge4_by_train": sorted(both, key=lambda row: (-row["train_score"], row["name"]))[:TOP_CONFIG_LIMIT],
        "parameter_tables": parameter_tables(results),
    }


def latest_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(results),
        "latest_both_ge4": sum(latest_both_ge4(result) for result in results),
        "latest_max_ge4": sum(latest_max_ge4(result) for result in results),
        "ticket_frequency": ticket_frequency(results),
    }


def fmt(numbers: list[int] | tuple[int, ...]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def tickets_text(result: dict[str, Any]) -> str:
    return " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in result["latest"]["tickets"])


def render_config_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["| train avg | ge3 | ge4 | latest | config |", "|---:|---:|---:|---|---|"]
    for result in rows:
        summary = result["train_summary"]
        lines.append(
            f"| {summary['avg_max_hits']:.4f} | {summary['ge3']} | {summary['ge4']} | "
            f"{tickets_text(result)} | `{result['name']}` |"
        )
    return lines


def render_parameter_table(name: str, rows: list[dict[str, Any]]) -> list[str]:
    lines = [f"### {name}", "", "| value | count | train avg | latest 4+4 | latest max4 |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['value']} | {row['count']} | {row['train_avg']:.4f} | "
            f"{row['latest_both_ge4']} | {row['latest_max_ge4']} |"
        )
    return lines


def render_summary(payload: dict[str, Any]) -> str:
    robust = payload["robustness"]
    lines = [
        "# Stage163 Dual Channel Sensitivity",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- train_periods: {payload['train_periods'][0]}..{payload['train_periods'][-1]}",
        f"- latest_period: {payload['latest_period']}",
        f"- config_count: {robust['config_count']}",
        f"- latest_both_ge4_count: {robust['latest_both_ge4_count']}",
        f"- latest_max_ge4_count: {robust['latest_max_ge4_count']}",
        f"- top{TRAIN_TOP_LIMIT}_latest_stats: {payload['top_train_latest_stats']}",
        "",
        "## Top By Train Only",
        "",
        *render_config_table(payload["top_by_train"]),
        "",
        "## Top 4+4 Configs By Train Score",
        "",
        *render_config_table(payload["top_both_ge4_by_train"]),
        "",
        "## Stable Ticket Frequency",
        "",
        "```json",
        json.dumps(robust["both_ge4_ticket_frequency"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Parameter Tables",
        "",
    ]
    for name, rows in payload["parameter_tables"].items():
        lines.extend(render_parameter_table(name, rows))
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    stage162 = load_stage162()
    stage155 = stage162.load_stage155()
    cases = stage162.load_cases(stage155)
    payload = build_payload(cases)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
