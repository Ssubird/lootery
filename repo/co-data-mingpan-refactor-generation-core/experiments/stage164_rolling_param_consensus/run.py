#!/usr/bin/env python3
"""Stage164: walk-forward consensus over sensitivity-grid parameter configs."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STAGE162_RUN = ROOT / "experiments" / "stage162_repeat_offset_dual_channel" / "run.py"
STAGE163_RUN = ROOT / "experiments" / "stage163_dual_channel_sensitivity" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage164_rolling_param_consensus"
REPORT_PATH = STAGE_DIR / "rolling_param_consensus.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

BASE_WARMUP_PERIODS = 8
MIN_TRAIN_PERIODS = 4
TOP_K_VALUES = (20, 50, 100)
RECENT_LIMIT = 8
VOTE_WEIGHT = 1000.0
AVG_SCORE_WEIGHT = 0.01


@dataclass(frozen=True)
class ConfigScore:
    config: Any
    name: str
    train_score: float
    train_avg: float
    ge3: int
    ge4: int


@dataclass(frozen=True)
class TicketVote:
    ticket: Any
    votes: int
    avg_train_score: float
    best_train_score: float

    @property
    def score(self) -> float:
        return self.votes * VOTE_WEIGHT + self.avg_train_score * AVG_SCORE_WEIGHT + self.best_train_score * AVG_SCORE_WEIGHT


@dataclass(frozen=True)
class RuntimeContext:
    stage162: Any
    stage163: Any
    configs: list[Any]
    cases: list[Any]


@dataclass(frozen=True)
class TargetContext:
    stage163: Any
    target: Any
    ranked: list[ConfigScore]


@dataclass
class SelectionState:
    tickets: list[TicketVote]
    used_sources: set[str]
    used_numbers: set[tuple[int, ...]]


Selector = Callable[[Any, list[ConfigScore]], list[TicketVote]]


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_cases(stage162: Any) -> list[Any]:
    stage155 = stage162.load_stage155()
    return stage162.load_cases(stage155)


def rank_configs(stage163: Any, configs: list[Any], train_cases: list[Any]) -> list[ConfigScore]:
    rows = []
    for config in configs:
        summary = stage163.summarize(stage163.evaluate_rows(train_cases, config))
        rows.append(
            ConfigScore(
                config=config,
                name=config.name,
                train_score=stage163.train_score(summary),
                train_avg=float(summary["avg_max_hits"]),
                ge3=int(summary["ge3"]),
                ge4=int(summary["ge4"]),
            )
        )
    return sorted(rows, key=lambda row: (-row.train_score, -row.train_avg, row.name))


def ticket_key(ticket: Any) -> tuple[str, str, tuple[int, ...]]:
    return (str(ticket.source), str(ticket.variant), tuple(ticket.numbers))


def consensus_select(context: TargetContext, top_k: int) -> list[TicketVote]:
    vote_rows: dict[tuple[str, str, tuple[int, ...]], list[ConfigScore]] = defaultdict(list)
    ticket_by_key: dict[tuple[str, str, tuple[int, ...]], Any] = {}
    for row in context.ranked[:top_k]:
        for ticket in context.stage163.select_dual(context.target, row.config):
            key = ticket_key(ticket)
            vote_rows[key].append(row)
            ticket_by_key[key] = ticket
    votes = [build_vote(ticket_by_key[key], rows) for key, rows in vote_rows.items()]
    return choose_distinct(votes)


def build_vote(ticket: Any, rows: list[ConfigScore]) -> TicketVote:
    scores = [row.train_score for row in rows]
    return TicketVote(ticket, len(rows), statistics.mean(scores), max(scores))


def choose_distinct(votes: list[TicketVote]) -> list[TicketVote]:
    state = SelectionState([], set(), set())
    for vote in sorted(votes, key=lambda item: (-item.score, item.ticket.source, item.ticket.variant)):
        if vote.ticket.source in state.used_sources or vote.ticket.numbers in state.used_numbers:
            continue
        state.tickets.append(vote)
        state.used_sources.add(vote.ticket.source)
        state.used_numbers.add(vote.ticket.numbers)
        if len(state.tickets) == 2:
            return state.tickets
    return state.tickets


def top_config_select(stage163: Any, target: Any, ranked: list[ConfigScore]) -> list[TicketVote]:
    top = ranked[0]
    tickets = stage163.select_dual(target, top.config)
    return [TicketVote(ticket, 1, top.train_score, top.train_score) for ticket in tickets]


def fixed_select(stage162: Any, target: Any, name: str) -> list[TicketVote]:
    selectors = {
        "fixed_stage162": stage162.select_repeat_offset,
        "avg_base_top2": stage162.select_avg_base_top2,
    }
    return [TicketVote(ticket, 1, 0.0, 0.0) for ticket in selectors[name](target)]


def evaluate_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"summary": summarize(rows), "rows": rows}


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


def ticket_payload(vote: TicketVote) -> dict[str, Any]:
    ticket = vote.ticket
    return {
        "source": ticket.source,
        "variant": ticket.variant,
        "copy_text": fmt(ticket.numbers),
        "hits": int(ticket.hits),
        "votes": int(vote.votes),
        "avg_train_score": round(float(vote.avg_train_score), 4),
        "best_train_score": round(float(vote.best_train_score), 4),
        "ticket_prev_overlap": int(ticket.ticket_prev_overlap),
        "ticket_prev_neighbor": int(ticket.ticket_prev_neighbor),
    }


def result_row(period: str, votes: list[TicketVote], ranked: list[ConfigScore]) -> dict[str, Any]:
    tickets = [ticket_payload(vote) for vote in votes]
    return {
        "period": period,
        "tickets": tickets,
        "max_hits": max([ticket["hits"] for ticket in tickets], default=0),
        "top_config": ranked[0].name,
        "top_train_avg": round(ranked[0].train_avg, 4),
        "top_train_ge3": ranked[0].ge3,
        "top_train_ge4": ranked[0].ge4,
    }


def build_rows(runtime: RuntimeContext) -> dict[str, list[dict[str, Any]]]:
    strategy_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    start_index = BASE_WARMUP_PERIODS + MIN_TRAIN_PERIODS
    for index in range(start_index, len(runtime.cases)):
        train_cases = runtime.cases[BASE_WARMUP_PERIODS:index]
        target = runtime.cases[index]
        ranked = rank_configs(runtime.stage163, runtime.configs, train_cases)
        target_context = TargetContext(runtime.stage163, target, ranked)
        add_consensus_rows(strategy_rows, target_context)
        for name in ("fixed_stage162", "avg_base_top2"):
            strategy_rows[name].append(result_row(target.period, fixed_select(runtime.stage162, target, name), ranked))
        strategy_rows["top1_config"].append(result_row(target.period, top_config_select(runtime.stage163, target, ranked), ranked))
    return dict(strategy_rows)


def add_consensus_rows(rows: dict[str, list[dict[str, Any]]], context: TargetContext) -> None:
    for top_k in TOP_K_VALUES:
        name = f"top{top_k}_consensus"
        rows[name].append(result_row(context.target.period, consensus_select(context, top_k), context.ranked))


def build_payload(stage162: Any, stage163: Any) -> dict[str, Any]:
    cases = load_cases(stage162)
    configs = stage163.generate_configs()
    runtime = RuntimeContext(stage162, stage163, configs, cases)
    rows = build_rows(runtime)
    strategies = {name: evaluate_strategy(strategy_rows) for name, strategy_rows in rows.items()}
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "periods": [case.period for case in cases],
        "test_periods": [row["period"] for row in next(iter(rows.values()))],
        "config_count": len(configs),
        "strategies": strategies,
        "vote_diagnostics": vote_diagnostics(strategies),
    }


def vote_diagnostics(strategies: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, result in strategies.items():
        latest = result["rows"][-1]
        out[name] = {
            "latest": ticket_text(latest),
            "latest_max_hits": latest["max_hits"],
            "source_variant_frequency": source_variant_frequency(result["rows"]),
        }
    return out


def source_variant_frequency(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in rows:
        for ticket in row["tickets"]:
            counter[f"{ticket['source']}|{ticket['variant']}"] += 1
    return dict(counter.most_common(12))


def strategy_rank(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    items = list(payload["strategies"].items())
    return sorted(items, key=lambda item: (-item[1]["summary"]["avg_max_hits"], -item[1]["summary"]["ge4"], item[0]))


def ticket_text(row: dict[str, Any]) -> str:
    return " / ".join(
        f"{ticket['copy_text']}({ticket['hits']};v{ticket['votes']})" for ticket in row["tickets"]
    )


def fmt(numbers: list[int] | tuple[int, ...]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage164 Rolling Param Consensus",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- test_periods: {payload['test_periods'][0]}..{payload['test_periods'][-1]}",
        f"- config_count: {payload['config_count']}",
        "",
        "## Strategy Ranking",
        "",
        "| strategy | avg | ge3 | ge4 | latest tickets |",
        "|---|---:|---:|---:|---|",
    ]
    for name, result in strategy_rank(payload):
        summary = result["summary"]
        lines.append(
            f"| {name} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | "
            f"{summary['ge4']} | {ticket_text(result['rows'][-1])} |"
        )
    lines.extend(["", "## Recent Rows", "", "| period | top50 consensus | fixed stage162 | avg base |", "|---|---|---|---|"])
    top50 = payload["strategies"]["top50_consensus"]["rows"]
    fixed = payload["strategies"]["fixed_stage162"]["rows"]
    avg = payload["strategies"]["avg_base_top2"]["rows"]
    for top_row, fixed_row, avg_row in list(zip(top50, fixed, avg))[-RECENT_LIMIT:]:
        lines.append(f"| {top_row['period']} | {ticket_text(top_row)} | {ticket_text(fixed_row)} | {ticket_text(avg_row)} |")
    lines.extend(["", "## Vote Diagnostics", "", "```json"])
    lines.append(json.dumps(payload["vote_diagnostics"], ensure_ascii=False, indent=2))
    lines.extend(["```"])
    return "\n".join(lines) + "\n"


def main() -> int:
    stage162 = load_module("stage162_repeat_offset_dual_channel", STAGE162_RUN)
    stage163 = load_module("stage163_dual_channel_sensitivity", STAGE163_RUN)
    payload = build_payload(stage162, stage163)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
