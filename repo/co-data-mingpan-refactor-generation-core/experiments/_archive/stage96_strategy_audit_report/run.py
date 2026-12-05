"""Stage96 - detailed per-period audit for the current strategy mainline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage90_deep_bigplay_strategy import run as s90
from experiments.stage94_window_bagged_strategy import run as s94
from experiments.stage96_strategy_audit_report.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v130_stage96_strategy_audit_report_20260601"


@dataclass(frozen=True)
class Stage96Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW


@dataclass(frozen=True)
class ReportInput:
    config: Stage96Config
    data: s88.EvalData
    eval_positions: Sequence[int]
    rule: s94.Rule
    selected: Sequence[tuple[int, str]]
    period_rows: Sequence[Mapping[str, Any]]


def run(config: Stage96Config) -> dict[str, Any]:
    data, _ = s90.build_data(config)
    cache = s94.build_cache(data)
    eval_positions = s94.evaluation_positions(data, config)
    rule = s94.rules()[0]
    selected = [(pos, s94.choose_action(cache, pos, rule)) for pos in eval_positions]
    period_rows = [audit_period(data, pos, action) for pos, action in selected]
    payload = payload_for(ReportInput(config, data, eval_positions, rule, selected, period_rows))
    write_outputs(payload, config.output_dir)
    return payload


def audit_period(data: s88.EvalData, pos: int, action_name: str) -> dict[str, Any]:
    draw_index = data.period_indices[pos]
    actual = sorted(data.draws[draw_index].numbers)
    if action_name == "NO_BUY":
        return no_buy_row(data, draw_index, actual)
    action = action_by_name(data, action_name)
    rankings = s88.ranking_sources(data.matrix, data.cumulative, draw_index)
    tickets = s88.build_tickets(rankings[action.source], action.strategy)
    ticket_rows = ticket_details(tickets, data.draws[draw_index].numbers, action.strategy.play)
    series = data.series[action_name]
    return {
        "period": data.draws[draw_index].period,
        "date": data.draws[draw_index].date,
        "action": action_name,
        "source": action.source,
        "play": action.strategy.play,
        "mode": action.strategy.mode,
        "strategy": action.strategy.name,
        "tickets": [list(ticket) for ticket in tickets],
        "ticket_results": ticket_rows,
        "actual_numbers": actual,
        "stake": float(series["stake"][pos]),
        "gross": float(series["gross"][pos]),
        "net": float(series["net"][pos]),
        "net_no_large_top": float(series["net_no_large_top"][pos]),
        "best_hits": int(series["best_hits"][pos]),
        "cumulative_net": 0.0,
    }


def no_buy_row(data: s88.EvalData, draw_index: int, actual: Sequence[int]) -> dict[str, Any]:
    return {
        "period": data.draws[draw_index].period,
        "date": data.draws[draw_index].date,
        "action": "NO_BUY",
        "source": None,
        "play": None,
        "mode": None,
        "strategy": None,
        "tickets": [],
        "ticket_results": [],
        "actual_numbers": list(actual),
        "stake": 0.0,
        "gross": 0.0,
        "net": 0.0,
        "net_no_large_top": 0.0,
        "best_hits": 0,
        "cumulative_net": 0.0,
    }


def ticket_details(tickets: Sequence[Sequence[int]], actual: frozenset[int], play: str) -> list[dict[str, Any]]:
    rows = []
    for ticket in tickets:
        hits = len(set(ticket) & actual)
        rows.append({"ticket": list(ticket), "hits": hits, "prize": float(s88.prize_for_hits(play, hits))})
    return rows


def action_by_name(data: s88.EvalData, action_name: str) -> s88.ActionSpec:
    return next(action for action in data.actions if action.name == action_name)


def payload_for(report: ReportInput) -> dict[str, Any]:
    rows = with_cumulative(report.period_rows)
    summary = s88.selection_summary(report.data, report.selected, report.rule.name)
    return {
        "stage": "stage96_strategy_audit_report",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "strategy": strategy_payload(report.rule),
        "config": config_payload(report.config),
        "data_scope": s88.data_scope(report.data.draws, report.data.period_indices, report.eval_positions),
        "summary": summary,
        "period_audit": rows,
        "forward_shadow": forward_shadow(report.config, report.data),
        "search_space_notes": search_space_notes(),
        "large_prize_policy": large_prize_policy(),
    }


def with_cumulative(period_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    total = 0.0
    rows = []
    for row in period_rows:
        item = dict(row)
        total += float(item["net"])
        item["cumulative_net"] = round(total, 4)
        rows.append(item)
    return rows


def strategy_payload(rule: s94.Rule) -> dict[str, Any]:
    return {"name": rule.name, "metric": rule.metric, "aggregator": rule.aggregator, "threshold": rule.threshold}


def config_payload(config: Stage96Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "eval_periods": config.eval_periods,
        "windows": list(s94.WINDOWS),
    }


def forward_shadow(config: Stage96Config, data: s88.EvalData) -> dict[str, Any]:
    cache = s94.build_cache(data)
    rule = s94.rules()[0]
    action_name = s94.choose_action(cache, len(data.period_indices), rule)
    rankings = s88.ranking_sources(data.matrix, data.cumulative, len(data.draws))
    return {**s88.forward_action_payload(data, rankings, action_name), "target": s88.load_target(config.predict_path)}


def search_space_notes() -> dict[str, Any]:
    return {
        "policy": "coarse-to-fine; generate legal action families first, select by robust rolling evidence",
        "risk": "wide max-of-N search can inflate hindsight ROI; report random null and per-period audit",
        "current_scope": "full80 ranking sources with xuan3/xuan4/xuan7/xuan8 strategy families",
    }


def large_prize_policy() -> dict[str, Any]:
    return {
        "training_target": "primary buy decision uses net_no_large_top",
        "tail_handling": "large-prize raw net is tracked as a separate diagnostic head or shadow metric",
        "reason": "one large win can dominate raw ROI and destabilize selection",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage96_strategy_audit_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage96_strategy_audit_report.md").write_text(markdown(payload), encoding="utf-8")
    write_csv(payload["period_audit"], output_dir / "stage96_period_audit.csv")


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    fields = ["period", "date", "action", "stake", "gross", "net", "net_no_large_top", "best_hits", "cumulative_net"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage96Config:
    return Stage96Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "summary": payload["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
