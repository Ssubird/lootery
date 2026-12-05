"""Stage103 - budgeted multi-action portfolio audit.

Stage100 chooses one yield action and one jackpot action.  This stage tests the
natural next question: if the action library contains many legal strategies, can
we buy several actions per period under an explicit ticket budget?
"""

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

from co_data_mingpan.constants import BASE_STAKE
from co_data_mingpan.evaluation.roi import evaluate_tickets
from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage94_window_bagged_strategy import run as s94
from experiments.stage100_dual_model_xuan10_search import run as s100
from experiments.stage103_multi_action_portfolio.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v137_stage103_multi_action_portfolio_20260601"
YIELD_RULE = s94.rules()[s100.PRIMARY_RULE_INDEX]
JACKPOT_RULE = s100.JackpotRule("jackpot_tail_max_t+0.20", "tail", "max", 0.20)
BLOCK_SIZE = 60
DETAIL_POLICIES = (
    "single_dual_model",
    "yield_top_budget5",
    "yield_top_budget10",
    "yield_one_per_play_budget20",
    "mix_yield_jackpot_budget20",
    "jackpot_tail_budget20",
)


@dataclass(frozen=True)
class Stage103Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s100.s90.TRAIN_WINDOW


@dataclass(frozen=True)
class PolicySpec:
    name: str
    family: str
    budget_tickets: int
    max_actions: int
    one_per_play: bool = False


@dataclass(frozen=True)
class Candidate:
    action: str
    play: str
    tickets: int
    yield_score: float
    jackpot_score: float


@dataclass(frozen=True)
class PeriodResult:
    pos: int
    period: str
    actions: tuple[str, ...]
    row: Mapping[str, float]
    tickets: Mapping[str, tuple[tuple[int, ...], ...]]
    hit_numbers: Mapping[str, tuple[tuple[int, ...], ...]]


def run(config: Stage103Config) -> dict[str, Any]:
    with s100.full_play_space():
        context = build_context(config)
        policies = policy_specs()
        results = {policy.name: evaluate_policy(context, policy) for policy in policies}
        payload = payload_for(config, context, policies, results)
    write_outputs(payload, config.output_dir)
    return payload


def build_context(config: Stage103Config) -> s100.StageContext:
    data, _ = s100.s90.build_data(config)
    return s100.StageContext(
        config=config,
        data=data,
        eval_positions=s94.evaluation_positions(data, config),
        indices=s100.s98.action_indices_by_play(data),
        stat_cache=s94.build_cache(data),
        tail_cache=s100.build_tail_cache(data),
        yield_rule=YIELD_RULE,
    )


def policy_specs() -> tuple[PolicySpec, ...]:
    return (
        PolicySpec("single_dual_model", "dual_current", 2, 2),
        PolicySpec("yield_top_budget5", "yield_score", 5, 5),
        PolicySpec("yield_top_budget10", "yield_score", 10, 8),
        PolicySpec("yield_top_budget20", "yield_score", 20, 10),
        PolicySpec("yield_one_per_play_budget20", "yield_score", 20, 9, one_per_play=True),
        PolicySpec("jackpot_tail_budget10", "jackpot_tail", 10, 6),
        PolicySpec("jackpot_tail_budget20", "jackpot_tail", 20, 8),
        PolicySpec("mix_yield_jackpot_budget20", "mixed", 20, 10),
    )


def evaluate_policy(context: s100.StageContext, policy: PolicySpec) -> tuple[PeriodResult, ...]:
    rows = []
    for pos in context.eval_positions:
        actions = select_actions(context, policy, pos)
        rows.append(period_result(context, pos, actions))
    return tuple(rows)


def select_actions(context: s100.StageContext, policy: PolicySpec, pos: int) -> tuple[str, ...]:
    if policy.family == "dual_current":
        return dual_model_actions(context, pos)
    candidates = candidate_list(context, pos)
    if policy.family == "yield_score":
        ranked = sorted(candidates, key=lambda row: (-row.yield_score, row.tickets, row.action))
        return budget_pick(ranked, policy, lambda row: row.yield_score > YIELD_RULE.threshold)
    if policy.family == "jackpot_tail":
        ranked = sorted(candidates, key=lambda row: (-row.jackpot_score, row.tickets, row.action))
        return budget_pick(ranked, policy, lambda row: row.jackpot_score > JACKPOT_RULE.threshold)
    if policy.family == "mixed":
        return mixed_pick(candidates, policy)
    raise ValueError(f"unknown policy family: {policy.family}")


def dual_model_actions(context: s100.StageContext, pos: int) -> tuple[str, ...]:
    yield_action = s94.choose_action(context.stat_cache, pos, YIELD_RULE)
    if yield_action != "NO_BUY" and s100.action_play(context.data, yield_action) != "xuan7":
        yield_action = "NO_BUY"
    request = s100.JackpotPickRequest(pos, context.indices["xuan5"], JACKPOT_RULE)
    jackpot_action = s100.choose_jackpot_action(context, request)
    return tuple(dict.fromkeys(action for action in (yield_action, jackpot_action) if action != "NO_BUY"))


def candidate_list(context: s100.StageContext, pos: int) -> tuple[Candidate, ...]:
    yield_scores = s94.aggregate(s94.window_scores(context.stat_cache, pos, YIELD_RULE.metric), YIELD_RULE.aggregator)
    jackpot_scores = s100.jackpot_scores(context.tail_cache, pos, JACKPOT_RULE)
    rows = []
    for index, action in enumerate(context.data.actions):
        rows.append(Candidate(action.name, action.strategy.play, action.strategy.ticket_count, float(yield_scores[index]), float(jackpot_scores[index])))
    return tuple(rows)


def budget_pick(candidates: Sequence[Candidate], policy: PolicySpec, keep: Any) -> tuple[str, ...]:
    selected: list[str] = []
    used_plays: set[str] = set()
    remaining = policy.budget_tickets
    for row in candidates:
        if len(selected) >= policy.max_actions or row.tickets > remaining or not keep(row):
            continue
        if policy.one_per_play and row.play in used_plays:
            continue
        selected.append(row.action)
        used_plays.add(row.play)
        remaining -= row.tickets
    return tuple(selected)


def mixed_pick(candidates: Sequence[Candidate], policy: PolicySpec) -> tuple[str, ...]:
    yield_rank = sorted(candidates, key=lambda row: (-row.yield_score, row.tickets, row.action))
    jackpot_rank = sorted(candidates, key=lambda row: (-row.jackpot_score, row.tickets, row.action))
    merged = interleave(yield_rank, jackpot_rank)
    return budget_pick(merged, policy, lambda row: row.yield_score > YIELD_RULE.threshold or row.jackpot_score > JACKPOT_RULE.threshold)


def interleave(left: Sequence[Candidate], right: Sequence[Candidate]) -> tuple[Candidate, ...]:
    out: list[Candidate] = []
    seen: set[str] = set()
    for pair in zip(left, right):
        for row in pair:
            if row.action not in seen:
                out.append(row)
                seen.add(row.action)
    return tuple(out)


def period_result(context: s100.StageContext, pos: int, actions: Sequence[str]) -> PeriodResult:
    draw_index = context.data.period_indices[pos]
    draw = context.data.draws[draw_index]
    rankings = s88.ranking_sources(context.data.matrix, context.data.cumulative, draw_index)
    tickets = grouped_tickets(context.data, rankings, actions)
    row = evaluate_grouped_tickets(tickets, draw.numbers)
    hits = hit_numbers_by_ticket(tickets, draw.numbers)
    return PeriodResult(pos, draw.period, tuple(actions), row, tickets, hits)


def grouped_tickets(
    data: s88.EvalData,
    rankings: Mapping[str, Sequence[int]],
    actions: Sequence[str],
) -> dict[str, tuple[tuple[int, ...], ...]]:
    grouped: dict[str, set[tuple[int, ...]]] = {}
    for action_name in actions:
        action = next(item for item in data.actions if item.name == action_name)
        tickets = s88.build_tickets(rankings[action.source], action.strategy)
        grouped.setdefault(action.strategy.play, set()).update(tuple(ticket) for ticket in tickets)
    return {play: tuple(sorted(values)) for play, values in grouped.items()}


def evaluate_grouped_tickets(tickets: Mapping[str, Sequence[Sequence[int]]], actual: frozenset[int]) -> dict[str, float]:
    row = {key: 0.0 for key in s88.empty_series()}
    for play, play_tickets in tickets.items():
        ev = evaluate_tickets(play_tickets, actual, play=play, multiplier=1)
        large = s88.large_top_gross(play_tickets, actual, play)
        row["stake"] += float(ev.stake)
        row["gross"] += float(ev.gross_prize)
        row["net"] += float(ev.net_profit)
        row["net_no_large_top"] += float(ev.gross_prize - large - ev.stake)
        row["best_hits"] = max(row["best_hits"], max((len(set(ticket) & actual) for ticket in play_tickets), default=0))
    return row


def hit_numbers_by_ticket(
    tickets: Mapping[str, Sequence[Sequence[int]]],
    actual: frozenset[int],
) -> dict[str, tuple[tuple[int, ...], ...]]:
    return {
        play: tuple(tuple(sorted(set(ticket) & actual)) for ticket in play_tickets)
        for play, play_tickets in tickets.items()
    }


def payload_for(
    config: Stage103Config,
    context: s100.StageContext,
    policies: Sequence[PolicySpec],
    results: Mapping[str, Sequence[PeriodResult]],
) -> dict[str, Any]:
    summaries = {name: summary_for(rows, name) for name, rows in results.items()}
    return {
        "stage": "stage103_multi_action_portfolio",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config, context, policies),
        "data_scope": s88.data_scope(context.data.draws, context.data.period_indices, context.eval_positions),
        "portfolio_metrics": summaries,
        "block_audit": {name: block_rows(rows) for name, rows in results.items()},
        "forward_portfolios": forward_portfolios(context, policies),
        "period_details": details_payload(results),
        "verdict": verdict(summaries),
    }


def config_payload(config: Stage103Config, context: s100.StageContext, policies: Sequence[PolicySpec]) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "action_count": len(context.data.actions),
        "plays": list(s100.FULL_PLAYS),
        "yield_rule": YIELD_RULE.__dict__,
        "jackpot_rule": JACKPOT_RULE.__dict__,
        "policies": [policy.__dict__ for policy in policies],
        "ticket_dedup": "dedupe exact tickets within each play before ROI evaluation",
    }


def summary_for(rows: Sequence[PeriodResult], name: str) -> dict[str, Any]:
    series = {key: [float(row.row[key]) for row in rows] for key in s88.empty_series()}
    summary = s88.summarize_rows(series)
    action_counts = np.asarray([len(row.actions) for row in rows], dtype=np.float64)
    ticket_counts = np.asarray([sum(len(values) for values in row.tickets.values()) for row in rows], dtype=np.float64)
    return {
        "name": name,
        **summary,
        "avg_actions_active": round(float(action_counts[action_counts > 0].mean()), 6) if np.any(action_counts > 0) else 0.0,
        "avg_tickets_active": round(float(ticket_counts[ticket_counts > 0].mean()), 6) if np.any(ticket_counts > 0) else 0.0,
        "max_tickets": int(ticket_counts.max(initial=0.0)),
        "ge4_periods": int(np.sum(np.asarray(series["best_hits"]) >= 4)),
        "ge5_periods": int(np.sum(np.asarray(series["best_hits"]) >= 5)),
    }


def block_rows(rows: Sequence[PeriodResult]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), BLOCK_SIZE):
        chunk = rows[start : start + BLOCK_SIZE]
        blocks.append({**summary_for(chunk, "block"), "block": len(blocks) + 1, "first_period": chunk[0].period, "last_period": chunk[-1].period})
    return blocks


def forward_portfolios(context: s100.StageContext, policies: Sequence[PolicySpec]) -> dict[str, Any]:
    pos = len(context.data.period_indices)
    target = s88.load_target(context.config.predict_path)
    rankings = s88.ranking_sources(context.data.matrix, context.data.cumulative, len(context.data.draws))
    rows = {}
    for policy in policies:
        actions = select_actions(context, policy, pos)
        tickets = grouped_tickets(context.data, rankings, actions)
        rows[policy.name] = forward_payload(actions, tickets)
    return {"target": target, "portfolios": rows}


def forward_payload(actions: Sequence[str], tickets: Mapping[str, Sequence[Sequence[int]]]) -> dict[str, Any]:
    ticket_count = sum(len(values) for values in tickets.values())
    return {
        "actions": list(actions),
        "ticket_count": ticket_count,
        "stake": float(ticket_count * BASE_STAKE),
        "tickets_by_play": {play: [list(ticket) for ticket in values] for play, values in tickets.items()},
    }


def details_payload(results: Mapping[str, Sequence[PeriodResult]]) -> list[dict[str, Any]]:
    rows = []
    for name in DETAIL_POLICIES:
        for row in results[name]:
            rows.append(detail_row(name, row))
    return rows


def detail_row(policy: str, row: PeriodResult) -> dict[str, Any]:
    return {
        "policy": policy,
        "period": row.period,
        "actions": list(row.actions),
        "stake": row.row["stake"],
        "net": row.row["net"],
        "net_no_large_top": row.row["net_no_large_top"],
        "best_hits": row.row["best_hits"],
        "ticket_count": sum(len(values) for values in row.tickets.values()),
        "hit_numbers": {play: [list(values) for values in tickets] for play, tickets in row.hit_numbers.items()},
    }


def verdict(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(summaries.values(), key=lambda row: (float(row["total_net_no_large_top"]), float(row["total_net"])))
    single = summaries["single_dual_model"]
    return {
        "production_allowed": False,
        "best_no_large_top_policy": best["name"],
        "best_no_large_top_roi": best["no_large_top_roi"],
        "best_total_net_no_large_top": best["total_net_no_large_top"],
        "beat_single_dual_no_large_top": bool(float(best["total_net_no_large_top"]) > float(single["total_net_no_large_top"])),
        "recommendation": recommendation(best),
    }


def recommendation(best: Mapping[str, Any]) -> str:
    if float(best["total_net_no_large_top"]) > 0.0:
        return "multi-action portfolio has a positive no-large-top slice; keep shadow until max-of-N and block concentration are audited"
    return "multi-action portfolios did not overcome negative EV; use only for transparent budgeted coverage experiments"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage103_multi_action_portfolio_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "stage103_multi_action_portfolio_summary.md").write_text(markdown(payload), encoding="utf-8")
    write_details_csv(payload, output_dir / "stage103_period_details.csv")


def write_details_csv(payload: Mapping[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ("policy", "period", "stake", "net", "net_no_large_top", "best_hits", "ticket_count", "actions", "hit_numbers")
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in payload["period_details"]:
            writer.writerow({**row, "actions": " | ".join(row["actions"]), "hit_numbers": json.dumps(row["hit_numbers"], ensure_ascii=False)})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage103Config:
    return Stage103Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
