"""Stage98 - play-stratified search audit for full-80 strategy actions."""

from __future__ import annotations

import argparse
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
from experiments.stage98_play_stratified_search.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v132_stage98_play_stratified_search_20260601"
PRIMARY_RULE_INDEX = 0
PORTFOLIO_TOP_N = 2


@dataclass(frozen=True)
class Stage98Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW


@dataclass(frozen=True)
class Pick:
    play: str
    action: str
    score: float


@dataclass(frozen=True)
class SearchContext:
    cache: s94.StatCache
    rule: s94.Rule
    indices: Mapping[str, Sequence[int]]


@dataclass(frozen=True)
class SelectionBundle:
    global_rows: Sequence[tuple[int, str]]
    per_play: Mapping[str, Sequence[tuple[int, str]]]
    best_play_rows: Sequence[tuple[int, str]]
    overlay_top2: Sequence[tuple[int, tuple[str, ...]]]
    overlay_all: Sequence[tuple[int, tuple[str, ...]]]


@dataclass(frozen=True)
class PayloadInput:
    config: Stage98Config
    data: s88.EvalData
    eval_positions: Sequence[int]
    rule: s94.Rule
    indices: Mapping[str, Sequence[int]]
    selections: SelectionBundle


def run(config: Stage98Config) -> dict[str, Any]:
    data, _ = s90.build_data(config)
    eval_positions = s94.evaluation_positions(data, config)
    cache = s94.build_cache(data)
    rule = s94.rules()[PRIMARY_RULE_INDEX]
    indices = action_indices_by_play(data)
    context = SearchContext(cache, rule, indices)
    selections = build_selections(context, eval_positions)
    payload = payload_for(PayloadInput(config, data, eval_positions, rule, indices, selections))
    write_outputs(payload, config.output_dir)
    return payload


def action_indices_by_play(data: s88.EvalData) -> dict[str, tuple[int, ...]]:
    rows: dict[str, list[int]] = {}
    for idx, action in enumerate(data.actions):
        rows.setdefault(action.strategy.play, []).append(idx)
    return {play: tuple(values) for play, values in sorted(rows.items())}


def build_selections(context: SearchContext, eval_positions: Sequence[int]) -> SelectionBundle:
    global_rows = [(pos, s94.choose_action(context.cache, pos, context.rule)) for pos in eval_positions]
    per_play = {play: select_single_play(context, eval_positions, rows) for play, rows in context.indices.items()}
    best_play_rows = select_best_play(context, eval_positions)
    overlay_top2 = select_overlay(context, eval_positions, PORTFOLIO_TOP_N)
    overlay_all = select_overlay(context, eval_positions, None)
    return SelectionBundle(global_rows, per_play, best_play_rows, overlay_top2, overlay_all)


def select_single_play(
    context: SearchContext,
    eval_positions: Sequence[int],
    indices: Sequence[int],
) -> list[tuple[int, str]]:
    return [(pos, choose_from_indices(context, pos, indices).action) for pos in eval_positions]


def select_best_play(context: SearchContext, eval_positions: Sequence[int]) -> list[tuple[int, str]]:
    rows = []
    for pos in eval_positions:
        picks = positive_play_picks(context, pos)
        rows.append((pos, picks[0].action if picks else "NO_BUY"))
    return rows


def select_overlay(
    context: SearchContext,
    eval_positions: Sequence[int],
    top_n: int | None,
) -> list[tuple[int, tuple[str, ...]]]:
    rows = []
    for pos in eval_positions:
        picks = positive_play_picks(context, pos)
        limited = picks if top_n is None else picks[:top_n]
        rows.append((pos, tuple(pick.action for pick in limited)))
    return rows


def positive_play_picks(context: SearchContext, pos: int) -> list[Pick]:
    picks = [choose_from_indices(context, pos, rows, play=play) for play, rows in context.indices.items()]
    active = [pick for pick in picks if pick.action != "NO_BUY"]
    return sorted(active, key=lambda pick: (-pick.score, pick.play, pick.action))


def choose_from_indices(
    context: SearchContext,
    pos: int,
    indices: Sequence[int],
    *,
    play: str = "",
) -> Pick:
    scores = s94.aggregate(s94.window_scores(context.cache, pos, context.rule.metric), context.rule.aggregator)
    local = np.asarray(tuple(indices), dtype=np.int64)
    best_idx = int(local[int(np.argmax(scores[local]))])
    score = float(scores[best_idx])
    action = context.cache.actions[best_idx] if score > context.rule.threshold else "NO_BUY"
    return Pick(play, action, score)


def payload_for(args: PayloadInput) -> dict[str, Any]:
    portfolios = portfolio_summaries(args.data, args.selections)
    per_play = {play: s88.selection_summary(args.data, rows, f"per_play_{play}") for play, rows in args.selections.per_play.items()}
    return {
        "stage": "stage98_play_stratified_search",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(args.config, args.data, args.rule),
        "data_scope": s88.data_scope(args.data.draws, args.data.period_indices, args.eval_positions),
        "action_inventory": action_inventory(args.data, args.indices),
        "per_play_selectors": per_play,
        "portfolios": portfolios,
        "block_audit": block_audit(args.data, args.selections),
        "hindsight_fixed_by_play": hindsight_fixed_by_play(args.data, args.eval_positions, args.indices),
        "router_diagnostics": router_diagnostics(args.selections),
        "forward_shadow": forward_shadow(args),
        "verdict": verdict(per_play, portfolios),
    }


def config_payload(config: Stage98Config, data: s88.EvalData, rule: s94.Rule) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "ranking_sources": list(s90.RANKING_SOURCES),
        "plays": list(s90.PLAYS),
        "action_count": len(data.actions),
        "windows": list(s94.WINDOWS),
        "rule": rule.__dict__,
    }


def action_inventory(data: s88.EvalData, indices: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    rows = {}
    for play, values in indices.items():
        actions = [data.actions[idx] for idx in values]
        modes: dict[str, int] = {}
        stakes = []
        for action in actions:
            modes[action.strategy.mode] = modes.get(action.strategy.mode, 0) + 1
            stakes.append(action.strategy.ticket_count * s88.BASE_STAKE)
        rows[play] = {
            "actions": len(actions),
            "sources": len({action.source for action in actions}),
            "modes": dict(sorted(modes.items())),
            "avg_stake": round(float(np.mean(stakes)), 4),
        }
    return rows


def portfolio_summaries(data: s88.EvalData, selections: SelectionBundle) -> dict[str, Any]:
    rows = {
        "global_stage94": {**s88.selection_summary(data, selections.global_rows, "global_stage94"), "avg_actions_per_bet": 1.0},
        "router_best_play": {
            **s88.selection_summary(data, selections.best_play_rows, "router_best_play"),
            "avg_actions_per_bet": 1.0,
        },
        "overlay_top2_positive_plays": summarize_multi(data, selections.overlay_top2, "overlay_top2_positive_plays"),
        "overlay_all_positive_plays": summarize_multi(data, selections.overlay_all, "overlay_all_positive_plays"),
    }
    for play in s90.PLAYS:
        filtered = filter_rows_by_play(data, selections.global_rows, play)
        rows[f"global_only_{play}"] = {**s88.selection_summary(data, filtered, f"global_only_{play}"), "avg_actions_per_bet": 1.0}
    return rows


def filter_rows_by_play(data: s88.EvalData, rows: Sequence[tuple[int, str]], play: str) -> list[tuple[int, str]]:
    meta = {action.name: action.strategy.play for action in data.actions}
    return [(pos, action if meta.get(action) == play else "NO_BUY") for pos, action in rows]


def block_audit(data: s88.EvalData, selections: SelectionBundle) -> dict[str, list[dict[str, Any]]]:
    rows = {
        "global_stage94": selections.global_rows,
        "global_only_xuan7": filter_rows_by_play(data, selections.global_rows, "xuan7"),
        "global_only_xuan8": filter_rows_by_play(data, selections.global_rows, "xuan8"),
    }
    return {name: block_rows(data, values) for name, values in rows.items()}


def block_rows(data: s88.EvalData, rows: Sequence[tuple[int, str]]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), 60):
        block = rows[start : start + 60]
        summary = s88.selection_summary(data, block, "block")
        blocks.append({**block_periods(data, block), **summary, "block": len(blocks) + 1})
    return blocks


def block_periods(data: s88.EvalData, rows: Sequence[tuple[int, str]]) -> dict[str, str]:
    first = data.draws[data.period_indices[rows[0][0]]].period
    last = data.draws[data.period_indices[rows[-1][0]]].period
    return {"first_period": first, "last_period": last}


def summarize_multi(data: s88.EvalData, rows: Sequence[tuple[int, Sequence[str]]], name: str) -> dict[str, Any]:
    materialized = s88.empty_series()
    action_counts = []
    for pos, actions in rows:
        active = tuple(action for action in actions if action != "NO_BUY")
        action_counts.append(len(active))
        row = summed_row(data, pos, active)
        for key, value in row.items():
            materialized[key].append(value)
    summary = s88.summarize_rows(materialized)
    avg_actions = float(np.mean([count for count in action_counts if count > 0])) if any(action_counts) else 0.0
    return {"name": name, **summary, "avg_actions_per_bet": round(avg_actions, 6), "selected_top": multi_counts(rows)}


def summed_row(data: s88.EvalData, pos: int, actions: Sequence[str]) -> dict[str, float]:
    row = {key: 0.0 for key in s88.empty_series()}
    for action in actions:
        for key in ("stake", "gross", "net", "net_no_large_top"):
            row[key] += float(data.series[action][key][pos])
        row["best_hits"] = max(row["best_hits"], float(data.series[action]["best_hits"][pos]))
    return row


def multi_counts(rows: Sequence[tuple[int, Sequence[str]]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for _, actions in rows:
        for action in actions:
            counts[action] = counts.get(action, 0) + 1
    return [{"action": key, "count": value} for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:12]]


def hindsight_fixed_by_play(
    data: s88.EvalData,
    eval_positions: Sequence[int],
    indices: Mapping[str, Sequence[int]],
) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for play, values in indices.items():
        rows = [fixed_row(data, eval_positions, data.actions[idx].name) for idx in values]
        out[play] = sorted(rows, key=lambda row: (-float(row["no_large_top_roi"]), -float(row["total_net"])))[:5]
    return out


def fixed_row(data: s88.EvalData, positions: Sequence[int], action: str) -> dict[str, Any]:
    return {"action": action, **s88.fixed_action_summary(data, positions, action)}


def router_diagnostics(selections: SelectionBundle) -> dict[str, Any]:
    total = len(selections.global_rows)
    matches = sum(1 for left, right in zip(selections.global_rows, selections.best_play_rows) if left[1] == right[1])
    mismatches = sum(1 for left, right in zip(selections.global_rows, selections.best_play_rows) if left[1] != right[1] and left[1] != "NO_BUY")
    return {
        "global_vs_best_play_match_rate": round(matches / max(total, 1), 6),
        "global_non_buy_mismatches": mismatches,
    }


def forward_shadow(args: PayloadInput) -> dict[str, Any]:
    cache = s94.build_cache(args.data)
    context = SearchContext(cache, args.rule, args.indices)
    rankings = s88.ranking_sources(args.data.matrix, args.data.cumulative, len(args.data.draws))
    pos = len(args.data.period_indices)
    global_action = s94.choose_action(cache, pos, args.rule)
    rows = {"global_stage94": s88.forward_action_payload(args.data, rankings, global_action)}
    for play in s90.PLAYS:
        action = global_action if action_matches_play(args.data, global_action, play) else "NO_BUY"
        rows[f"global_only_{play}"] = s88.forward_action_payload(args.data, rankings, action)
    for play, values in args.indices.items():
        action = choose_from_indices(context, pos, values, play=play).action
        rows[f"per_play_{play}"] = s88.forward_action_payload(args.data, rankings, action)
    return {"target": s88.load_target(args.config.predict_path), "selectors": rows}


def action_matches_play(data: s88.EvalData, action: str, play: str) -> bool:
    if action == "NO_BUY":
        return False
    return next(item.strategy.play for item in data.actions if item.name == action) == play


def verdict(per_play: Mapping[str, Mapping[str, Any]], portfolios: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best_play = max(per_play.values(), key=lambda row: (float(row["total_net"]), float(row["no_large_top_roi"])))
    best_portfolio = max(portfolios.values(), key=lambda row: (float(row["total_net"]), float(row["no_large_top_roi"])))
    global_row = portfolios["global_stage94"]
    split_helped = float(best_portfolio["total_net"]) > float(global_row["total_net"])
    return {
        "best_per_play": best_play["name"],
        "best_portfolio": best_portfolio["name"],
        "split_search_helped": bool(split_helped),
        "recommendation": recommendation(best_play, best_portfolio, global_row),
    }


def recommendation(best_play: Mapping[str, Any], best_portfolio: Mapping[str, Any], global_row: Mapping[str, Any]) -> str:
    if float(best_portfolio["total_net"]) > float(global_row["total_net"]):
        return "play split found an additive portfolio candidate; keep it shadowed until block risk is audited"
    if best_play["name"] != "per_play_xuan7" and float(best_play["total_net"]) > 0.0:
        return "non-xuan7 has isolated signal, but portfolio routing did not beat the global selector"
    return "global Stage94 remains the main router; play split is diagnostic rather than promotable"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage98_play_stratified_search_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage98_play_stratified_search_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage98Config:
    return Stage98Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
