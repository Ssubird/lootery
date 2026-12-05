"""Stage99 - expanded play-space search including xuan5."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage90_deep_bigplay_strategy import run as s90
from experiments.stage94_window_bagged_strategy import run as s94
from experiments.stage98_play_stratified_search import run as s98
from experiments.stage99_expanded_play_search.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v133_stage99_expanded_play_search_20260601"
EXPANDED_PLAYS = ("xuan2", "xuan3", "xuan4", "xuan5", "xuan6", "xuan7", "xuan8")
PRIMARY_RULE_INDEX = 0
XUAN5_RAW_THRESHOLDS = (-0.2, 0.0, 0.05, 0.10, 0.20, 0.40)
XUAN5_RAW_AGGREGATORS = ("q25", "mean", "max")


@dataclass(frozen=True)
class Stage99Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW


@dataclass(frozen=True)
class Stage99PayloadInput:
    payload: Mapping[str, Any]
    data: s88.EvalData
    eval_positions: Sequence[int]
    selections: s98.SelectionBundle
    config: Stage99Config


@dataclass(frozen=True)
class Xuan5RawContext:
    data: s88.EvalData
    positions: Sequence[int]
    cache: s94.StatCache
    indices: Sequence[int]


@dataclass(frozen=True)
class VerdictSignal:
    split_helped: bool
    xuan5_net: float
    xuan5_route_net: float
    xuan5_raw_net: float


@contextmanager
def expanded_play_space() -> Iterator[None]:
    old_plays = s90.PLAYS
    try:
        s90.PLAYS = EXPANDED_PLAYS
        yield
    finally:
        s90.PLAYS = old_plays


def run(config: Stage99Config) -> dict[str, Any]:
    with expanded_play_space():
        data, _ = s90.build_data(config)
        eval_positions = s94.evaluation_positions(data, config)
        rule = s94.rules()[PRIMARY_RULE_INDEX]
        indices = s98.action_indices_by_play(data)
        context = s98.SearchContext(s94.build_cache(data), rule, indices)
        selections = s98.build_selections(context, eval_positions)
        payload = s98.payload_for(s98.PayloadInput(config, data, eval_positions, rule, indices, selections))
        payload = stage99_payload(Stage99PayloadInput(payload, data, eval_positions, selections, config))
    write_outputs(payload, config.output_dir)
    return payload


def stage99_payload(args: Stage99PayloadInput) -> dict[str, Any]:
    rows = dict(args.payload)
    rows["stage"] = "stage99_expanded_play_search"
    rows["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows["config"] = {**dict(rows["config"]), "output_dir": str(args.config.output_dir), "plays": list(EXPANDED_PLAYS)}
    rows["portfolios"] = renamed_portfolios(rows["portfolios"])
    rows["forward_shadow"] = renamed_forward(rows["forward_shadow"])
    rows["block_audit"] = expanded_block_audit(args.data, args.selections)
    rows["xuan5_raw_shadow"] = xuan5_raw_shadow(args)
    rows["verdict"] = expanded_verdict(rows["per_play_selectors"], rows["portfolios"], rows["xuan5_raw_shadow"])
    return rows


def renamed_portfolios(portfolios: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = dict(portfolios)
    global_row = {**dict(rows.pop("global_stage94")), "name": "global_expanded"}
    return {"global_expanded": global_row, **rows}


def renamed_forward(forward: Mapping[str, Any]) -> dict[str, Any]:
    selectors = dict(forward["selectors"])
    selectors["global_expanded"] = selectors.pop("global_stage94")
    return {**dict(forward), "selectors": {"global_expanded": selectors.pop("global_expanded"), **selectors}}


def expanded_block_audit(data: s88.EvalData, selections: s98.SelectionBundle) -> dict[str, list[dict[str, Any]]]:
    rows = {"global_expanded": selections.global_rows}
    for play in EXPANDED_PLAYS:
        rows[f"global_only_{play}"] = s98.filter_rows_by_play(data, selections.global_rows, play)
    return {name: s98.block_rows(data, values) for name, values in rows.items()}


def xuan5_raw_shadow(args: Stage99PayloadInput) -> dict[str, Any]:
    indices = s98.action_indices_by_play(args.data)
    xuan5_indices = indices["xuan5"]
    context = Xuan5RawContext(args.data, args.eval_positions, s94.build_cache(args.data), xuan5_indices)
    rows = [xuan5_rule_row(context, rule) for rule in xuan5_raw_rules()]
    best = max(rows, key=lambda row: (float(row["total_net"]), float(row["roi"])))
    selected = selected_for_rule(context, best["rule"])
    return {
        "top_rules": sorted(rows, key=lambda row: (-float(row["total_net"]), -float(row["roi"])))[:8],
        "best_rule": best,
        "best_block_audit": s98.block_rows(args.data, selected),
        "forward": xuan5_forward(context, best["rule"]),
    }


def xuan5_raw_rules() -> tuple[s94.Rule, ...]:
    rows = []
    for aggregator in XUAN5_RAW_AGGREGATORS:
        for threshold in XUAN5_RAW_THRESHOLDS:
            name = f"xuan5_raw_guard_{aggregator}_t{threshold:+.2f}"
            rows.append(s94.Rule(name=name, metric="raw_guard", aggregator=aggregator, threshold=threshold))
    return tuple(rows)


def xuan5_rule_row(context: Xuan5RawContext, rule: s94.Rule) -> dict[str, Any]:
    selected = selected_for_rule(context, rule.__dict__)
    summary = s88.selection_summary(context.data, selected, rule.name)
    return {**summary, "rule": rule.__dict__}


def selected_for_rule(context: Xuan5RawContext, rule_payload: Mapping[str, Any]) -> list[tuple[int, str]]:
    rule = s94.Rule(**rule_payload)
    search = s98.SearchContext(context.cache, rule, {"xuan5": context.indices})
    return s98.select_single_play(search, context.positions, context.indices)


def xuan5_forward(context: Xuan5RawContext, rule_payload: Mapping[str, Any]) -> dict[str, Any]:
    rule = s94.Rule(**rule_payload)
    search = s98.SearchContext(context.cache, rule, {"xuan5": context.indices})
    rankings = s88.ranking_sources(context.data.matrix, context.data.cumulative, len(context.data.draws))
    action = s98.choose_from_indices(search, len(context.data.period_indices), context.indices, play="xuan5").action
    return s88.forward_action_payload(context.data, rankings, action)


def expanded_verdict(
    per_play: Mapping[str, Mapping[str, Any]],
    portfolios: Mapping[str, Mapping[str, Any]],
    raw_shadow: Mapping[str, Any],
) -> dict[str, Any]:
    best_play = max(per_play.values(), key=lambda row: (float(row["total_net"]), float(row["no_large_top_roi"])))
    best_portfolio = max(portfolios.values(), key=lambda row: (float(row["total_net"]), float(row["no_large_top_roi"])))
    global_row = portfolios["global_expanded"]
    xuan5 = per_play.get("xuan5") or per_play.get("per_play_xuan5")
    xuan5_portfolio = portfolios.get("global_only_xuan5")
    xuan5_net = float(xuan5["total_net"]) if xuan5 else 0.0
    xuan5_route_net = float(xuan5_portfolio["total_net"]) if xuan5_portfolio else 0.0
    xuan5_raw_net = float(raw_shadow["best_rule"]["total_net"])
    split_helped = float(best_portfolio["total_net"]) > float(global_row["total_net"])
    return {
        "best_per_play": best_play["name"],
        "best_portfolio": best_portfolio["name"],
        "split_search_helped": bool(split_helped),
        "xuan5_helped": bool(max(xuan5_net, xuan5_route_net, xuan5_raw_net) > 0.0),
        "xuan5_per_play_net": round(xuan5_net, 4),
        "xuan5_global_route_net": round(xuan5_route_net, 4),
        "xuan5_raw_shadow_net": round(xuan5_raw_net, 4),
        "recommendation": recommendation(VerdictSignal(split_helped, xuan5_net, xuan5_route_net, xuan5_raw_net)),
    }


def recommendation(signal: VerdictSignal) -> str:
    if max(signal.xuan5_net, signal.xuan5_route_net) > 0.0:
        return "xuan5 produced positive stable evidence inside the expanded play search"
    if signal.xuan5_raw_net > 0.0:
        return "xuan5 produced raw tail evidence, but remains negative after removing top-prize effects"
    if signal.split_helped:
        return "expanded search still favors play-gated routing; xuan5 did not add positive evidence"
    return "expanded play search did not improve the existing router"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage99_expanded_play_search_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage99_expanded_play_search_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage99Config:
    return Stage99Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
