"""Stage97 - large-prize shadow model and search-space audit."""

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
from experiments.stage97_large_prize_shadow.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v131_stage97_large_prize_shadow_20260601"
TAIL_THRESHOLD = 0.10
EPSILON = 1e-6


@dataclass(frozen=True)
class Stage97Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW


@dataclass(frozen=True)
class TailCache:
    actions: tuple[str, ...]
    plays: tuple[str, ...]
    stake: np.ndarray
    net: np.ndarray
    no_top: np.ndarray
    high_tier: np.ndarray
    large_top: np.ndarray


@dataclass(frozen=True)
class MultiPick:
    name: str
    rows: Sequence[tuple[int, tuple[str, ...]]]


@dataclass(frozen=True)
class SelectionSet:
    stable: Sequence[tuple[int, str]]
    tail: Sequence[tuple[int, str]]
    overlay: MultiPick


@dataclass(frozen=True)
class ReportInput:
    config: Stage97Config
    data: s88.EvalData
    eval_positions: Sequence[int]
    selections: SelectionSet
    selectors: Mapping[str, Mapping[str, Any]]


def run(config: Stage97Config) -> dict[str, Any]:
    data, _ = s90.build_data(config)
    eval_positions = s94.evaluation_positions(data, config)
    stable = stable_selected(data, eval_positions)
    tail = tail_selected(data, eval_positions)
    overlay = overlay_selected(stable, tail)
    selections = SelectionSet(stable, tail, overlay)
    selectors = selector_panel(data, selections)
    payload = payload_for(ReportInput(config, data, eval_positions, selections, selectors))
    write_outputs(payload, config.output_dir)
    return payload


def stable_selected(data: s88.EvalData, eval_positions: Sequence[int]) -> list[tuple[int, str]]:
    cache = s94.build_cache(data)
    rule = s94.rules()[0]
    return [(pos, s94.choose_action(cache, pos, rule)) for pos in eval_positions]


def tail_selected(data: s88.EvalData, eval_positions: Sequence[int]) -> list[tuple[int, str]]:
    cache = build_tail_cache(data)
    return [(pos, choose_tail_action(cache, pos)) for pos in eval_positions]


def overlay_selected(
    stable: Sequence[tuple[int, str]],
    tail: Sequence[tuple[int, str]],
) -> MultiPick:
    rows = []
    for (pos, stable_action), (_, tail_action) in zip(stable, tail):
        actions = (stable_action,) if tail_action in ("NO_BUY", stable_action) else (stable_action, tail_action)
        rows.append((pos, actions))
    return MultiPick("stable_plus_tail_overlay", rows)


def build_tail_cache(data: s88.EvalData) -> TailCache:
    actions = tuple(action.name for action in data.actions)
    plays = tuple(action.strategy.play for action in data.actions)
    stake = np.asarray([data.series[name]["stake"] for name in actions], dtype=np.float64)
    net = np.asarray([data.series[name]["net"] for name in actions], dtype=np.float64)
    no_top = np.asarray([data.series[name]["net_no_large_top"] for name in actions], dtype=np.float64)
    best_hits = np.asarray([data.series[name]["best_hits"] for name in actions], dtype=np.float64)
    high_tier = high_tier_mask(plays, best_hits)
    large_top = (net - no_top) > 0.0
    return TailCache(actions, plays, padded(stake), padded(net), padded(no_top), padded(high_tier), padded(large_top))


def high_tier_mask(plays: Sequence[str], best_hits: np.ndarray) -> np.ndarray:
    play_array = np.asarray(plays, dtype=object)
    xuan7 = (play_array == "xuan7")[:, None] & (best_hits >= 6)
    xuan8 = (play_array == "xuan8")[:, None] & (best_hits >= 7)
    return (xuan7 | xuan8).astype(np.float64)


def padded(values: np.ndarray) -> np.ndarray:
    return np.cumsum(np.pad(values.astype(np.float64), ((0, 0), (1, 0))), axis=1)


def choose_tail_action(cache: TailCache, pos: int) -> str:
    scores = tail_scores(cache, pos)
    best_idx = int(np.argmax(scores))
    if float(scores[best_idx]) <= TAIL_THRESHOLD:
        return "NO_BUY"
    return cache.actions[best_idx]


def tail_scores(cache: TailCache, pos: int) -> np.ndarray:
    rows = []
    for window in s94.WINDOWS:
        high_rate = window_sum(cache.high_tier, pos, window) / float(window)
        large_rate = window_sum(cache.large_top, pos, window) / float(window)
        stake = window_sum(cache.stake, pos, window)
        roi = divide(window_sum(cache.net, pos, window), stake)
        stable = divide(window_sum(cache.no_top, pos, window), stake)
        rows.append(high_rate * np.maximum(roi, 0.0) + 0.15 * np.maximum(stable, 0.0) + 0.02 * large_rate)
    score = np.quantile(np.stack(rows, axis=1), 0.25, axis=1)
    score[~np.isin(np.asarray(cache.plays, dtype=object), ("xuan7", "xuan8"))] = -999.0
    return score


def window_sum(cumulative: np.ndarray, pos: int, window: int) -> np.ndarray:
    return cumulative[:, pos] - cumulative[:, pos - window]


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full_like(numerator, -1.0), where=denominator > EPSILON)


def selector_panel(data: s88.EvalData, selections: SelectionSet) -> dict[str, Any]:
    return {
        "stage94_stable": s88.selection_summary(data, selections.stable, "stage94_stable"),
        "tail_shadow": s88.selection_summary(data, selections.tail, "tail_shadow"),
        selections.overlay.name: summarize_multi(data, selections.overlay.rows),
    }


def summarize_multi(data: s88.EvalData, rows: Sequence[tuple[int, tuple[str, ...]]]) -> dict[str, Any]:
    materialized = s88.empty_series()
    for pos, actions in rows:
        row = sum_actions(data, pos, actions)
        for key in materialized:
            materialized[key].append(row[key])
    return {"name": "stable_plus_tail_overlay", **s88.summarize_rows(materialized)}


def sum_actions(data: s88.EvalData, pos: int, actions: Sequence[str]) -> dict[str, float]:
    row = {key: 0.0 for key in s88.empty_series()}
    for action in actions:
        if action == "NO_BUY":
            continue
        for key in row:
            row[key] += float(data.series[action][key][pos])
    return row


def payload_for(report: ReportInput) -> dict[str, Any]:
    return {
        "stage": "stage97_large_prize_shadow",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_scope": s88.data_scope(report.data.draws, report.data.period_indices, report.eval_positions),
        "config": config_payload(report.config, report.data),
        "selectors": report.selectors,
        "selector_tail_metrics": selector_tail_metrics(report.data, report.selections),
        "tail_space": tail_space(report.data, report.eval_positions),
        "forward_shadow": forward_shadow(report.config, report.data),
        "recommended_architecture": recommended_architecture(),
        "verdict": verdict(report.selectors),
    }


def config_payload(config: Stage97Config, data: s88.EvalData) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "action_count": len(data.actions),
        "tail_threshold": TAIL_THRESHOLD,
        "tail_windows": list(s94.WINDOWS),
        "high_tier_definition": "xuan7 best_hits>=6 or xuan8 best_hits>=7",
        "large_top_definition": "net - net_no_large_top > 0",
    }


def selector_tail_metrics(data: s88.EvalData, selections: SelectionSet) -> dict[str, Any]:
    return {
        "stage94_stable": tail_metrics_for_actions(data, selections.stable),
        "tail_shadow": tail_metrics_for_actions(data, selections.tail),
        selections.overlay.name: tail_metrics_for_overlay(data, selections.overlay.rows),
    }


def tail_metrics_for_actions(data: s88.EvalData, selected: Sequence[tuple[int, str]]) -> dict[str, Any]:
    return tail_metrics_for_overlay(data, [(pos, (action,)) for pos, action in selected])


def tail_metrics_for_overlay(data: s88.EvalData, rows: Sequence[tuple[int, Sequence[str]]]) -> dict[str, Any]:
    high = large = 0
    surplus = 0.0
    for pos, actions in rows:
        for action in actions:
            if action == "NO_BUY":
                continue
            play = next(item.strategy.play for item in data.actions if item.name == action)
            best = int(data.series[action]["best_hits"][pos])
            high += int((play == "xuan7" and best >= 6) or (play == "xuan8" and best >= 7))
            delta = float(data.series[action]["net"][pos]) - float(data.series[action]["net_no_large_top"][pos])
            large += int(delta > 0.0)
            surplus += max(delta, 0.0)
    return {"high_tier_events": high, "large_top_events": large, "large_top_surplus": round(surplus, 4)}


def tail_space(data: s88.EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    rows = [(pos, action.name) for pos in eval_positions for action in data.actions]
    metrics = tail_metrics_for_actions(data, rows)
    by_play: dict[str, dict[str, int]] = {}
    for play in ("xuan7", "xuan8"):
        action_rows = [(pos, action.name) for pos in eval_positions for action in data.actions if action.strategy.play == play]
        play_metrics = tail_metrics_for_actions(data, action_rows)
        by_play[play] = {
            "high_tier_events": int(play_metrics["high_tier_events"]),
            "large_top_events": int(play_metrics["large_top_events"]),
        }
    return {"action_periods": len(rows), **metrics, "by_play": by_play}


def forward_shadow(config: Stage97Config, data: s88.EvalData) -> dict[str, Any]:
    rankings = s88.ranking_sources(data.matrix, data.cumulative, len(data.draws))
    stable_action = s94.choose_action(s94.build_cache(data), len(data.period_indices), s94.rules()[0])
    tail_action = choose_tail_action(build_tail_cache(data), len(data.period_indices))
    rows = {
        "stage94_stable": s88.forward_action_payload(data, rankings, stable_action),
        "tail_shadow": s88.forward_action_payload(data, rankings, tail_action),
    }
    return {"target": s88.load_target(config.predict_path), "selectors": rows}


def recommended_architecture() -> dict[str, str]:
    return {
        "primary": "keep Stage94 no-large-top window-bagging as the buy decision",
        "jackpot": "use a separate shadow high-tier detector; do not train raw jackpot ROI as the main target",
        "search": "split stable low-budget search from optional jackpot overlay search",
    }


def verdict(selectors: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    stable = selectors["stage94_stable"]
    overlay = selectors["stable_plus_tail_overlay"]
    return {
        "production_allowed": False,
        "overlay_beats_stable": bool(float(overlay["total_net"]) > float(stable["total_net"])),
        "best_selector": max(selectors.values(), key=lambda row: (float(row["total_net"]), float(row["roi"])))["name"],
        "recommendation": "large-prize model should remain shadow-only until it adds events beyond Stage94 without degrading no-large-top ROI",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage97_large_prize_shadow_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage97_large_prize_shadow_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage97Config:
    return Stage97Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
