"""Stage88 - full-80 downstream purchase strategy policy.

This experiment removes upstream hard pools.  Every target period starts from
the complete 1..80 universe; previous-draw, hot/cold windows, and omission are
ranking sources/features only.  A rolling policy selects a legal play strategy
from past realised results, then evaluates the next period.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.constants import BASE_STAKE, KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.evaluation.roi import PLAY_SIZE, evaluate_tickets, prize_for_hits
from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
from experiments.stage88_full80_strategy_policy.reporting import markdown

NUMBER_COUNT = KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1
DRAW_SIZE = 20
NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
WINDOWS = (12, 20, 30, 40, 60, 100, 180, 240, 480)
RANKING_SOURCES = (
    "prev_draw",
    "cold_w20",
    "cold_w30",
    "cold_w60",
    "gap_omission",
    "blend_cold_gap",
)
PLAYS = ("xuan2", "xuan3", "xuan4", "xuan5", "xuan6")
MAX_TICKETS_PER_PERIOD = 20
POLICY_LOOKBACK = 60
EVAL_PERIODS = 240
RANDOM_NULL_RUNS = 1000
LARGE_TOP_PRIZE = 1000.0
DEFAULT_HISTORY = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v122_stage88_full80_strategy_policy_20260531"


@dataclass(frozen=True)
class Draw:
    period: str
    date: str | None
    numbers: frozenset[int]


@dataclass(frozen=True)
class StrategySpec:
    name: str
    play: str
    mode: str
    params: Mapping[str, int]
    ticket_count: int


@dataclass(frozen=True)
class ActionSpec:
    name: str
    source: str
    strategy: StrategySpec


@dataclass(frozen=True)
class EvalData:
    draws: tuple[Draw, ...]
    matrix: np.ndarray
    cumulative: np.ndarray
    period_indices: tuple[int, ...]
    actions: tuple[ActionSpec, ...]
    series: dict[str, dict[str, list[float]]]


@dataclass(frozen=True)
class Stage88Config:
    history_path: Path
    predict_path: Path
    output_dir: Path
    eval_periods: int = EVAL_PERIODS
    policy_lookback: int = POLICY_LOOKBACK


def run(config: Stage88Config) -> dict[str, Any]:
    draws = tuple(load_history(config.history_path))
    matrix = draw_matrix(draws)
    cumulative = cumulative_matrix(matrix)
    period_indices = tuple(range(max(max(WINDOWS), len(draws) - config.eval_periods - config.policy_lookback), len(draws)))
    strategies = tuple(generate_strategy_specs())
    actions = tuple(ActionSpec(f"{source}::{spec.name}", source, spec) for source in RANKING_SOURCES for spec in strategies)
    data = EvalData(draws, matrix, cumulative, period_indices, actions, evaluate_all(draws, matrix, cumulative, period_indices, actions))
    eval_positions = last_eval_positions(data, config)
    selector_rows = {name: run_selector(data, eval_positions, name, config.policy_lookback) for name in selector_names()}
    fixed_rows = fixed_baselines(data, eval_positions)
    payload = {
        "stage": "stage88_full80_strategy_policy",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "downstream_purchase_policy_can_use_full80_features_without_upstream_hard_pool_loss",
        "config": config_payload(config, strategies, actions),
        "data_scope": data_scope(draws, data.period_indices, eval_positions),
        "selectors": selector_rows,
        "fixed_baselines": fixed_rows,
        "random_null": random_null_panel(data, eval_positions, selector_rows),
        "hindsight_not_promotable": hindsight_fixed_best(data, eval_positions),
        "forward_shadow": forward_shadow(data, config),
        "verdict": verdict(selector_rows, fixed_rows),
    }
    write_outputs(payload, config.output_dir)
    return payload


def load_history(path: Path) -> list[Draw]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(f"history must be list: {path}")
    rows = []
    for item in raw:
        numbers = item.get("numbers") or []
        if len(numbers) != DRAW_SIZE:
            continue
        rows.append(Draw(str(item["period"]), item.get("date") or item.get("timestamp"), frozenset(map(int, numbers))))
    return sorted(rows, key=lambda row: int(row.period))


def draw_matrix(draws: Sequence[Draw]) -> np.ndarray:
    matrix = np.zeros((len(draws), NUMBER_COUNT), dtype=np.int8)
    for row_index, draw in enumerate(draws):
        for number in draw.numbers:
            matrix[row_index, number - 1] = 1
    return matrix


def cumulative_matrix(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, NUMBER_COUNT), dtype=np.int32), np.cumsum(matrix, axis=0)])


def generate_strategy_specs() -> list[StrategySpec]:
    specs: list[StrategySpec] = []
    for play in PLAYS:
        k = PLAY_SIZE[play]
        specs.extend(single_specs(play, k))
        specs.extend(fushi_specs(play, k))
        specs.extend(dantuo_specs(play, k))
        specs.extend(wheel_specs(play, k))
    return sorted({spec.name: spec for spec in specs}.values(), key=lambda spec: spec.name)


def single_specs(play: str, k: int) -> list[StrategySpec]:
    return [StrategySpec(f"{play}_single_top{k}", play, "single", {"k": k}, 1)]


def fushi_specs(play: str, k: int) -> list[StrategySpec]:
    rows = []
    for pool_size in range(k + 1, min(k + 6, 13) + 1):
        count = comb(pool_size, k)
        if count <= MAX_TICKETS_PER_PERIOD:
            rows.append(StrategySpec(f"{play}_fushi_pool{pool_size}", play, "fushi", {"pool_size": pool_size}, count))
    return rows


def dantuo_specs(play: str, k: int) -> list[StrategySpec]:
    rows = []
    for dan_count in range(1, min(3, k - 1) + 1):
        need = k - dan_count
        for tuo_count in range(need, need + 6):
            count = comb(tuo_count, need)
            if count <= MAX_TICKETS_PER_PERIOD:
                name = f"{play}_dantuo_d{dan_count}_t{tuo_count}"
                rows.append(StrategySpec(name, play, "dantuo", {"dan": dan_count, "tuo": tuo_count}, count))
    return rows


def wheel_specs(play: str, k: int) -> list[StrategySpec]:
    rows = []
    if k < 3:
        return rows
    for pool_size in range(k + 2, min(k + 6, 13) + 1):
        for guarantee_t in range(max(1, k - 2), k):
            tickets = greedy_cover_tickets(tuple(range(1, pool_size + 1)), k=k, t=guarantee_t)
            count = len(tickets)
            if count <= MAX_TICKETS_PER_PERIOD:
                name = f"{play}_wheel_v{pool_size}_t{guarantee_t}"
                rows.append(StrategySpec(name, play, "wheel", {"pool_size": pool_size, "t": guarantee_t}, count))
    return rows


def evaluate_all(
    draws: Sequence[Draw],
    matrix: np.ndarray,
    cumulative: np.ndarray,
    period_indices: Sequence[int],
    actions: Sequence[ActionSpec],
) -> dict[str, dict[str, list[float]]]:
    rows = {action.name: empty_series() for action in actions}
    for index in period_indices:
        rankings = ranking_sources(matrix, cumulative, index)
        actual = draws[index].numbers
        for action in actions:
            tickets = build_tickets(rankings[action.source], action.strategy)
            update_series(rows[action.name], tickets, actual, action.strategy.play)
    return rows


def empty_series() -> dict[str, list[float]]:
    return {"stake": [], "gross": [], "net": [], "net_no_large_top": [], "best_hits": []}


def ranking_sources(matrix: np.ndarray, cumulative: np.ndarray, index: int) -> dict[str, tuple[int, ...]]:
    scores = source_scores(matrix, cumulative, index)
    return {name: rank_from_scores(values) for name, values in scores.items()}


def source_scores(matrix: np.ndarray, cumulative: np.ndarray, index: int) -> dict[str, np.ndarray]:
    gap = gap_scores(matrix, index)
    cold20 = cold_scores(cumulative, index, 20, gap)
    cold30 = cold_scores(cumulative, index, 30, gap)
    cold60 = cold_scores(cumulative, index, 60, gap)
    cold240 = cold_scores(cumulative, index, 240, gap)
    prev = previous_scores(matrix, index, cold20)
    return {
        "prev_draw": prev,
        "cold_w20": cold20,
        "cold_w30": cold30,
        "cold_w60": cold60,
        "cold_w240": cold240,
        "hot_w20": freq_scores(cumulative, index, 20),
        "hot_w60": freq_scores(cumulative, index, 60),
        "gap_omission": gap,
        "blend_cold_gap": 0.45 * cold20 + 0.25 * cold60 + 0.30 * gap,
    }


def previous_scores(matrix: np.ndarray, index: int, cold20: np.ndarray) -> np.ndarray:
    prev = matrix[index - 1].astype(np.float32) if index > 0 else np.zeros(NUMBER_COUNT, dtype=np.float32)
    return prev + 0.10 * cold20


def freq_scores(cumulative: np.ndarray, index: int, window: int) -> np.ndarray:
    start = max(0, index - window)
    denom = max(1, index - start)
    return (cumulative[index] - cumulative[start]).astype(np.float32) / float(denom)


def cold_scores(cumulative: np.ndarray, index: int, window: int, gap: np.ndarray) -> np.ndarray:
    return -freq_scores(cumulative, index, window) + 0.05 * gap


def gap_scores(matrix: np.ndarray, index: int) -> np.ndarray:
    past = matrix[:index]
    last = np.full(NUMBER_COUNT, -1, dtype=np.int32)
    hits = np.argwhere(past == 1)
    if hits.size:
        for row, col in hits:
            last[col] = row
    gap = np.where(last >= 0, index - last, 80).astype(np.float32)
    return np.minimum(gap, 80.0) / 80.0


def rank_from_scores(scores: np.ndarray) -> tuple[int, ...]:
    order = np.argsort(-scores)
    return tuple(int(value) + 1 for value in order)


def build_tickets(ranking: Sequence[int], spec: StrategySpec) -> tuple[tuple[int, ...], ...]:
    if spec.mode == "single":
        return (tuple(sorted(ranking[: spec.params["k"]])),)
    if spec.mode == "fushi":
        return tuple(tuple(sorted(c)) for c in combinations(ranking[: spec.params["pool_size"]], PLAY_SIZE[spec.play]))
    if spec.mode == "dantuo":
        dan_count = spec.params["dan"]
        tuo_count = spec.params["tuo"]
        need = PLAY_SIZE[spec.play] - dan_count
        dan = tuple(ranking[:dan_count])
        tuo = tuple(ranking[dan_count : dan_count + tuo_count])
        return tuple(tuple(sorted((*dan, *combo))) for combo in combinations(tuo, need))
    if spec.mode == "wheel":
        return tuple(greedy_cover_tickets(ranking[: spec.params["pool_size"]], k=PLAY_SIZE[spec.play], t=spec.params["t"]))
    raise ValueError(f"unknown strategy mode: {spec.mode}")


def update_series(series: dict[str, list[float]], tickets: Sequence[Sequence[int]], actual: frozenset[int], play: str) -> None:
    ev = evaluate_tickets(tickets, actual, play=play, multiplier=1)
    large_top = large_top_gross(tickets, actual, play)
    series["stake"].append(float(ev.stake))
    series["gross"].append(float(ev.gross_prize))
    series["net"].append(float(ev.net_profit))
    series["net_no_large_top"].append(float(ev.gross_prize - large_top - ev.stake))
    series["best_hits"].append(float(max((len(set(t) & actual) for t in tickets), default=0)))


def large_top_gross(tickets: Sequence[Sequence[int]], actual: frozenset[int], play: str) -> float:
    k = PLAY_SIZE[play]
    prize = prize_for_hits(play, k)
    if prize < LARGE_TOP_PRIZE:
        return 0.0
    return float(sum(1 for ticket in tickets if len(set(ticket) & actual) == k) * prize)


def last_eval_positions(data: EvalData, config: Stage88Config) -> tuple[int, ...]:
    count = len(data.period_indices)
    start = max(config.policy_lookback, count - config.eval_periods)
    if start >= count:
        raise ValueError(f"no evaluation positions: start={start}, count={count}")
    return tuple(range(start, count))


def selector_names() -> tuple[str, ...]:
    return ("rolling_raw_roi", "rolling_no_large_top_roi", "rolling_robust_utility")


def run_selector(data: EvalData, eval_positions: Sequence[int], selector: str, lookback: int) -> dict[str, Any]:
    selected = []
    action_names = [action.name for action in data.actions]
    for pos in eval_positions:
        window = range(pos - lookback, pos)
        best = choose_action(data, action_names, window, selector)
        selected.append((pos, best))
    return selection_summary(data, selected, selector)


def choose_action(data: EvalData, action_names: Sequence[str], positions: range, selector: str) -> str:
    best_name = "NO_BUY"
    best_score = 0.0
    for name in action_names:
        stats = window_stats(data.series[name], positions)
        score = selector_score(stats, selector)
        if score > best_score:
            best_name = name
            best_score = score
    return best_name


def selector_score(stats: Mapping[str, float], selector: str) -> float:
    if selector == "rolling_raw_roi":
        return float(stats["roi"])
    if selector == "rolling_no_large_top_roi":
        return float(stats["no_large_top_roi"])
    if selector == "rolling_robust_utility":
        return float(stats["no_large_top_roi"] + 0.35 * stats["positive_rate"] - 0.45 * stats["drawdown_ratio"] - 0.30 * stats["best_win_share"])
    raise ValueError(f"unknown selector: {selector}")


def window_stats(series: Mapping[str, Sequence[float]], positions: Sequence[int] | range) -> dict[str, float]:
    stake = values_at(series["stake"], positions)
    net = values_at(series["net"], positions)
    no_top = values_at(series["net_no_large_top"], positions)
    total_stake = float(np.sum(stake))
    total_net = float(np.sum(net))
    total_no_top = float(np.sum(no_top))
    positives = [value for value in net if value > 0]
    return {
        "roi": total_net / total_stake if total_stake > 0 else -1.0,
        "no_large_top_roi": total_no_top / total_stake if total_stake > 0 else -1.0,
        "positive_rate": float(np.mean(np.asarray(net) > 0)) if len(net) else 0.0,
        "drawdown_ratio": max_drawdown(net) / total_stake if total_stake > 0 else 0.0,
        "best_win_share": max(positives) / max(sum(positives), 1.0) if positives else 1.0,
    }


def values_at(values: Sequence[float], positions: Sequence[int] | range) -> np.ndarray:
    return np.asarray([float(values[pos]) for pos in positions], dtype=np.float64)


def selection_summary(data: EvalData, selected: Sequence[tuple[int, str]], name: str) -> dict[str, Any]:
    rows = materialize_selection(data, selected)
    return {"name": name, **summarize_rows(rows), "selected_top": selected_counts(selected)}


def materialize_selection(data: EvalData, selected: Sequence[tuple[int, str]]) -> dict[str, list[float]]:
    out = empty_series()
    for pos, action in selected:
        if action == "NO_BUY":
            append_no_buy(out)
            continue
        for key in out:
            out[key].append(float(data.series[action][key][pos]))
    return out


def append_no_buy(out: dict[str, list[float]]) -> None:
    for key in out:
        out[key].append(0.0)


def selected_counts(selected: Sequence[tuple[int, str]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for _, action in selected:
        counts[action] = counts.get(action, 0) + 1
    return [{"action": key, "count": value} for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:12]]


def summarize_rows(rows: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    stake = np.asarray(rows["stake"], dtype=np.float64)
    net = np.asarray(rows["net"], dtype=np.float64)
    no_top = np.asarray(rows["net_no_large_top"], dtype=np.float64)
    total_stake = float(stake.sum())
    positives = net[net > 0]
    return {
        "periods": int(len(net)),
        "bet_periods": int(np.sum(stake > 0)),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": round(float(net.sum() / total_stake), 6) if total_stake > 0 else 0.0,
        "total_net_no_large_top": round(float(no_top.sum()), 4),
        "no_large_top_roi": round(float(no_top.sum() / total_stake), 6) if total_stake > 0 else 0.0,
        "positive_periods": int(np.sum(net > 0)),
        "max_drawdown": round(float(max_drawdown(net)), 4),
        "best_period_net": round(float(net.max(initial=0.0)), 4),
        "best_win_share": round(float(positives.max(initial=0.0) / max(positives.sum(), 1.0)), 6) if positives.size else 1.0,
        "avg_best_hits": round(float(np.mean(rows["best_hits"])), 6) if rows["best_hits"] else 0.0,
    }


def max_drawdown(net_values: Sequence[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for value in net_values:
        cumulative += float(value)
        peak = max(peak, cumulative)
        worst = max(worst, peak - cumulative)
    return worst


def fixed_baselines(data: EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    baselines = ["NO_BUY", "cold_w20::xuan5_single_top5", "cold_w20::xuan3_single_top3", "prev_draw::xuan5_fushi_pool6"]
    rows = {}
    for name in baselines:
        rows[name] = fixed_action_summary(data, eval_positions, name)
    return rows


def fixed_action_summary(data: EvalData, positions: Sequence[int], action: str) -> dict[str, Any]:
    if action == "NO_BUY":
        return summarize_rows({key: [0.0 for _ in positions] for key in empty_series()})
    rows = {key: [data.series[action][key][pos] for pos in positions] for key in empty_series()}
    return summarize_rows(rows)


def random_null_panel(data: EvalData, eval_positions: Sequence[int], selectors: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    action_names = tuple(action.name for action in data.actions)
    rng = random.Random(8800)
    sampled = [random_policy_summary(data, eval_positions, action_names, rng) for _ in range(RANDOM_NULL_RUNS)]
    return {name: null_compare(row, sampled) for name, row in selectors.items()}


def random_policy_summary(data: EvalData, positions: Sequence[int], action_names: Sequence[str], rng: random.Random) -> dict[str, Any]:
    selected = [(pos, rng.choice(action_names)) for pos in positions]
    return summarize_rows(materialize_selection(data, selected))


def null_compare(selector: Mapping[str, Any], random_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    nets = np.asarray([float(row["total_net"]) for row in random_rows], dtype=np.float64)
    no_top = np.asarray([float(row["total_net_no_large_top"]) for row in random_rows], dtype=np.float64)
    return {
        "random_runs": RANDOM_NULL_RUNS,
        "p_random_net_ge_selector": round(float(np.mean(nets >= float(selector["total_net"]))), 6),
        "p_random_no_top_ge_selector": round(float(np.mean(no_top >= float(selector["total_net_no_large_top"]))), 6),
        "random_net_ci95": [round(float(np.quantile(nets, 0.025)), 4), round(float(np.quantile(nets, 0.975)), 4)],
        "random_no_top_ci95": [round(float(np.quantile(no_top, 0.025)), 4), round(float(np.quantile(no_top, 0.975)), 4)],
    }


def hindsight_fixed_best(data: EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    rows = []
    for action in data.actions:
        summary = fixed_action_summary(data, eval_positions, action.name)
        rows.append({"action": action.name, **summary})
    by_roi = sorted(rows, key=lambda row: (-float(row["roi"]), -float(row["total_net"]), row["action"]))[:10]
    by_no_top = sorted(rows, key=lambda row: (-float(row["no_large_top_roi"]), -float(row["total_net_no_large_top"]), row["action"]))[:10]
    return {"warning": "hindsight fixed-action ranking is not promotable", "by_roi": by_roi, "by_no_large_top_roi": by_no_top}


def forward_shadow(data: EvalData, config: Stage88Config) -> dict[str, Any]:
    target = load_target(config.predict_path)
    current_rankings = ranking_sources(data.matrix, data.cumulative, len(data.draws))
    rows = {}
    last_window = range(len(data.period_indices) - config.policy_lookback, len(data.period_indices))
    for selector in selector_names():
        action_name = choose_action(data, [action.name for action in data.actions], last_window, selector)
        rows[selector] = forward_action_payload(data, current_rankings, action_name)
    return {"target": target, "selectors": rows}


def forward_action_payload(data: EvalData, rankings: Mapping[str, Sequence[int]], action_name: str) -> dict[str, Any]:
    if action_name == "NO_BUY":
        return {"action": "NO_BUY", "tickets": [], "ticket_count": 0, "stake": 0.0}
    action = next(item for item in data.actions if item.name == action_name)
    tickets = build_tickets(rankings[action.source], action.strategy)
    return {
        "action": action.name,
        "source": action.source,
        "strategy": action.strategy.name,
        "play": action.strategy.play,
        "mode": action.strategy.mode,
        "ticket_count": len(tickets),
        "stake": float(len(tickets) * BASE_STAKE),
        "tickets": [list(ticket) for ticket in tickets],
    }


def load_target(path: Path) -> dict[str, Any]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    target = rows[-1] if isinstance(rows, list) and rows else {}
    return {"period": str(target.get("period")), "date": target.get("date")}


def verdict(selectors: Mapping[str, Mapping[str, Any]], baselines: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best_selector = max(selectors.values(), key=lambda row: (float(row["no_large_top_roi"]), float(row["roi"])))
    baseline = baselines["NO_BUY"]
    return {
        "production_allowed": False,
        "best_selector": best_selector["name"],
        "best_selector_no_large_top_roi": best_selector["no_large_top_roi"],
        "best_selector_roi": best_selector["roi"],
        "beats_no_buy_on_net": bool(float(best_selector["total_net"]) > float(baseline["total_net"])),
        "recommendation": "shadow_only; promote only after independent forward archive and max-of-N audit",
    }


def data_scope(draws: Sequence[Draw], period_indices: Sequence[int], eval_positions: Sequence[int]) -> dict[str, Any]:
    eval_indices = [period_indices[pos] for pos in eval_positions]
    return {
        "history_count": len(draws),
        "first_period": draws[0].period,
        "last_settled_period": draws[-1].period,
        "usable_periods": len(period_indices),
        "eval_periods": len(eval_positions),
        "eval_first_period": draws[eval_indices[0]].period,
        "eval_last_period": draws[eval_indices[-1]].period,
    }


def config_payload(config: Stage88Config, strategies: Sequence[StrategySpec], actions: Sequence[ActionSpec]) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "ranking_sources": list(RANKING_SOURCES),
        "windows": list(WINDOWS),
        "plays": list(PLAYS),
        "strategy_count": len(strategies),
        "action_count": len(actions),
        "max_tickets_per_period": MAX_TICKETS_PER_PERIOD,
        "policy_lookback": config.policy_lookback,
        "eval_periods": config.eval_periods,
        "large_top_prize_threshold": LARGE_TOP_PRIZE,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage88_full80_strategy_policy_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage88_full80_strategy_policy_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=EVAL_PERIODS)
    parser.add_argument("--policy-lookback", type=int, default=POLICY_LOOKBACK)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage88Config:
    return Stage88Config(args.history, args.predict, args.output_dir, int(args.eval_periods), int(args.policy_lookback))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
