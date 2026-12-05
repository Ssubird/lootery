"""Stage116 - dynamic strategy routing for 福彩3D / 排列三定位直选复式.

This is not a fixed-pool recommendation.  Each target period first materializes
many legal positional fushi actions from prior draws only, then a rolling router
chooses which action to buy, or NO_BUY, from prior realised action performance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.multi_lottery.specs import THREED_PRIZES, get_spec
from experiments.stage115_digit3_positional_optimizer.rules import RULE_NAMES, RuleRequest, rank_digits
from experiments.stage116_digit3_dynamic_strategy.model import (
    BUDGETS,
    DECISION_LOG_LIMIT,
    EVAL_PERIODS,
    POSITION_NAMES,
    PRETRAIN_PERIODS,
    RANDOM_NULL_REPLICATES,
    RANK_WINDOWS,
    SELECTOR_WINDOWS,
    TOP_FIXED_PER_TIER,
    Candidate,
    Config,
    Panel,
    Selector,
    breakeven_hit_rate,
    max_drawdown,
    mean,
    random_hit_rate,
    stake_per_period,
    ticket_count,
    width_label,
)
from experiments.stage116_digit3_dynamic_strategy.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v156_stage116_digit3_dynamic_strategy_20260603"
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = load_history(lottery)
    panel = build_panel(rows, config)
    selector_rows = {selector.name: run_selector(panel, selector, config) for selector in selectors()}
    fixed = fixed_baselines(panel)
    best_name = best_buying_selector(selector_rows)
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "candidate_count": len(panel.candidates),
        "data_scope": data_scope(panel),
        "selectors": selector_rows,
        "fixed_baselines": fixed,
        "best_selector_decisions": decision_log(panel, selector_rows[best_name]["selections"], best_name),
        "forward_shadow": forward_shadow(panel),
        "verdict": lottery_verdict(selector_rows, fixed),
    }


def load_history(lottery: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{lottery}_history.json"
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"history must be a non-empty list: {path}")
    settled = [dict(row) for row in rows if row.get("main")]
    if not settled:
        raise ValueError(f"history contains no settled draws: {path}")
    return sorted(settled, key=lambda row: int(str(row["period"])))


def build_panel(rows: Sequence[Mapping[str, Any]], config: Config) -> Panel:
    eval_start = len(rows) - config.eval_periods
    series_start = eval_start - max(config.pretrain_periods, max(SELECTOR_WINDOWS))
    if series_start <= 0:
        raise ValueError(f"need more history for Stage116: got {len(rows)} rows")
    period_indices = tuple(range(series_start, len(rows)))
    eval_offsets = tuple(range(eval_start - series_start, len(period_indices)))
    candidates = candidate_list()
    vectors = build_vectors(rows, period_indices)
    hit = action_hit_matrix(candidates, vectors)
    stakes = np.asarray([stake_per_period(c.widths) for c in candidates], dtype=np.float64)
    tickets = np.asarray([ticket_count(c.widths) for c in candidates], dtype=np.float64)
    random_hit = np.asarray([random_hit_rate(c.widths) for c in candidates], dtype=np.float64)
    breakeven_hit = np.asarray([breakeven_hit_rate(c.widths) for c in candidates], dtype=np.float64)
    net = hit.astype(np.float64) * THREED_PRIZES["zhixuan"] - stakes[:, None]
    return Panel(
        rows=rows,
        period_indices=period_indices,
        eval_offsets=eval_offsets,
        candidates=candidates,
        hit=hit,
        net=net,
        hit_cum=padded_cumsum(hit.astype(np.float64)),
        net_cum=padded_cumsum(net),
        stakes=stakes,
        tickets=tickets,
        random_hit=random_hit,
        breakeven_hit=breakeven_hit,
        action_indices_by_tier=indices_by_tier(candidates),
    )


def candidate_list() -> tuple[Candidate, ...]:
    rows: list[Candidate] = []
    for tier, bounds in BUDGETS.items():
        for widths in width_options(bounds):
            rows.extend(candidates_for_widths(tier, widths))
    return tuple(rows)


def width_options(bounds: tuple[int, int]) -> tuple[tuple[int, int, int], ...]:
    out: list[tuple[int, int, int]] = []
    for widths in ((a, b, c) for a in range(2, 8) for b in range(2, 8) for c in range(2, 8)):
        tickets = ticket_count(widths)
        if bounds[0] <= tickets <= bounds[1]:
            out.append(widths)
    return tuple(sorted(out, key=lambda item: (ticket_count(item), item)))


def candidates_for_widths(tier: str, widths: tuple[int, int, int]) -> list[Candidate]:
    rows = []
    for window in RANK_WINDOWS:
        for rule in RULE_NAMES:
            rows.append(make_candidate(tier, widths, window, (rule, rule, rule)))
        for rules in mixed_rule_sets():
            rows.append(make_candidate(tier, widths, window, rules))
    return rows


def mixed_rule_sets() -> tuple[tuple[str, str, str], ...]:
    return (
        ("hot", "cold", "gap"),
        ("gap", "hot", "cold"),
        ("cold", "gap", "hot"),
        ("transition", "hot", "gap"),
        ("neighbor", "transition", "hot"),
        ("mirror", "gap", "hot"),
        ("sum_mod", "hot", "cold"),
        ("recent", "gap", "hot"),
    )


def make_candidate(tier: str, widths: tuple[int, int, int], window: int, rules: tuple[str, str, str]) -> Candidate:
    label = f"{tier}_{width_label(widths)}_w{window}_{'-'.join(rules)}"
    return Candidate(label, tier, rules, window, widths)


def build_vectors(
    rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
) -> dict[tuple[str, int, int, int], np.ndarray]:
    vectors: dict[tuple[str, int, int, int], np.ndarray] = {}
    widths = tuple(range(2, 8))
    for rule in RULE_NAMES:
        for window in RANK_WINDOWS:
            for position in range(3):
                rankings = [rank_digits(rows, index, RuleRequest(rule, window, position)) for index in indices]
                draws = np.asarray([int(rows[index]["main"][position]) for index in indices], dtype=np.int16)
                for width in widths:
                    picked = np.fromiter(
                        (digit in set(ranking[:width]) for digit, ranking in zip(draws, rankings, strict=True)),
                        dtype=np.bool_,
                        count=len(indices),
                    )
                    vectors[(rule, window, position, width)] = picked
    return vectors


def action_hit_matrix(candidates: Sequence[Candidate], vectors: Mapping[tuple[str, int, int, int], np.ndarray]) -> np.ndarray:
    rows = []
    for candidate in candidates:
        parts = [
            vectors[(candidate.rules[position], candidate.window, position, candidate.widths[position])]
            for position in range(3)
        ]
        rows.append(parts[0] & parts[1] & parts[2])
    return np.stack(rows, axis=0)


def padded_cumsum(values: np.ndarray) -> np.ndarray:
    return np.cumsum(np.pad(values, ((0, 0), (1, 0))), axis=1)


def indices_by_tier(candidates: Sequence[Candidate]) -> dict[str, np.ndarray]:
    rows: dict[str, list[int]] = {"all": list(range(len(candidates)))}
    for index, candidate in enumerate(candidates):
        rows.setdefault(candidate.tier, []).append(index)
    return {key: np.asarray(value, dtype=np.int64) for key, value in rows.items()}


def selectors() -> tuple[Selector, ...]:
    rows = []
    for tier in ("micro30", "budget100", "budget150", "all"):
        rows.extend(
            [
                Selector(f"dyn_{tier}_roi_q25_t-030", "roi", "q25", -0.30, tier),
                Selector(f"dyn_{tier}_roi_median_t-040", "roi", "median", -0.40, tier),
                Selector(f"dyn_{tier}_lift_q25_t000", "lift", "q25", 0.0, tier),
                Selector(f"dyn_{tier}_forced_least_loss", "roi", "median", -9.99, tier),
            ]
        )
    return tuple(rows)


def run_selector(panel: Panel, selector: Selector, config: Config) -> dict[str, Any]:
    selections = [choose_action(panel, offset, selector) for offset in panel.eval_offsets]
    summary = summarize_selections(panel, selections, selector.name)
    return {
        **summary,
        "selector": selector.__dict__,
        "selected_top": selected_counts(panel, selections),
        "random_null": random_action_null(panel, selections, summary["roi"], config.random_null_replicates),
        "selections": selection_payload(selections),
    }


def choose_action(panel: Panel, offset: int, selector: Selector) -> tuple[int, float] | None:
    scores = action_scores(panel, offset, selector)
    valid = panel.action_indices_by_tier[selector.tier]
    local_scores = scores[valid]
    best_local = int(np.argmax(local_scores))
    best_score = float(local_scores[best_local])
    if best_score <= selector.threshold:
        return None
    return int(valid[best_local]), best_score


def action_scores(panel: Panel, offset: int, selector: Selector) -> np.ndarray:
    values = []
    for window in selector.windows:
        hits = window_sum(panel.hit_cum, offset, window)
        net = window_sum(panel.net_cum, offset, window)
        stake = panel.stakes * float(window)
        hit_rate = hits / float(window)
        roi = divide(net, stake)
        values.append(metric_values(selector.metric, roi, hit_rate, panel))
    return aggregate(np.stack(values, axis=1), selector.aggregator)


def window_sum(cumulative: np.ndarray, offset: int, window: int) -> np.ndarray:
    if offset < window:
        raise ValueError(f"offset {offset} shorter than window {window}")
    return cumulative[:, offset] - cumulative[:, offset - window]


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full_like(numerator, -9.99), where=denominator > 0)


def metric_values(metric: str, roi: np.ndarray, hit_rate: np.ndarray, panel: Panel) -> np.ndarray:
    if metric == "roi":
        return roi
    if metric == "lift":
        return hit_rate - panel.random_hit
    if metric == "breakeven_gap":
        return hit_rate - panel.breakeven_hit
    raise ValueError(f"unknown selector metric: {metric}")


def aggregate(values: np.ndarray, aggregator: str) -> np.ndarray:
    if aggregator == "mean":
        return values.mean(axis=1)
    if aggregator == "median":
        return np.median(values, axis=1)
    if aggregator == "q25":
        return np.quantile(values, 0.25, axis=1)
    raise ValueError(f"unknown aggregator: {aggregator}")


def summarize_selections(panel: Panel, selections: Sequence[tuple[int, float] | None], name: str) -> dict[str, Any]:
    nets, stakes, gross, hits, ticket_counts = materialize(panel, selections)
    buy_periods = sum(1 for stake in stakes if stake > 0)
    hit_count = sum(1 for value in hits if value)
    total_stake = float(sum(stakes))
    total_gross = float(sum(gross))
    total_net = float(sum(nets))
    return {
        "name": name,
        "periods": len(selections),
        "buy_periods": buy_periods,
        "hit_count": hit_count,
        "hit_rate_all_periods": round(hit_count / len(selections), 8) if selections else 0.0,
        "hit_rate_on_buys": round(hit_count / buy_periods, 8) if buy_periods else 0.0,
        "total_stake": round(total_stake, 4),
        "total_gross": round(total_gross, 4),
        "total_net": round(total_net, 4),
        "roi": round(total_net / total_stake, 8) if total_stake else 0.0,
        "avg_ticket_count_per_buy": round(mean([v for v in ticket_counts if v > 0]), 6),
        "max_drawdown": round(max_drawdown(nets), 4),
    }


def materialize(panel: Panel, selections: Sequence[tuple[int, float] | None]) -> tuple[list[float], list[float], list[float], list[bool], list[float]]:
    nets: list[float] = []
    stakes: list[float] = []
    gross: list[float] = []
    hits: list[bool] = []
    ticket_counts: list[float] = []
    for offset, selection in zip(panel.eval_offsets, selections, strict=True):
        row = materialized_period(panel, offset, selection)
        nets.append(row["net"])
        stakes.append(row["stake"])
        gross.append(row["gross"])
        hits.append(bool(row["hit"]))
        ticket_counts.append(row["ticket_count"])
    return nets, stakes, gross, hits, ticket_counts


def materialized_period(panel: Panel, offset: int, selection: tuple[int, float] | None) -> dict[str, float | bool]:
    if selection is None:
        return {"stake": 0.0, "gross": 0.0, "net": 0.0, "hit": False, "ticket_count": 0.0}
    action_index = selection[0]
    hit = bool(panel.hit[action_index, offset])
    gross = THREED_PRIZES["zhixuan"] if hit else 0.0
    stake = float(panel.stakes[action_index])
    return {"stake": stake, "gross": gross, "net": gross - stake, "hit": hit, "ticket_count": float(panel.tickets[action_index])}


def selected_counts(panel: Panel, selections: Sequence[tuple[int, float] | None]) -> list[dict[str, Any]]:
    counter = Counter(panel.candidates[item[0]].name for item in selections if item is not None)
    return [{"action": name, "count": count} for name, count in counter.most_common(12)]


def selection_payload(selections: Sequence[tuple[int, float] | None]) -> list[dict[str, Any]]:
    rows = []
    for item in selections:
        rows.append({"action_index": item[0], "score": round(float(item[1]), 8)} if item else {"action_index": None, "score": None})
    return rows


def random_action_null(
    panel: Panel,
    selections: Sequence[tuple[int, float] | None],
    model_roi: float,
    replicates: int,
) -> dict[str, Any]:
    active = [(offset, item[0]) for offset, item in zip(panel.eval_offsets, selections, strict=True) if item is not None]
    if not active:
        return {"status": "not_applicable", "reason": "selector placed no bets"}
    rng = random.Random("stage116_random_action_null")
    null_rois = [random_action_roi(panel, active, rng) for _ in range(replicates)]
    null_rois.sort()
    geq = sum(1 for value in null_rois if value >= model_roi)
    return {
        "status": "ok",
        "replicates": replicates,
        "null_roi_mean": round(mean(null_rois), 8),
        "null_roi_p95": round(null_rois[int(0.95 * len(null_rois))], 8),
        "null_roi_max": round(null_rois[-1], 8),
        "null_p_value": round((geq + 1) / (replicates + 1), 8),
    }


def random_action_roi(panel: Panel, active: Sequence[tuple[int, int]], rng: random.Random) -> float:
    total_net = total_stake = 0.0
    for offset, action_index in active:
        tier = panel.candidates[action_index].tier
        choices = panel.action_indices_by_tier[tier]
        random_index = int(choices[rng.randrange(len(choices))])
        total_net += float(panel.net[random_index, offset])
        total_stake += float(panel.stakes[random_index])
    return total_net / total_stake if total_stake else 0.0


def fixed_baselines(panel: Panel) -> dict[str, Any]:
    rows = [no_buy_baseline(panel)]
    for tier in ("micro30", "budget100", "budget150", "all"):
        rows.extend(fixed_pretrain_rows(panel, tier))
    return {"rows": rows}


def no_buy_baseline(panel: Panel) -> dict[str, Any]:
    empty = [None for _ in panel.eval_offsets]
    return {**summarize_selections(panel, empty, "NO_BUY"), "action": "NO_BUY"}


def fixed_pretrain_rows(panel: Panel, tier: str) -> list[dict[str, Any]]:
    indices = top_pretrain_actions(panel, tier, TOP_FIXED_PER_TIER)
    rows = []
    for action_index in indices:
        selections = [(int(action_index), 0.0) for _ in panel.eval_offsets]
        summary = summarize_selections(panel, selections, f"fixed_pretrain_best_{tier}")
        rows.append({**summary, "action": panel.candidates[int(action_index)].name})
    return rows


def top_pretrain_actions(panel: Panel, tier: str, count: int) -> np.ndarray:
    indices = panel.action_indices_by_tier[tier]
    eval_start = panel.eval_offsets[0]
    net = panel.net_cum[:, eval_start] - panel.net_cum[:, 0]
    stake = panel.stakes * float(eval_start)
    roi = divide(net, stake)
    hit_rate = (panel.hit_cum[:, eval_start] - panel.hit_cum[:, 0]) / float(eval_start)
    score = roi + (hit_rate - panel.random_hit)
    local = indices[np.argsort(score[indices])[::-1]]
    return local[:count]


def forward_shadow(panel: Panel) -> dict[str, Any]:
    offset = len(panel.period_indices)
    target_period = str(int(panel.rows[-1]["period"]) + 1)
    rows = {}
    for selector in selectors():
        selection = choose_action(panel, offset, selector)
        rows[selector.name] = forward_row(panel, target_period, selector.name, selection)
    return {"target_period": target_period, "selectors": rows}


def forward_row(panel: Panel, target_period: str, name: str, selection: tuple[int, float] | None) -> dict[str, Any]:
    if selection is None:
        return {"selector": name, "target_period": target_period, "action": "NO_BUY", "ticket_count": 0, "stake_per_period": 0.0, "pools": {}, "score": 0.0}
    candidate = panel.candidates[selection[0]]
    return {
        "selector": name,
        "target_period": target_period,
        "action": candidate.name,
        "tier": candidate.tier,
        "rules": list(candidate.rules),
        "window": candidate.window,
        "widths": list(candidate.widths),
        "widths_label": width_label(candidate.widths),
        "ticket_count": ticket_count(candidate.widths),
        "stake_per_period": stake_per_period(candidate.widths),
        "pools": format_pools(pools_for(panel.rows, len(panel.rows), candidate)),
        "score": round(float(selection[1]), 8),
    }


def decision_log(panel: Panel, selections_payload: Sequence[Mapping[str, Any]], selector_name: str) -> list[dict[str, Any]]:
    rows = []
    tail_offsets = panel.eval_offsets[-DECISION_LOG_LIMIT:]
    tail_payload = selections_payload[-DECISION_LOG_LIMIT:]
    for offset, item in zip(tail_offsets, tail_payload, strict=True):
        rows.append(decision_row(panel, offset, item, selector_name))
    return rows


def decision_row(panel: Panel, offset: int, item: Mapping[str, Any], selector_name: str) -> dict[str, Any]:
    period = str(panel.rows[panel.period_indices[offset]]["period"])
    action_index = item.get("action_index")
    if action_index is None:
        return {"selector": selector_name, "period": period, "action": "NO_BUY", "ticket_count": 0, "stake": 0.0, "pools": {}, "hit": False, "net": 0.0}
    candidate = panel.candidates[int(action_index)]
    materialized = materialized_period(panel, offset, (int(action_index), float(item.get("score") or 0.0)))
    return {
        "selector": selector_name,
        "period": period,
        "action": candidate.name,
        "ticket_count": ticket_count(candidate.widths),
        "stake": stake_per_period(candidate.widths),
        "pools": format_pools(pools_for(panel.rows, panel.period_indices[offset], candidate)),
        "hit": bool(materialized["hit"]),
        "net": materialized["net"],
    }


def best_buying_selector(rows: Mapping[str, Mapping[str, Any]]) -> str:
    active = [row for row in rows.values() if int(row["buy_periods"]) > 0]
    if not active:
        raise ValueError("Stage116 produced no buying selector")
    best = max(active, key=lambda row: (float(row["total_net"]), float(row["roi"]), -float(row["total_stake"])))
    return str(best["name"])


def lottery_verdict(selector_rows: Mapping[str, Mapping[str, Any]], fixed: Mapping[str, Any]) -> dict[str, Any]:
    best = selector_rows[best_buying_selector(selector_rows)]
    fixed_best = max(fixed.get("rows") or [], key=lambda row: float(row.get("total_net", 0.0)))
    return {
        "production_allowed": False,
        "best_selector": best["name"],
        "best_selector_roi": best["roi"],
        "best_selector_net": best["total_net"],
        "best_fixed": fixed_best.get("name"),
        "best_fixed_net": fixed_best.get("total_net"),
        "no_buy_dominates": bool(float(best["total_net"]) < 0.0),
        "recommendation": "dynamic router is a shadow strategy audit; do not treat less-negative OOS as positive EV",
    }


def pools_for(rows: Sequence[Mapping[str, Any]], index: int, candidate: Candidate) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    pools = []
    for position, rule in enumerate(candidate.rules):
        request = RuleRequest(rule=rule, window=candidate.window, position=position)
        pools.append(rank_digits(rows, index, request)[: candidate.widths[position]])
    return tuple(pools)  # type: ignore[return-value]


def format_pools(pools: Sequence[Sequence[int]]) -> dict[str, str]:
    return {name: "".join(str(digit) for digit in pools[index]) for index, name in enumerate(POSITION_NAMES)}


def data_scope(panel: Panel) -> dict[str, Any]:
    first = panel.rows[panel.period_indices[panel.eval_offsets[0]]]
    last = panel.rows[panel.period_indices[panel.eval_offsets[-1]]]
    return {
        "eval_periods": len(panel.eval_offsets),
        "eval_first_period": first["period"],
        "eval_latest_period": last["period"],
        "pretrain_periods": panel.eval_offsets[0],
    }


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage116_digit3_dynamic_strategy",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "digit3 positional fushi needs a per-period strategy router, not a fixed pool",
        "config": config_payload(config),
        "lotteries": list(reports),
        "verdict": overall_verdict(reports),
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "lotteries": list(config.lotteries),
        "output_dir": str(config.output_dir),
        "eval_periods": config.eval_periods,
        "pretrain_periods": config.pretrain_periods,
        "rank_windows": list(RANK_WINDOWS),
        "selector_windows": list(SELECTOR_WINDOWS),
        "budget_tiers": [f"{name}={bounds[0]}..{bounds[1]}" for name, bounds in BUDGETS.items()],
        "selector_count": len(selectors()),
    }


def overall_verdict(_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "production_allowed": False,
        "recommendation": "use Stage116 as dynamic shadow research only; promote nothing without future archived forward wins",
        "known_risk": "rolling action selection can still overfit noisy iid digit outcomes; random-action null is diagnostic, not proof of edge",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage116_digit3_dynamic_strategy_report.json", dict(payload))
    (output_dir / "stage116_digit3_dynamic_strategy_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="3d,pl3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=EVAL_PERIODS)
    parser.add_argument("--pretrain-periods", type=int, default=PRETRAIN_PERIODS)
    parser.add_argument("--random-null-replicates", type=int, default=RANDOM_NULL_REPLICATES)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    lotteries = tuple(part.strip() for part in args.lotteries.split(",") if part.strip())
    return Config(lotteries, args.output_dir, args.eval_periods, args.pretrain_periods, args.random_null_replicates)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
