"""Stage112 - independent jackpot exposure audit.

Audits jackpot-oriented tickets built only from previous draw, cold-window, and
gap rankings. This is a comparison against Stage111 mainline-dependent exposure
and a fixed-action replay of the old Stage100 jackpot action family.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import comb
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import BASE_STAKE, PLAY_SIZE, evaluate_tickets, prize_for_hits
from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage112_independent_jackpot.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v152_stage112_independent_jackpot_20260603"
LEGACY_STAGE100_GLOB = "v*_stage100_dual_model_xuan10_search_*/stage100_dual_model_xuan10_search_report.json"
PLAN_SPECS = (
    ("prev_x5_d1_t6", "prev_draw", "xuan5", "dantuo", {"dan": 1, "tuo": 6}),
    ("prev_x5_d3_t3", "prev_draw", "xuan5", "dantuo", {"dan": 3, "tuo": 3}),
    ("cold30_x5_d1_t4", "cold_w30", "xuan5", "dantuo", {"dan": 1, "tuo": 4}),
    ("cold20_x5_wheel_v7_t3", "cold_w20", "xuan5", "wheel", {"pool_size": 7, "t": 3}),
    ("prev_x5_wheel_v8_t3", "prev_draw", "xuan5", "wheel", {"pool_size": 8, "t": 3}),
    ("cold240_x5_wheel_v9_t3", "cold_w240", "xuan5", "wheel", {"pool_size": 9, "t": 3}),
    ("prev_x8_d1_t7", "prev_draw", "xuan8", "dantuo", {"dan": 1, "tuo": 7}),
    ("blend_x8_d2_t7", "blend_cold_gap", "xuan8", "dantuo", {"dan": 2, "tuo": 7}),
    ("cold30_x7_d1_t6", "cold_w30", "xuan7", "dantuo", {"dan": 1, "tuo": 6}),
    ("blend_x5_single_5x", "blend_cold_gap", "xuan5", "single_5x", {"k": 5}),
)


@dataclass(frozen=True)
class Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    recent_periods: int = 240
    long_periods: int = 720


@dataclass(frozen=True)
class Plan:
    name: str
    source: str
    play: str
    mode: str
    params: Mapping[str, int]
    multiplier: int = 1


def run(config: Config) -> dict[str, Any]:
    draws = tuple(s88.load_history(config.history_path))
    matrix = s88.draw_matrix(draws)
    cumulative = s88.cumulative_matrix(matrix)
    positions = tuple(range(max(480, len(draws) - config.long_periods), len(draws)))
    plans = tuple(plan_from_spec(row) for row in PLAN_SPECS)
    rows = evaluate_all(draws, matrix, cumulative, positions, plans)
    recent_rows = {name: values[-config.recent_periods :] for name, values in rows.items()}
    payload = payload_for(config, rows, recent_rows, forward(draws, matrix, cumulative, plans), legacy_stage100())
    write_outputs(payload, config.output_dir)
    return payload


def plan_from_spec(spec: tuple[str, str, str, str, Mapping[str, int]]) -> Plan:
    name, source, play, mode, params = spec
    multiplier = 5 if mode == "single_5x" else 1
    actual_mode = "single" if mode == "single_5x" else mode
    return Plan(name, source, play, actual_mode, params, multiplier)


def evaluate_all(
    draws: Sequence[s88.Draw],
    matrix: np.ndarray,
    cumulative: np.ndarray,
    positions: Sequence[int],
    plans: Sequence[Plan],
) -> dict[str, tuple[dict[str, Any], ...]]:
    out: dict[str, list[dict[str, Any]]] = {plan.name: [] for plan in plans}
    for index in positions:
        rankings = s88.ranking_sources(matrix, cumulative, index)
        actual = draws[index].numbers
        for plan in plans:
            tickets = plan_tickets(rankings[plan.source], plan)
            out[plan.name].append({"period": draws[index].period, "tickets": [list(t) for t in tickets], **evaluate_plan(plan, tickets, actual)})
    return {name: tuple(rows) for name, rows in out.items()}


def plan_tickets(ranking: Sequence[int], plan: Plan) -> tuple[tuple[int, ...], ...]:
    spec = s88.StrategySpec(plan.name, plan.play, plan.mode, plan.params, 1)
    return s88.build_tickets(ranking, spec)


def evaluate_plan(plan: Plan, tickets: Sequence[Sequence[int]], actual: frozenset[int]) -> dict[str, Any]:
    ev = evaluate_tickets(tickets, actual, play=plan.play, multiplier=plan.multiplier)
    top_gross, exact_count, best_hits = top_stats(plan, tickets, actual)
    return {
        "stake": float(ev.stake),
        "gross": float(ev.gross_prize),
        "net": float(ev.net_profit),
        "net_no_top": float(ev.gross_prize - top_gross - ev.stake),
        "best_hits": int(best_hits),
        "exact_top": int(exact_count),
        "ticket_count": int(len(tickets)),
    }


def top_stats(plan: Plan, tickets: Sequence[Sequence[int]], actual: frozenset[int]) -> tuple[float, int, int]:
    size = PLAY_SIZE[plan.play]
    prize = prize_for_hits(plan.play, size, plan.multiplier)
    exact = 0
    best = 0
    for ticket in tickets:
        hits = len(set(ticket) & actual)
        best = max(best, hits)
        exact += int(hits == size)
    return float(exact * prize), exact, best


def summarize_all(rows_by_plan: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {name: summarize(name, tuple(rows)) for name, rows in rows_by_plan.items()}


def summarize(name: str, rows: tuple[Mapping[str, Any], ...]) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    no_top = np.asarray([float(row["net_no_top"]) for row in rows], dtype=np.float64)
    exact = np.asarray([float(row["exact_top"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": name,
        "periods": len(rows),
        "bet_periods": int(np.count_nonzero(stake)),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": ratio(float(net.sum()), total_stake),
        "total_net_no_top": round(float(no_top.sum()), 4),
        "no_top_roi": ratio(float(no_top.sum()), total_stake),
        "exact_top_periods": int(np.count_nonzero(exact)),
        "exact_top_count": int(exact.sum()),
        "positive_periods": int(np.count_nonzero(net > 0)),
        "best_period_net": round(float(net.max()), 4) if len(net) else 0.0,
        "best_win_share": best_win_share(net),
        "remove_best_roi": remove_best_roi(net, stake),
        "max_drawdown": round(float(s88.max_drawdown(net)), 4),
        "avg_ticket_count": round(float(np.mean([row["ticket_count"] for row in rows])), 6) if rows else 0.0,
    }


def ratio(value: float, denom: float) -> float:
    return round(float(value / denom), 6) if denom else 0.0


def best_win_share(net: np.ndarray) -> float:
    positives = net[net > 0]
    if positives.size == 0:
        return 1.0
    return round(float(positives.max() / max(positives.sum(), 1.0)), 6)


def remove_best_roi(net: np.ndarray, stake: np.ndarray) -> float:
    if len(net) <= 1:
        return 0.0
    best = int(np.argmax(net))
    return ratio(float(np.delete(net, best).sum()), float(np.delete(stake, best).sum()))


def top_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in sorted(
            metrics.values(),
            key=lambda row: (
                -int(row["exact_top_periods"]),
                -float(row["remove_best_roi"]),
                float(row["best_win_share"]),
                row["name"],
            ),
        )
    ]


def forward(
    draws: Sequence[s88.Draw],
    matrix: np.ndarray,
    cumulative: np.ndarray,
    plans: Sequence[Plan],
) -> dict[str, Any]:
    rankings = s88.ranking_sources(matrix, cumulative, len(draws))
    out = {}
    for plan in plans:
        tickets = plan_tickets(rankings[plan.source], plan)
        out[plan.name] = {
            "source": plan.source,
            "play": plan.play,
            "mode": plan.mode,
            "multiplier": plan.multiplier,
            "ticket_count": len(tickets),
            "stake": float(BASE_STAKE * plan.multiplier * len(tickets)),
            "top_prob_approx": top_probability(plan.play, len(tickets)),
            "tickets": [list(ticket) for ticket in tickets],
        }
    return out


def top_probability(play: str, tickets: int) -> float:
    size = PLAY_SIZE[play]
    single = comb(20, size) / comb(80, size)
    return float(1.0 - (1.0 - single) ** tickets)


def legacy_stage100() -> dict[str, Any]:
    paths = sorted((ROOT / "reports" / "experiments").glob(LEGACY_STAGE100_GLOB))
    if not paths:
        return {"exists": False}
    path = max(paths, key=lambda item: item.stat().st_mtime)
    payload = json.loads(path.read_text(encoding="utf-8"))
    jackpot = payload.get("jackpot_model") or {}
    return {
        "exists": True,
        "report_path": relative(path),
        "best_rule": jackpot.get("best_rule") or {},
        "by_play_best": jackpot.get("by_play_best") or {},
        "forward": (payload.get("forward_models") or {}).get("jackpot_model") or {},
    }


def payload_for(
    config: Config,
    long_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    recent_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    forward_rows: Mapping[str, Any],
    legacy: Mapping[str, Any],
) -> dict[str, Any]:
    recent_metrics = summarize_all(recent_rows)
    long_metrics = summarize_all(long_rows)
    return {
        "stage": "stage112_independent_jackpot",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
        "legacy_stage100": legacy,
        "recent_metrics": recent_metrics,
        "long_metrics": long_metrics,
        "top_recent": top_rows(recent_metrics),
        "top_long": top_rows(long_metrics),
        "forward": forward_rows,
        "verdict": verdict(recent_metrics, long_metrics),
    }


def verdict(
    recent_metrics: Mapping[str, Mapping[str, Any]],
    long_metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    best_recent = top_rows(recent_metrics)[0]
    best_long = top_rows(long_metrics)[0]
    return {
        "production_allowed": False,
        "best_recent": best_recent["name"],
        "best_long": best_long["name"],
        "recommendation": "independent jackpot actions remain shadow-only; compare exposure, not EV",
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "recent_periods": config.recent_periods,
        "long_periods": config.long_periods,
        "plan_count": len(PLAN_SPECS),
    }


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage112_independent_jackpot_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage112_independent_jackpot_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recent-periods", type=int, default=240)
    parser.add_argument("--long-periods", type=int, default=720)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(args.history, args.predict, args.output_dir, int(args.recent_periods), int(args.long_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
