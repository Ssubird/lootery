"""Stage113 - hybrid mainline + independent jackpot portfolios."""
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

from co_data_mingpan.evaluation.roi import BASE_STAKE, PLAY_SIZE
from experiments.stage111_jackpot_exposure import run as s111
from experiments.stage112_independent_jackpot import run as s112
from experiments.stage113_hybrid_jackpot.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v153_stage113_hybrid_jackpot_20260603"
PLAN_DEFS = {
    "main10_plus_cold2": ("x5_data_two_swap5_10", ("cold30_x5_d1_t4",)),
    "main10_plus_prev6": ("x5_data_two_swap5_10", ("prev_x5_d3_t3",)),
    "main10_plus_cold10": ("x5_data_two_swap5_10", ("cold20_x5_wheel_v7_t3",)),
    "main10_plus_prev30": ("x5_data_two_swap5_10", ("prev_x5_d1_t6",)),
    "main10_plus_x8x7": ("x5_data_two_swap5_10", ("prev_x8_d1_t7", "cold30_x7_d1_t6")),
    "hybrid12_plus_cold2": ("hybrid_x5_10_x8_2", ("cold30_x5_d1_t4",)),
    "hybrid12_plus_prev6": ("hybrid_x5_10_x8_2", ("prev_x5_d3_t3",)),
    "diverse10_plus_prev6": ("x5_diverse_all_10", ("prev_x5_d3_t3",)),
    "diverse10_plus_x8x7": ("x5_diverse_all_10", ("prev_x8_d1_t7", "cold30_x7_d1_t6")),
}


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    history_path: Path = s112.s88.DEFAULT_HISTORY
    predict_path: Path = s112.s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    recent_periods: int = 240
    long_periods: int = 720
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class Runtime:
    main_contexts: tuple[s111.PeriodContext, ...]
    draws: tuple[s112.s88.Draw, ...]
    matrix: np.ndarray
    cumulative: np.ndarray
    plans: Mapping[str, s112.Plan]
    index_by_period: Mapping[str, int]


def run(config: Config) -> dict[str, Any]:
    runtime = build_runtime(config)
    rows = evaluate_all(runtime)
    recent_rows = {name: values[-config.recent_periods :] for name, values in rows.items()}
    payload = payload_for(config, rows, recent_rows, forward(runtime))
    write_outputs(payload, config.output_dir)
    return payload


def build_runtime(config: Config) -> Runtime:
    historical, _current = s111.runtime_events(s111.Config(config.config_path, config.output_dir))
    main_contexts = s111.historical_contexts(s111.Config(config.config_path, config.output_dir, long_periods=config.long_periods), historical)
    draws = tuple(s112.s88.load_history(config.history_path))
    matrix = s112.s88.draw_matrix(draws)
    cumulative = s112.s88.cumulative_matrix(matrix)
    plans = {s112.plan_from_spec(spec).name: s112.plan_from_spec(spec) for spec in s112.PLAN_SPECS}
    index_by_period = {draw.period: index for index, draw in enumerate(draws)}
    return Runtime(main_contexts, draws, matrix, cumulative, plans, index_by_period)


def evaluate_all(runtime: Runtime) -> dict[str, tuple[dict[str, Any], ...]]:
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in PLAN_DEFS}
    for context in runtime.main_contexts:
        artifacts = s111.period_artifacts(context)
        rankings = independent_rankings(runtime, context.period)
        for name in PLAN_DEFS:
            legs = hybrid_legs(artifacts, rankings, runtime.plans, name)
            out[name].append({"period": context.period, "legs": s111.legs_payload(legs), **s111.evaluate_legs(legs, context.actual)})
    return {name: tuple(rows) for name, rows in out.items()}


def independent_rankings(runtime: Runtime, period: str) -> Mapping[str, Sequence[int]]:
    index = runtime.index_by_period.get(period)
    if index is None:
        raise ValueError(f"period not found in raw history: {period}")
    return s112.s88.ranking_sources(runtime.matrix, runtime.cumulative, index)


def hybrid_legs(
    artifacts: s111.PeriodArtifacts,
    rankings: Mapping[str, Sequence[int]],
    independent_plans: Mapping[str, s112.Plan],
    name: str,
) -> tuple[s111.Leg, ...]:
    main_name, independent_names = PLAN_DEFS[name]
    legs = list(s111.plan_legs(artifacts, main_name))
    for independent_name in independent_names:
        plan = independent_plans[independent_name]
        tickets = s112.plan_tickets(rankings[plan.source], plan)
        legs.append(s111.Leg(plan.play, tickets, plan.multiplier, independent_name))
    return tuple(legs)


def summarize_all(rows_by_plan: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {name: summarize(name, tuple(rows)) for name, rows in rows_by_plan.items()}


def summarize(name: str, rows: tuple[Mapping[str, Any], ...]) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    no_top = np.asarray([float(row["net_no_top"]) for row in rows], dtype=np.float64)
    top = np.asarray([float(row["top_events"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": name,
        "periods": len(rows),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": ratio(float(net.sum()), total_stake),
        "total_net_no_top": round(float(no_top.sum()), 4),
        "no_top_roi": ratio(float(no_top.sum()), total_stake),
        "top_event_periods": int(np.count_nonzero(top)),
        "top_event_count": int(top.sum()),
        "positive_periods": int(np.count_nonzero(net > 0)),
        "best_period_net": round(float(net.max()), 4) if len(net) else 0.0,
        "best_win_share": s111.best_win_share(net),
        "remove_best_roi": s111.remove_best_roi(net, stake),
        "max_drawdown": round(float(s111.s108.s104.max_drawdown(net)), 4),
        "avg_stake": round(float(stake.mean()), 4) if len(stake) else 0.0,
        "avg_ticket_count": round(float(np.mean([row["ticket_count"] for row in rows])), 6) if rows else 0.0,
        "avg_unique_numbers": round(float(np.mean([row["unique_numbers"] for row in rows])), 6) if rows else 0.0,
    }


def ratio(value: float, denom: float) -> float:
    return round(float(value / denom), 6) if denom else 0.0


def top_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in sorted(
            metrics.values(),
            key=lambda row: (
                -int(row["top_event_periods"]),
                -float(row["remove_best_roi"]),
                float(row["best_win_share"]),
                float(row["max_drawdown"]),
                row["name"],
            ),
        )
    ]


def forward(runtime: Runtime) -> dict[str, Any]:
    context = runtime.main_contexts[-1]
    artifacts = s111.period_artifacts(context)
    rankings = s112.s88.ranking_sources(runtime.matrix, runtime.cumulative, len(runtime.draws))
    out = {}
    for name in PLAN_DEFS:
        legs = hybrid_legs(artifacts, rankings, runtime.plans, name)
        out[name] = {
            "stake": sum(BASE_STAKE * leg.multiplier * len(leg.tickets) for leg in legs),
            "ticket_count": sum(len(leg.tickets) for leg in legs),
            "top_prob_approx": top_probability_approx(legs),
            "legs": s111.legs_payload(legs),
        }
    return out


def top_probability_approx(legs: Sequence[s111.Leg]) -> float:
    miss = 1.0
    for leg in legs:
        size = PLAY_SIZE[leg.play]
        p = comb(20, size) / comb(80, size)
        miss *= (1.0 - p) ** len(leg.tickets)
    return float(1.0 - miss)


def payload_for(
    config: Config,
    long_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    recent_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    forward_rows: Mapping[str, Any],
) -> dict[str, Any]:
    recent_metrics = summarize_all(recent_rows)
    long_metrics = summarize_all(long_rows)
    return {
        "stage": "stage113_hybrid_jackpot",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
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
        "recommendation": "hybrid jackpot portfolios remain shadow-only; compare tail exposure under fixed budgets",
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "history_path": str(config.history_path),
        "output_dir": str(config.output_dir),
        "recent_periods": config.recent_periods,
        "long_periods": config.long_periods,
        "plan_count": len(PLAN_DEFS),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage113_hybrid_jackpot_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage113_hybrid_jackpot_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "keno8.yaml")
    parser.add_argument("--history", type=Path, default=s112.s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s112.s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recent-periods", type=int, default=240)
    parser.add_argument("--long-periods", type=int, default=720)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(args.config, args.history, args.predict, args.output_dir, int(args.recent_periods), int(args.long_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
