"""Stage105 - selective neighbor router across mainline and Stage103 arms."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import load_config
from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.evaluation.roi import evaluate_tickets
from co_data_mingpan.fusion.source_set import build_runtime_source_set
from experiments.stage103_multi_action_portfolio import run as s103
from experiments.stage104_mainline_neighbor_purchase import run as s104
from experiments.stage105_selective_neighbor_router.reporting import markdown


DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v139_stage105_selective_neighbor_router_20260602"
MAIN_SOURCES = ("data_line", "fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")
STAGE103_POLICIES = ("yield_top_budget5", "single_dual_model", "jackpot_tail_budget20")
BLOCK_SIZE = 60
SUPPORT_BONUS = 12.0


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = 240
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArmRow:
    period: str
    arm: str
    actual: frozenset[int]
    tickets: Mapping[str, tuple[tuple[int, ...], ...]]
    row: Mapping[str, float]


@dataclass(frozen=True)
class PortfolioPolicy:
    name: str
    kind: str
    arms: tuple[str, ...] = ()
    window: int = 60
    budget: int = 1
    threshold: float = 0.0


def run(config: Config) -> dict[str, Any]:
    sources = build_runtime_source_set(load_config(config.config_path))
    events = s104.build_event_panel(sources.historical)
    current = s104.build_current_panel(sources.current, s104.Stage104Config(
        config_path=config.config_path,
        extra_actual_period=config.extra_actual_period,
        extra_actual_numbers=config.extra_actual_numbers,
    ))
    arm_rows = build_all_arm_rows(config, events)
    current_arms = build_current_arms(current, config)
    policies = portfolio_policies()
    portfolios = {policy.name: evaluate_portfolio(policy, arm_rows) for policy in policies}
    payload = payload_for(config, arm_rows, portfolios, current_arms, policies)
    write_outputs(payload, config.output_dir)
    return payload


def build_all_arm_rows(
    config: Config,
    events: Mapping[str, Sequence[s104.Event]],
) -> dict[str, dict[str, ArmRow]]:
    rows: dict[str, dict[str, ArmRow]] = {}
    by_period = period_sources(events)
    for arm, source, mode in mainline_arm_specs():
        rows[arm] = mainline_arm_rows(events.get(source, ()), by_period, arm, mode, config.eval_periods)
    rows.update(stage103_arm_rows(config))
    return rows


def period_sources(events: Mapping[str, Sequence[s104.Event]]) -> dict[str, dict[str, s104.Event]]:
    out: dict[str, dict[str, s104.Event]] = {}
    for model, model_events in events.items():
        for event in model_events:
            out.setdefault(event.period, {})[model] = event
    return out


def mainline_arm_specs() -> tuple[tuple[str, str, str], ...]:
    sources = ("data_line", "fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")
    plays = ("xuan3", "xuan4", "xuan5", "xuan7", "xuan8")
    prefix = {
        "data_line": "data",
        "fusion_line": "fusion",
        "residual_attention_line": "resid",
        "rrf_fusion_residual_ml": "rrf",
    }
    return tuple((f"{prefix[source]}_halo{play_size(play)}_c1", source, f"consensus1_{play}") for source in sources for play in plays)


def mainline_arm_rows(
    events: Sequence[s104.Event],
    by_period: Mapping[str, Mapping[str, s104.Event]],
    arm: str,
    mode: str,
    eval_periods: int,
) -> dict[str, ArmRow]:
    out = {}
    for event in s104.scope_events(events, eval_periods):
        tickets = mainline_tickets(event, by_period.get(event.period, {}), mode)
        out[event.period] = ArmRow(event.period, arm, event.actual, tickets, evaluate_grouped(tickets, event.actual))
    return out


def mainline_tickets(
    event: s104.Event,
    period_sources: Mapping[str, s104.Event],
    mode: str,
) -> dict[str, tuple[tuple[int, ...], ...]]:
    min_support, play = parse_consensus_mode(mode)
    size = play_size(play)
    base = event.ranked[: min(5, size)]
    pool = selective_halo_pool(base, event.ranked, period_sources, event.model, size, min_support)
    return {play: (tuple(sorted(pool)),)}


def parse_consensus_mode(mode: str) -> tuple[int, str]:
    if mode.startswith("consensus1_"):
        return 1, mode.removeprefix("consensus1_")
    if mode.startswith("consensus2_"):
        return 2, mode.removeprefix("consensus2_")
    raise ValueError(f"unknown consensus mode: {mode}")


def selective_halo_pool(
    base: Sequence[int],
    ranking: Sequence[int],
    period_sources: Mapping[str, s104.Event],
    source_name: str,
    size: int,
    min_support: int,
) -> tuple[int, ...]:
    values = set(int(number) for number in base)
    score = s104.rank_score(ranking)
    for number in neighbor_candidates(base):
        if support_count(number, period_sources, source_name) >= min_support:
            values.add(number)
    for number in s104.halo_pool(base, score, size):
        values.add(number)
        if len(values) >= size:
            break
    return tuple(sorted(values, key=lambda number: (-effective_score(number, base, score, period_sources, source_name), number))[:size])


def effective_score(
    number: int,
    base: Sequence[int],
    score: Mapping[int, float],
    period_sources: Mapping[str, s104.Event],
    source_name: str,
) -> float:
    base_bonus = 4.0 if int(number) in set(base) else 0.0
    return float(score.get(number, 0.0) + SUPPORT_BONUS * support_count(number, period_sources, source_name) + base_bonus)


def neighbor_candidates(base: Sequence[int]) -> tuple[int, ...]:
    values = set()
    for number in base:
        for candidate in (int(number) - 1, int(number) + 1):
            if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER and candidate not in base:
                values.add(candidate)
    return tuple(values)


def support_count(number: int, period_sources: Mapping[str, s104.Event], source_name: str) -> int:
    count = 0
    for name, event in period_sources.items():
        if name == source_name:
            continue
        if int(number) in set(event.ranked[:12]):
            count += 1
    return count


def play_size(play: str) -> int:
    return int(play.replace("xuan", ""))


def stage103_arm_rows(config: Config) -> dict[str, dict[str, ArmRow]]:
    rows = {name: {} for name in STAGE103_POLICIES}
    with s103.s100.full_play_space():
        context = s103.build_context(s103.Stage103Config(eval_periods=config.eval_periods))
        policies = {policy.name: policy for policy in s103.policy_specs()}
        for pos in context.eval_positions:
            draw_index = context.data.period_indices[pos]
            draw = context.data.draws[draw_index]
            rankings = s103.s88.ranking_sources(context.data.matrix, context.data.cumulative, draw_index)
            for name in STAGE103_POLICIES:
                actions = s103.select_actions(context, policies[name], pos)
                tickets = s103.grouped_tickets(context.data, rankings, actions)
                rows[name][draw.period] = ArmRow(draw.period, name, draw.numbers, tickets, evaluate_grouped(tickets, draw.numbers))
    return rows


def evaluate_grouped(tickets: Mapping[str, Sequence[Sequence[int]]], actual: frozenset[int]) -> dict[str, float]:
    row = {"stake": 0.0, "gross": 0.0, "net": 0.0, "net_no_top": 0.0, "best_hits": 0.0, "ticket_count": 0.0}
    for play, values in tickets.items():
        ev = evaluate_tickets(values, actual, play=play)
        top = s104.top_prize_gross(values, actual, play)
        row["stake"] += float(ev.stake)
        row["gross"] += float(ev.gross_prize)
        row["net"] += float(ev.net_profit)
        row["net_no_top"] += float(ev.gross_prize - top - ev.stake)
        row["ticket_count"] += float(len(values))
        row["best_hits"] = max(row["best_hits"], float(s104.best_hits(values, actual)))
    return row


def build_current_arms(current: Mapping[str, s104.Event], config: Config) -> dict[str, Any]:
    by_period = {event.period: current for event in current.values()}
    out = {}
    for arm, source, mode in mainline_arm_specs():
        if source not in current:
            continue
        event = current[source]
        tickets = mainline_tickets(event, by_period.get(event.period, {}), mode)
        out[arm] = current_payload(tickets, event.actual)
    out.update(current_stage103_arms(config))
    return out


def current_stage103_arms(config: Config) -> dict[str, Any]:
    out = {}
    with s103.s100.full_play_space():
        context = s103.build_context(s103.Stage103Config(eval_periods=config.eval_periods))
        policies = {policy.name: policy for policy in s103.policy_specs()}
        pos = len(context.data.period_indices)
        rankings = s103.s88.ranking_sources(context.data.matrix, context.data.cumulative, len(context.data.draws))
        actual = frozenset(config.extra_actual_numbers)
        for name in STAGE103_POLICIES:
            actions = s103.select_actions(context, policies[name], pos)
            tickets = s103.grouped_tickets(context.data, rankings, actions)
            out[name] = current_payload(tickets, actual)
    return out


def current_payload(tickets: Mapping[str, Sequence[Sequence[int]]], actual: frozenset[int]) -> dict[str, Any]:
    row = evaluate_grouped(tickets, actual) if actual else None
    return {"tickets_by_play": {play: [list(ticket) for ticket in values] for play, values in tickets.items()}, "evaluation": row}


def portfolio_policies() -> tuple[PortfolioPolicy, ...]:
    return (
        PortfolioPolicy("static_data_halo3_c1", "static", ("data_halo3_c1",)),
        PortfolioPolicy("static_data_halo4_c1", "static", ("data_halo4_c1",)),
        PortfolioPolicy("static_data_halo5_c1", "static", ("data_halo5_c1",)),
        PortfolioPolicy("static_data_halo7_c1", "static", ("data_halo7_c1",)),
        PortfolioPolicy("static_data_halo8_c1", "static", ("data_halo8_c1",)),
        PortfolioPolicy("static_resid_halo3_c1", "static", ("resid_halo3_c1",)),
        PortfolioPolicy("static_resid_halo4_c1", "static", ("resid_halo4_c1",)),
        PortfolioPolicy("static_resid_halo5_c1", "static", ("resid_halo5_c1",)),
        PortfolioPolicy("static_resid_halo7_c1", "static", ("resid_halo7_c1",)),
        PortfolioPolicy("static_rrf_halo5_c1", "static", ("rrf_halo5_c1",)),
        PortfolioPolicy("static_rrf_halo7_c1", "static", ("rrf_halo7_c1",)),
        PortfolioPolicy("static_stage103_yield", "static", ("yield_top_budget5",)),
        PortfolioPolicy("static_stage103_single_dual", "static", ("single_dual_model",)),
        PortfolioPolicy("hybrid_data8_c1_yield", "static", ("data_halo8_c1", "yield_top_budget5")),
        PortfolioPolicy("hybrid_data5_c1_yield", "static", ("data_halo5_c1", "yield_top_budget5")),
        PortfolioPolicy("hybrid_data7_c1_yield", "static", ("data_halo7_c1", "yield_top_budget5")),
        PortfolioPolicy("router_no_top_w40_b1", "rolling", window=40, budget=1, threshold=0.0),
        PortfolioPolicy("router_no_top_w60_b1", "rolling", window=60, budget=1, threshold=0.0),
        PortfolioPolicy("router_no_top_w60_b2", "rolling", window=60, budget=2, threshold=0.0),
        PortfolioPolicy("router_no_top_w80_b2_t015", "rolling", window=80, budget=2, threshold=0.15),
    )


def evaluate_portfolio(policy: PortfolioPolicy, arm_rows: Mapping[str, Mapping[str, ArmRow]]) -> tuple[dict[str, Any], ...]:
    periods = sorted({period for rows in arm_rows.values() for period in rows}, key=int)
    out = []
    for index, period in enumerate(periods):
        chosen = choose_policy_arms(policy, arm_rows, period, periods[:index])
        tickets = merge_tickets([arm_rows[arm][period].tickets for arm in chosen if period in arm_rows.get(arm, {})])
        actual = actual_for_period(arm_rows, period)
        out.append({"period": period, "arms": chosen, **evaluate_grouped(tickets, actual)})
    return tuple(out)


def choose_policy_arms(
    policy: PortfolioPolicy,
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    period: str,
    past_periods: Sequence[str],
) -> tuple[str, ...]:
    if policy.kind == "static":
        return tuple(arm for arm in policy.arms if period in arm_rows.get(arm, {}))
    scores = [(arm, rolling_score(rows, past_periods[-policy.window :])) for arm, rows in arm_rows.items() if period in rows]
    ranked = sorted((item for item in scores if item[1] > policy.threshold), key=lambda item: (-item[1], item[0]))
    return tuple(arm for arm, _ in ranked[: policy.budget])


def rolling_score(rows: Mapping[str, ArmRow], periods: Sequence[str]) -> float:
    selected = [rows[period].row for period in periods if period in rows and rows[period].row["stake"] > 0]
    if len(selected) < 20:
        return -999.0
    stake = sum(float(row["stake"]) for row in selected)
    no_top = sum(float(row["net_no_top"]) for row in selected)
    hit4 = np.mean([float(row["best_hits"]) >= 4 for row in selected])
    drawdown = max_drawdown([float(row["net_no_top"]) for row in selected])
    return (no_top / stake) + 0.15 * float(hit4) - 0.10 * (drawdown / stake)


def merge_tickets(groups: Sequence[Mapping[str, Sequence[Sequence[int]]]]) -> dict[str, tuple[tuple[int, ...], ...]]:
    out: dict[str, set[tuple[int, ...]]] = {}
    for group in groups:
        for play, tickets in group.items():
            out.setdefault(play, set()).update(tuple(sorted(ticket)) for ticket in tickets)
    return {play: tuple(sorted(values)) for play, values in out.items()}


def actual_for_period(arm_rows: Mapping[str, Mapping[str, ArmRow]], period: str) -> frozenset[int]:
    for rows in arm_rows.values():
        if period in rows:
            return rows[period].actual
    raise ValueError(f"missing period: {period}")


def summarize_portfolio(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    no_top = np.asarray([float(row["net_no_top"]) for row in rows], dtype=np.float64)
    hits = np.asarray([float(row["best_hits"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": name,
        "periods": len(rows),
        "bet_periods": int(np.sum(stake > 0)),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": round(float(net.sum() / total_stake), 6) if total_stake else 0.0,
        "total_net_no_top": round(float(no_top.sum()), 4),
        "no_top_roi": round(float(no_top.sum() / total_stake), 6) if total_stake else 0.0,
        "avg_arms": round(float(np.mean([len(row.get("arms", ())) for row in rows])), 6) if rows else 0.0,
        "avg_tickets": round(float(np.mean([row["ticket_count"] for row in rows])), 6) if rows else 0.0,
        "ge4_periods": int(np.sum(hits >= 4)),
        "ge5_periods": int(np.sum(hits >= 5)),
        "max_drawdown": round(float(max_drawdown(no_top)), 4),
        "best_period_net": round(float(net.max(initial=0.0)), 4),
    }


def max_drawdown(values: Sequence[float]) -> float:
    total = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        total += float(value)
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return worst


def payload_for(
    config: Config,
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    portfolios: Mapping[str, Sequence[Mapping[str, Any]]],
    current_arms: Mapping[str, Any],
    policies: Sequence[PortfolioPolicy],
) -> dict[str, Any]:
    arm_metrics = {name: summarize_portfolio([arm.row for arm in rows.values()], name) for name, rows in arm_rows.items()}
    portfolio_metrics = {name: summarize_portfolio(rows, name) for name, rows in portfolios.items()}
    return {
        "stage": "stage105_selective_neighbor_router",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config, policies),
        "arm_metrics": arm_metrics,
        "portfolio_metrics": portfolio_metrics,
        "top_arms": top_rows(arm_metrics),
        "top_portfolios": top_rows(portfolio_metrics),
        "block_audit": {name: block_rows(rows) for name, rows in portfolios.items()},
        "forward_arms": current_arms,
        "verdict": verdict(portfolio_metrics, arm_metrics),
    }


def config_payload(config: Config, policies: Sequence[PortfolioPolicy]) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "eval_periods": config.eval_periods,
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
        "portfolio_policies": [policy.__dict__ for policy in policies],
    }


def top_rows(rows: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in sorted(rows.values(), key=lambda row: (-float(row["no_top_roi"]), -float(row["total_net_no_top"]), row["name"]))[:15]]


def block_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), BLOCK_SIZE):
        chunk = rows[start : start + BLOCK_SIZE]
        block = summarize_portfolio(chunk, "block")
        block.update({"block": len(blocks) + 1, "first_period": chunk[0]["period"], "last_period": chunk[-1]["period"]})
        blocks.append(block)
    return blocks


def verdict(portfolios: Mapping[str, Mapping[str, Any]], arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best_portfolio = max(portfolios.values(), key=lambda row: (float(row["no_top_roi"]), float(row["total_net_no_top"])))
    best_arm = max(arms.values(), key=lambda row: (float(row["no_top_roi"]), float(row["total_net_no_top"])))
    return {
        "production_allowed": False,
        "best_portfolio": best_portfolio["name"],
        "best_portfolio_no_top_roi": best_portfolio["no_top_roi"],
        "best_arm": best_arm["name"],
        "best_arm_no_top_roi": best_arm["no_top_roi"],
        "recommendation": recommendation(best_portfolio),
    }


def recommendation(row: Mapping[str, Any]) -> str:
    if float(row["total_net_no_top"]) > 0:
        return "selective router found a positive no-top slice; keep shadow until merged-ticket audit and max-of-N null are added"
    return "selective router did not beat the best single arm; keep neighbor signal as a monitored feature"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage105_selective_neighbor_router_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "stage105_selective_neighbor_router_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_extra_actual(raw: str) -> tuple[str | None, tuple[int, ...]]:
    if not raw:
        return None, ()
    period, _, numbers = raw.partition(":")
    values = tuple(int(part) for part in numbers.replace("，", ",").split(",") if part.strip())
    if len(values) != 20:
        raise ValueError(f"extra actual needs 20 numbers, got {len(values)}")
    return period, values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "keno8.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=240)
    parser.add_argument("--extra-actual", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Config(args.config, args.output_dir, int(args.eval_periods), period, numbers)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
