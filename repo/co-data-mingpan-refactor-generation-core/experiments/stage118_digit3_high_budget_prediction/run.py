"""Stage118 - high-budget 福彩3D / 排列三 prediction experiment.

The experiment searches explicit positional fushi prediction pools using
hot/cold/gap/recent/transition/neighbor/mirror/sum_mod rules and higher budgets
up to the mathematical breakeven-on-hit ceiling of 520 straight tickets.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import product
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

from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.multi_lottery.specs import BASE_STAKE, THREED_PRIZES, get_spec
from experiments.stage115_digit3_positional_optimizer.rules import DIGITS, RuleRequest, rank_digits
from experiments.stage116_digit3_dynamic_strategy.run import format_pools, load_history, pools_for
from experiments.stage118_digit3_high_budget_prediction.model import (
    BUDGETS,
    BREAKEVEN_MAX_TICKETS,
    TOP_ROWS,
    WIDTHS,
    WINDOWS,
    Candidate,
    Config,
    Panel,
    rule_sets,
)
from experiments.stage118_digit3_high_budget_prediction.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v158_stage118_digit3_high_budget_prediction_20260604"
POSITION_NAMES = ("hundreds", "tens", "ones")


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = load_history(lottery)
    panel = build_panel(rows, config)
    evaluated = [candidate_payload(panel, candidate, config) for candidate in panel.candidates]
    ranked = rank_candidates(evaluated)
    selected = attach_random_null(dict(ranked[0]), config)
    selected_candidate = candidate_by_name(panel.candidates, str(selected["name"]))
    top_by_tune = attach_random_nulls(ranked[:TOP_ROWS], config)
    top_by_eval = attach_random_nulls(rank_candidates(evaluated, segment="eval")[:TOP_ROWS], config)
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "candidate_count": len(panel.candidates),
        "tune_scope": segment_scope(panel, panel.tune_offsets),
        "eval_scope": segment_scope(panel, panel.eval_offsets),
        "selected": selected,
        "top_by_tune": top_by_tune,
        "top_by_eval_diagnostic": top_by_eval,
        "forward": forward_prediction(panel, selected_candidate),
        "verdict": lottery_verdict(selected),
    }


def build_panel(rows: Sequence[Mapping[str, Any]], config: Config) -> Panel:
    tune_start = len(rows) - config.eval_periods - config.tune_periods
    eval_start = len(rows) - config.eval_periods
    if tune_start < max(WINDOWS):
        raise ValueError(f"not enough history for Stage118: got {len(rows)} rows")
    all_indices = tuple(range(tune_start, len(rows)))
    offset_by_index = {index: offset for offset, index in enumerate(all_indices)}
    tune_offsets = tuple(offset_by_index[index] for index in range(tune_start, eval_start))
    eval_offsets = tuple(offset_by_index[index] for index in range(eval_start, len(rows)))
    return Panel(
        rows=rows,
        all_indices=all_indices,
        tune_offsets=tune_offsets,
        eval_offsets=eval_offsets,
        vectors=build_vectors(rows, all_indices),
        candidates=candidate_list(),
    )


def build_vectors(
    rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
) -> dict[tuple[str, int, int, int], np.ndarray]:
    vectors: dict[tuple[str, int, int, int], np.ndarray] = {}
    for rule in rule_names():
        for window in WINDOWS:
            for position in range(3):
                rankings = [rank_digits(rows, index, RuleRequest(rule=rule, window=window, position=position)) for index in indices]
                draws = np.asarray([int(rows[index]["main"][position]) for index in indices], dtype=np.int16)
                for width in WIDTHS:
                    vectors[(rule, window, position, width)] = np.fromiter(
                        (digit in set(ranking[:width]) for digit, ranking in zip(draws, rankings, strict=True)),
                        dtype=np.bool_,
                        count=len(indices),
                    )
    return vectors


def rule_names() -> tuple[str, ...]:
    from experiments.stage115_digit3_positional_optimizer.rules import RULE_NAMES

    return RULE_NAMES


def candidate_list() -> tuple[Candidate, ...]:
    rows: list[Candidate] = []
    for tier, bounds in BUDGETS.items():
        for widths in width_options(bounds):
            rows.extend(
                make_candidate(tier=tier, widths=widths, window=window, rules=rules)
                for window in WINDOWS
                for rules in rule_sets()
            )
    if not rows:
        raise ValueError("Stage118 generated no candidates")
    return tuple(rows)


def width_options(bounds: tuple[int, int]) -> tuple[tuple[int, int, int], ...]:
    min_tickets, max_tickets = bounds
    out = [widths for widths in product(WIDTHS, repeat=3) if min_tickets <= ticket_count(widths) <= max_tickets]
    return tuple(sorted(out, key=lambda item: (ticket_count(item), item)))


def make_candidate(
    *,
    tier: str,
    widths: tuple[int, int, int],
    window: int,
    rules: tuple[str, str, str],
) -> Candidate:
    label = f"{tier}_{width_label(widths)}_w{window}_{'-'.join(rules)}"
    return Candidate(name=label, tier=tier, rules=rules, window=window, widths=widths)


def candidate_payload(panel: Panel, candidate: Candidate, config: Config) -> dict[str, Any]:
    hits = candidate_hits(panel, candidate)
    payload = base_payload(panel, candidate)
    payload["tune"] = summarize_segment(panel, candidate, hits, offsets=panel.tune_offsets)
    payload["eval"] = summarize_segment(panel, candidate, hits, offsets=panel.eval_offsets)
    payload["selection_score"] = selection_score(payload)
    return payload


def attach_random_nulls(rows: Sequence[Mapping[str, Any]], config: Config) -> list[dict[str, Any]]:
    return [attach_random_null(dict(row), config) for row in rows]


def attach_random_null(row: dict[str, Any], config: Config) -> dict[str, Any]:
    candidate = Candidate(
        name=str(row["name"]),
        tier=str(row["tier"]),
        rules=tuple(str(rule) for rule in row["rules"]),
        window=int(row["window"]),
        widths=tuple(int(width) for width in row["widths"]),  # type: ignore[arg-type]
    )
    return {**row, "random_null": random_null(candidate, row["eval"], config.random_null_replicates)}


def base_payload(panel: Panel, candidate: Candidate) -> dict[str, Any]:
    return {
        "name": candidate.name,
        "tier": candidate.tier,
        "rules": list(candidate.rules),
        "window": candidate.window,
        "widths": list(candidate.widths),
        "widths_label": width_label(candidate.widths),
        "ticket_count": ticket_count(candidate.widths),
        "stake_per_period": stake_per_period(candidate.widths),
        "random_hit_rate": random_hit_rate(candidate.widths),
        "breakeven_hit_rate": breakeven_hit_rate(candidate.widths),
        "forward_pools": format_pools(pools_for(panel.rows, len(panel.rows), candidate)),
    }


def candidate_hits(panel: Panel, candidate: Candidate) -> np.ndarray:
    parts = [
        panel.vectors[(candidate.rules[position], candidate.window, position, candidate.widths[position])]
        for position in range(3)
    ]
    return parts[0] & parts[1] & parts[2]


def summarize_segment(
    panel: Panel,
    candidate: Candidate,
    hits: np.ndarray,
    *,
    offsets: Sequence[int],
) -> dict[str, Any]:
    segment_hits = hits[list(offsets)]
    periods = len(offsets)
    hit_count = int(segment_hits.sum())
    stake = periods * stake_per_period(candidate.widths)
    gross = hit_count * THREED_PRIZES["zhixuan"]
    total_net = gross - stake
    hit_rate = hit_count / periods if periods else 0.0
    return {
        "periods": periods,
        "first_period": panel.rows[panel.all_indices[offsets[0]]]["period"],
        "latest_period": panel.rows[panel.all_indices[offsets[-1]]]["period"],
        "hit_count": hit_count,
        "hit_rate": round(hit_rate, 8),
        "lift_vs_random": round(hit_rate - random_hit_rate(candidate.widths), 8),
        "total_stake": round(float(stake), 4),
        "total_gross": round(float(gross), 4),
        "total_net": round(float(total_net), 4),
        "roi": round(float(total_net / stake), 8) if stake else 0.0,
        "binomial_p": binomial_tail(periods, hit_count, random_hit_rate(candidate.widths)),
        "longest_miss_streak": longest_miss_streak(segment_hits),
    }


def random_null(candidate: Candidate, eval_summary: Mapping[str, Any], replicates: int) -> dict[str, Any]:
    periods = int(eval_summary["periods"])
    model_roi = float(eval_summary["roi"])
    rng = random.Random(f"stage118:{candidate.name}")
    null_rois = sorted(null_roi(candidate.widths, periods, rng) for _ in range(replicates))
    geq = sum(1 for value in null_rois if value >= model_roi)
    return {
        "replicates": replicates,
        "null_roi_mean": round(float(sum(null_rois) / len(null_rois)), 8),
        "null_roi_p95": round(float(null_rois[int(0.95 * len(null_rois))]), 8),
        "null_roi_max": round(float(null_rois[-1]), 8),
        "null_p_value": round((geq + 1) / (replicates + 1), 8),
    }


def null_roi(widths: tuple[int, int, int], periods: int, rng: random.Random) -> float:
    probability = random_hit_rate(widths)
    hits = sum(1 for _ in range(periods) if rng.random() < probability)
    stake = periods * stake_per_period(widths)
    net = hits * THREED_PRIZES["zhixuan"] - stake
    return float(net / stake) if stake else 0.0


def selection_score(row: Mapping[str, Any]) -> float:
    tune = row["tune"]
    ticket_penalty = float(row["ticket_count"]) / BREAKEVEN_MAX_TICKETS * 0.01
    return round(float(tune["roi"]) + float(tune["lift_vs_random"]) * 2.0 - ticket_penalty, 8)


def rank_candidates(rows: Sequence[Mapping[str, Any]], segment: str = "tune") -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in sorted(
            rows,
            key=lambda row: rank_key(row, segment),
            reverse=True,
        )
    ]


def rank_key(row: Mapping[str, Any], segment: str) -> tuple[float, float, float, float]:
    summary = row[segment]
    return (
        float(row["selection_score"]) if segment == "tune" else float(summary["roi"]),
        float(summary["total_net"]),
        float(summary["lift_vs_random"]),
        -float(row["ticket_count"]),
    )


def forward_prediction(panel: Panel, candidate: Candidate) -> dict[str, Any]:
    target_period = str(int(panel.rows[-1]["period"]) + 1)
    pools = pools_for(panel.rows, len(panel.rows), candidate)
    tickets = ticket_strings(pools)
    return {
        "target_period": target_period,
        "action": candidate.name,
        "tier": candidate.tier,
        "rules": list(candidate.rules),
        "window": candidate.window,
        "widths": list(candidate.widths),
        "widths_label": width_label(candidate.widths),
        "ticket_count": len(tickets),
        "stake_per_period": float(len(tickets) * BASE_STAKE),
        "pools": format_pools(pools),
        "tickets": tickets,
        "ticket_preview": tickets[:60],
    }


def ticket_strings(pools: Sequence[Sequence[int]]) -> list[str]:
    return ["".join(str(digit) for digit in digits) for digits in product(*pools)]


def candidate_by_name(candidates: Sequence[Candidate], name: str) -> Candidate:
    for candidate in candidates:
        if candidate.name == name:
            return candidate
    raise ValueError(f"candidate not found: {name}")


def lottery_verdict(selected: Mapping[str, Any]) -> dict[str, Any]:
    eval_row = selected["eval"]
    return {
        "production_allowed": False,
        "selected_candidate": selected["name"],
        "selected_eval_net": eval_row["total_net"],
        "selected_eval_roi": eval_row["roi"],
        "recommendation": "high-budget fushi prediction is experimental; use the forward pools as shadow-only unless fresh OOS remains positive",
    }


def segment_scope(panel: Panel, offsets: Sequence[int]) -> dict[str, Any]:
    first = panel.rows[panel.all_indices[offsets[0]]]
    last = panel.rows[panel.all_indices[offsets[-1]]]
    return {"periods": len(offsets), "first_period": first["period"], "latest_period": last["period"]}


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage118_digit3_high_budget_prediction",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "higher-budget digit3 positional fushi can be searched as explicit predictive pools",
        "config": config_payload(config),
        "lotteries": list(reports),
        "verdict": overall_verdict(reports),
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "lotteries": list(config.lotteries),
        "output_dir": str(config.output_dir),
        "tune_periods": config.tune_periods,
        "eval_periods": config.eval_periods,
        "random_null_replicates": config.random_null_replicates,
        "budget_tiers": [f"{name}={bounds[0]}..{bounds[1]}" for name, bounds in BUDGETS.items()],
        "breakeven_max_tickets": BREAKEVEN_MAX_TICKETS,
    }


def overall_verdict(_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "production_allowed": False,
        "recommendation": "Stage118 emits high-budget predictive pools for shadow audit; do not treat OOS-positive rows as guaranteed edge",
        "known_risk": "large rule and budget search creates max-of-N selection pressure; lottery digits remain iid-like in prior audits",
    }


def ticket_count(widths: tuple[int, int, int]) -> int:
    return int(np.prod(widths))


def stake_per_period(widths: tuple[int, int, int]) -> float:
    return float(ticket_count(widths) * BASE_STAKE)


def random_hit_rate(widths: tuple[int, int, int]) -> float:
    return float(np.prod([width / len(DIGITS) for width in widths]))


def breakeven_hit_rate(widths: tuple[int, int, int]) -> float:
    return stake_per_period(widths) / THREED_PRIZES["zhixuan"]


def width_label(widths: tuple[int, int, int]) -> str:
    return "x".join(str(value) for value in widths)


def binomial_tail(periods: int, hits: int, probability: float) -> float:
    if hits <= 0:
        return 1.0
    mass = (1.0 - probability) ** periods
    total = 0.0
    for count in range(periods + 1):
        if count >= hits:
            total += mass
        if count < periods:
            mass *= (periods - count) / (count + 1) * probability / (1.0 - probability)
    return round(min(1.0, max(0.0, total)), 8)


def longest_miss_streak(hits: Sequence[bool]) -> int:
    longest = current = 0
    for value in hits:
        current = 0 if bool(value) else current + 1
        longest = max(longest, current)
    return longest


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage118_digit3_high_budget_prediction_report.json", dict(payload))
    (output_dir / "stage118_digit3_high_budget_prediction_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="3d")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tune-periods", type=int, default=Config.__dataclass_fields__["tune_periods"].default)
    parser.add_argument("--eval-periods", type=int, default=Config.__dataclass_fields__["eval_periods"].default)
    parser.add_argument("--random-null-replicates", type=int, default=Config.__dataclass_fields__["random_null_replicates"].default)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        lotteries=tuple(part.strip() for part in args.lotteries.split(",") if part.strip()),
        output_dir=args.output_dir,
        tune_periods=args.tune_periods,
        eval_periods=args.eval_periods,
        random_null_replicates=args.random_null_replicates,
    )


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
