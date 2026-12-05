"""Stage117 - optimize 福彩3D / 排列三 purchase recommendations.

Stage116 dynamically selected a positional fushi action but still bought almost
every period.  Stage117 treats buy/NO_BUY as the model output.  Gates are chosen
on a tune window and evaluated on the final OOS window.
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

from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.multi_lottery.specs import THREED_PRIZES, get_spec
from experiments.stage116_digit3_dynamic_strategy.model import width_label
from experiments.stage116_digit3_dynamic_strategy.run import (
    Config as Stage116Config,
    build_panel,
    data_scope,
    divide,
    format_pools,
    load_history,
    pools_for,
    window_sum,
)
from experiments.stage117_digit3_purchase_optimizer.model import (
    DECISION_LOG_LIMIT,
    LIFT_SCORE_WEIGHT,
    LOWER_Z,
    OBSERVED_ROI_WEIGHT,
    POSTERIOR_STRENGTH,
    TOP_GATE_ROWS,
    Config,
    GateConfig,
    gate_configs,
)
from experiments.stage117_digit3_purchase_optimizer.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v157_stage117_digit3_purchase_optimizer_20260604"


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = load_history(lottery)
    panel = build_panel(rows, stage116_config(config, lottery))
    offsets = offset_sets(panel, config.tune_periods)
    features = {offset: evidence_arrays(panel, offset) for offset in offsets["all"]}
    gate_rows = [evaluate_gate(panel, gate, offsets, features, config) for gate in gate_configs()]
    optimized = choose_optimized_gate(gate_rows)
    forced = choose_forced_shadow(gate_rows)
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "candidate_count": len(panel.candidates),
        "data_scope": data_scope(panel),
        "tune_scope": tune_scope(panel, offsets["tune"]),
        "gate_rows": top_gate_rows(gate_rows, optimized["name"]),
        "optimized_gate": serialize_gate_row(optimized),
        "best_forced_shadow": serialize_gate_row(forced) if forced else {},
        "forward": forward_row(panel, optimized["gate"]),
        "forced_forward_shadow": forward_row(panel, forced["gate"]) if forced else {},
        "verdict": lottery_verdict(optimized, forced),
    }


def stage116_config(config: Config, lottery: str) -> Stage116Config:
    return Stage116Config(
        lotteries=(lottery,),
        output_dir=config.output_dir,
        eval_periods=config.eval_periods,
        pretrain_periods=config.pretrain_periods,
        random_null_replicates=config.random_null_replicates,
    )


def offset_sets(panel: Any, tune_periods: int) -> dict[str, list[int]]:
    eval_offsets = list(panel.eval_offsets)
    tune_start = eval_offsets[0] - tune_periods
    if tune_start < max(panel_selector_windows()):
        raise ValueError(f"not enough warm history for tune window: start={tune_start}")
    tune_offsets = list(range(tune_start, eval_offsets[0]))
    return {"tune": tune_offsets, "eval": eval_offsets, "all": tune_offsets + eval_offsets}


def evidence_arrays(panel: Any, offset: int) -> dict[str, np.ndarray]:
    expected_rois = []
    lower_rois = []
    lifts = []
    observed_rois = []
    for window in panel_selector_windows():
        hits = window_sum(panel.hit_cum, offset, window)
        observed_net = window_sum(panel.net_cum, offset, window)
        observed_roi = divide(observed_net, panel.stakes * float(window))
        posterior_rate = posterior_hit_rate(hits, panel.random_hit, float(window))
        lower_rate = lower_hit_rate(posterior_rate, float(window))
        expected_rois.append((posterior_rate * THREED_PRIZES["zhixuan"] - panel.stakes) / panel.stakes)
        lower_rois.append((lower_rate * THREED_PRIZES["zhixuan"] - panel.stakes) / panel.stakes)
        lifts.append(posterior_rate - panel.random_hit)
        observed_rois.append(observed_roi)
    return {
        "expected_roi_q25": np.quantile(np.stack(expected_rois, axis=1), 0.25, axis=1),
        "lower_roi_q25": np.quantile(np.stack(lower_rois, axis=1), 0.25, axis=1),
        "lift_q25": np.quantile(np.stack(lifts, axis=1), 0.25, axis=1),
        "observed_roi_q25": np.quantile(np.stack(observed_rois, axis=1), 0.25, axis=1),
    }


def panel_selector_windows() -> tuple[int, ...]:
    from experiments.stage116_digit3_dynamic_strategy.model import SELECTOR_WINDOWS

    return SELECTOR_WINDOWS


def posterior_hit_rate(hits: np.ndarray, random_hit: np.ndarray, window: float) -> np.ndarray:
    return (hits + POSTERIOR_STRENGTH * random_hit) / (window + POSTERIOR_STRENGTH)


def lower_hit_rate(posterior_rate: np.ndarray, window: float) -> np.ndarray:
    variance = np.maximum(posterior_rate * (1.0 - posterior_rate) / (window + POSTERIOR_STRENGTH + 1.0), 0.0)
    return np.maximum(posterior_rate - LOWER_Z * np.sqrt(variance), 0.0)


def evaluate_gate(
    panel: Any,
    gate: GateConfig,
    offsets: Mapping[str, Sequence[int]],
    features: Mapping[int, Mapping[str, np.ndarray]],
    config: Config,
) -> dict[str, Any]:
    tune = gate_segment(panel, gate, offsets["tune"], features)
    eval_row = gate_segment(panel, gate, offsets["eval"], features)
    return {
        "name": gate.name,
        "gate": gate,
        "config": gate.__dict__,
        "tune": summarize_segment(panel, offsets["tune"], tune),
        "eval": summarize_segment(panel, offsets["eval"], eval_row),
        "selected_top": selected_counts(panel, eval_row),
        "random_null": random_action_null(panel, offsets["eval"], eval_row, config.random_null_replicates),
        "eval_decisions": decision_log(panel, offsets["eval"], eval_row),
    }


def gate_segment(
    panel: Any,
    gate: GateConfig,
    offsets: Sequence[int],
    features: Mapping[int, Mapping[str, np.ndarray]],
) -> list[tuple[int, float] | None]:
    return [choose_purchase(panel, gate, features[offset]) for offset in offsets]


def choose_purchase(panel: Any, gate: GateConfig, feature: Mapping[str, np.ndarray]) -> tuple[int, float] | None:
    if not gate.allow_buy:
        return None
    valid = panel.action_indices_by_tier[gate.tier]
    mask = (
        (feature["expected_roi_q25"] >= gate.min_expected_roi)
        & (feature["lower_roi_q25"] >= gate.min_lower_roi)
        & (feature["lift_q25"] >= gate.min_lift)
    )
    allowed = valid[mask[valid]]
    if len(allowed) == 0:
        return None
    score = score_values(feature, gate.score_mode)
    best = int(allowed[np.argmax(score[allowed])])
    return best, float(score[best])


def score_values(feature: Mapping[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "expected":
        return feature["expected_roi_q25"]
    if mode == "lower":
        return feature["lower_roi_q25"]
    if mode == "hybrid":
        return (
            feature["expected_roi_q25"]
            + feature["lift_q25"] * LIFT_SCORE_WEIGHT
            + feature["observed_roi_q25"] * OBSERVED_ROI_WEIGHT
        )
    if mode == "none":
        return feature["expected_roi_q25"] * 0.0
    raise ValueError(f"unknown score mode: {mode}")


def summarize_segment(panel: Any, offsets: Sequence[int], selections: Sequence[tuple[int, float] | None]) -> dict[str, Any]:
    materialized = [materialized_period(panel, offset, selection) for offset, selection in zip(offsets, selections, strict=True)]
    buy_periods = sum(1 for row in materialized if row["stake"] > 0)
    hit_count = sum(1 for row in materialized if row["hit"])
    total_stake = float(sum(row["stake"] for row in materialized))
    total_gross = float(sum(row["gross"] for row in materialized))
    total_net = float(sum(row["net"] for row in materialized))
    tickets = [row["ticket_count"] for row in materialized if row["ticket_count"] > 0]
    return {
        "periods": len(offsets),
        "buy_periods": buy_periods,
        "hit_count": hit_count,
        "hit_rate_on_buys": round(hit_count / buy_periods, 8) if buy_periods else 0.0,
        "total_stake": round(total_stake, 4),
        "total_gross": round(total_gross, 4),
        "total_net": round(total_net, 4),
        "roi": round(total_net / total_stake, 8) if total_stake else 0.0,
        "avg_ticket_count_per_buy": round(float(sum(tickets) / len(tickets)), 6) if tickets else 0.0,
    }


def materialized_period(panel: Any, offset: int, selection: tuple[int, float] | None) -> dict[str, float | bool]:
    if selection is None:
        return {"stake": 0.0, "gross": 0.0, "net": 0.0, "hit": False, "ticket_count": 0.0}
    action_index = selection[0]
    hit = bool(panel.hit[action_index, offset])
    gross = float(THREED_PRIZES["zhixuan"] if hit else 0.0)
    stake = float(panel.stakes[action_index])
    return {"stake": stake, "gross": gross, "net": gross - stake, "hit": hit, "ticket_count": float(panel.tickets[action_index])}


def selected_counts(panel: Any, selections: Sequence[tuple[int, float] | None]) -> list[dict[str, Any]]:
    counter = Counter(panel.candidates[item[0]].name for item in selections if item is not None)
    return [{"action": name, "count": count} for name, count in counter.most_common(8)]


def random_action_null(
    panel: Any,
    offsets: Sequence[int],
    selections: Sequence[tuple[int, float] | None],
    replicates: int,
) -> dict[str, Any]:
    active = [(offset, item[0]) for offset, item in zip(offsets, selections, strict=True) if item is not None]
    if not active:
        return {"status": "not_applicable", "reason": "gate placed no bets"}
    model_roi = segment_roi(panel, active)
    rng = random.Random("stage117_random_action_null")
    null_rois = sorted(random_action_roi(panel, active, rng) for _ in range(replicates))
    geq = sum(1 for value in null_rois if value >= model_roi)
    return {
        "status": "ok",
        "replicates": replicates,
        "null_roi_mean": round(float(sum(null_rois) / len(null_rois)), 8),
        "null_roi_p95": round(float(null_rois[int(0.95 * len(null_rois))]), 8),
        "null_roi_max": round(float(null_rois[-1]), 8),
        "null_p_value": round((geq + 1) / (replicates + 1), 8),
    }


def segment_roi(panel: Any, active: Sequence[tuple[int, int]]) -> float:
    total_net = sum(float(panel.net[action_index, offset]) for offset, action_index in active)
    total_stake = sum(float(panel.stakes[action_index]) for _, action_index in active)
    return total_net / total_stake if total_stake else 0.0


def random_action_roi(panel: Any, active: Sequence[tuple[int, int]], rng: random.Random) -> float:
    total_net = total_stake = 0.0
    for offset, action_index in active:
        tier = panel.candidates[action_index].tier
        choices = panel.action_indices_by_tier[tier]
        random_index = int(choices[rng.randrange(len(choices))])
        total_net += float(panel.net[random_index, offset])
        total_stake += float(panel.stakes[random_index])
    return total_net / total_stake if total_stake else 0.0


def choose_optimized_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return dict(max(rows, key=lambda row: gate_rank_key(row, "tune")))


def choose_forced_shadow(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    active = [row for row in rows if int(row["tune"]["buy_periods"]) > 0]
    return dict(max(active, key=lambda row: gate_rank_key(row, "tune"))) if active else {}


def gate_rank_key(row: Mapping[str, Any], segment: str) -> tuple[float, float, float]:
    summary = row[segment]
    return (float(summary["total_net"]), float(summary["roi"]), -float(summary["total_stake"]))


def top_gate_rows(rows: Sequence[Mapping[str, Any]], optimized_name: str) -> list[dict[str, Any]]:
    ranked = sorted(rows, key=lambda row: gate_rank_key(row, "tune"), reverse=True)
    trimmed = ranked[:TOP_GATE_ROWS]
    if optimized_name not in {row["name"] for row in trimmed}:
        trimmed.append(next(row for row in rows if row["name"] == optimized_name))
    return [serialize_gate_row(row) for row in trimmed]


def serialize_gate_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key != "gate"}


def forward_row(panel: Any, gate: GateConfig) -> dict[str, Any]:
    offset = len(panel.period_indices)
    target_period = str(int(panel.rows[-1]["period"]) + 1)
    feature = evidence_arrays(panel, offset)
    selection = choose_purchase(panel, gate, feature)
    if selection is None:
        return {"target_period": target_period, "action": "NO_BUY", "stake_per_period": 0.0, "ticket_count": 0, "pools": {}, "score": 0.0}
    candidate = panel.candidates[selection[0]]
    return {
        "target_period": target_period,
        "action": candidate.name,
        "tier": candidate.tier,
        "rules": list(candidate.rules),
        "window": candidate.window,
        "widths": list(candidate.widths),
        "widths_label": width_label(candidate.widths),
        "stake_per_period": float(panel.stakes[selection[0]]),
        "ticket_count": int(panel.tickets[selection[0]]),
        "pools": format_pools(pools_for(panel.rows, len(panel.rows), candidate)),
        "score": round(float(selection[1]), 8),
    }


def decision_log(panel: Any, offsets: Sequence[int], selections: Sequence[tuple[int, float] | None]) -> list[dict[str, Any]]:
    rows = []
    for offset, selection in list(zip(offsets, selections, strict=True))[-DECISION_LOG_LIMIT:]:
        rows.append(decision_row(panel, offset, selection))
    return rows


def decision_row(panel: Any, offset: int, selection: tuple[int, float] | None) -> dict[str, Any]:
    period = str(panel.rows[panel.period_indices[offset]]["period"])
    if selection is None:
        return {"period": period, "action": "NO_BUY", "stake": 0.0, "hit": False, "net": 0.0, "pools": {}}
    candidate = panel.candidates[selection[0]]
    materialized = materialized_period(panel, offset, selection)
    return {
        "period": period,
        "action": candidate.name,
        "stake": materialized["stake"],
        "hit": materialized["hit"],
        "net": materialized["net"],
        "pools": format_pools(pools_for(panel.rows, panel.period_indices[offset], candidate)),
        "score": round(float(selection[1]), 8),
    }


def lottery_verdict(optimized: Mapping[str, Any], forced: Mapping[str, Any]) -> dict[str, Any]:
    optimized_eval = optimized.get("eval") or {}
    forced_eval = (forced.get("eval") or {}) if forced else {}
    return {
        "production_allowed": False,
        "optimized_gate": optimized.get("name"),
        "optimized_eval_net": optimized_eval.get("total_net", 0.0),
        "optimized_eval_roi": optimized_eval.get("roi", 0.0),
        "best_forced_shadow": {
            "name": forced.get("name") if forced else None,
            "eval_net": forced_eval.get("total_net", 0.0),
            "eval_roi": forced_eval.get("roi", 0.0),
        },
        "recommendation": recommendation_text(optimized),
    }


def recommendation_text(optimized: Mapping[str, Any]) -> str:
    if optimized.get("name") == "NO_BUY":
        return "NO_BUY wins the tune optimization; keep 福彩3D purchase recommendation closed."
    return "optimized gate buys in shadow mode only; production remains blocked without fresh forward wins."


def tune_scope(panel: Any, tune_offsets: Sequence[int]) -> dict[str, Any]:
    first = panel.rows[panel.period_indices[tune_offsets[0]]]
    last = panel.rows[panel.period_indices[tune_offsets[-1]]]
    return {"tune_periods": len(tune_offsets), "tune_first_period": first["period"], "tune_latest_period": last["period"]}


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage117_digit3_purchase_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "福彩3D purchase recommendation should optimize the buy/no-buy gate, not just the pool",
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
        "tune_periods": config.tune_periods,
        "random_null_replicates": config.random_null_replicates,
        "posterior_strength": POSTERIOR_STRENGTH,
        "lower_z": LOWER_Z,
    }


def overall_verdict(_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "production_allowed": False,
        "recommendation": "use Stage117 as the current purchase gate audit; promote no paid 福彩3D recommendation when NO_BUY wins tuning",
        "known_risk": "gate grids can still overfit noisy digit outcomes; final OOS and forward archive remain decisive",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage117_digit3_purchase_optimizer_report.json", dict(payload))
    (output_dir / "stage117_digit3_purchase_optimizer_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="3d")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=Config.__dataclass_fields__["eval_periods"].default)
    parser.add_argument("--pretrain-periods", type=int, default=Config.__dataclass_fields__["pretrain_periods"].default)
    parser.add_argument("--tune-periods", type=int, default=Config.__dataclass_fields__["tune_periods"].default)
    parser.add_argument("--random-null-replicates", type=int, default=Config.__dataclass_fields__["random_null_replicates"].default)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    lotteries = tuple(part.strip() for part in args.lotteries.split(",") if part.strip())
    return Config(
        lotteries=lotteries,
        output_dir=args.output_dir,
        eval_periods=args.eval_periods,
        pretrain_periods=args.pretrain_periods,
        tune_periods=args.tune_periods,
        random_null_replicates=args.random_null_replicates,
    )


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
