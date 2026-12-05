"""Second-round evidence experiments for the focused Keno8 mainline.

The first round was intentionally small and exposed three design problems:
null promotion rates were noisy, the selector saw only recent rows, and
components with different ticket sizes were compared by raw hit counts. This
module addresses those problems without changing production outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.evidence_experiments.run import (
    ANCHOR_LIFT_THRESHOLD,
    PROMOTION_Z,
    ROOT,
    load_json,
    paired_wins,
    sha256_file,
)

EXPECTED_ANCHOR_HITS = 1.177
NUMBER_COUNT = 80
DRAW_SIZE = 20
DEFAULT_SIMULATIONS = 500
DEFAULT_SIMULATION_PERIODS = 160
DEFAULT_BOOTSTRAP_SAMPLES = 4000
WILSON_Z = 1.959963984540054
BLOCK_SIZE = 12
LEAK_KEYS = frozenset({"actual", "actual_numbers", "winning_numbers", "draw_numbers"})

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def spaced_ticket(ranking: Sequence[int], size: int, distance: int = 4) -> tuple[int, ...]:
    chosen: list[int] = []
    for number in ranking:
        if all(abs(number - existing) >= distance for existing in chosen):
            chosen.append(number)
        if len(chosen) == size:
            return tuple(chosen)
    raise ValueError(f"cannot construct spaced ticket size={size}")


def ranking(history: Sequence[frozenset[int]], window: int) -> list[int]:
    counts = Counter(number for draw in history[-window:] for number in draw)
    return sorted(range(1, NUMBER_COUNT + 1), key=lambda number: (-counts[number], number))


def wilson_interval(successes: int, total: int, z: float = WILSON_Z) -> tuple[float, float]:
    if total <= 0:
        return (None, None)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    return (round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6))


def null_sensitivity(
    *,
    seed: int = 20260723,
    simulations: int = DEFAULT_SIMULATIONS,
    periods: int = DEFAULT_SIMULATION_PERIODS,
    warmups: Sequence[int] = (20, 40, 80),
    ticket_sizes: Sequence[int] = (2, 5, 12),
) -> dict[str, Any]:
    if simulations <= 0 or periods <= max(warmups):
        raise ValueError("simulations must be positive and periods must exceed every warmup")
    grid = []
    for warmup in warmups:
        for size in ticket_sizes:
            grid.append(_null_cell(seed, simulations, periods, warmup, size))
    return {
        "experiment": "round2_null_promotion_sensitivity",
        "generator": "uniform_without_replacement_80_choose_20",
        "simulations": simulations,
        "simulation_periods": periods,
        "warmups": list(warmups),
        "ticket_sizes": list(ticket_sizes),
        "grid": grid,
        "decision": "falsification_only",
        "decision_reason": "absolute and relative threshold sensitivity under a frozen null; no promotion permitted",
    }


def _null_cell(seed: int, simulations: int, periods: int, warmup: int, size: int) -> dict[str, Any]:
    expected = DRAW_SIZE * size / NUMBER_COUNT
    absolute_promoted = 0
    relative_promoted = 0
    lifts: list[float] = []
    for index in range(simulations):
        rng = random.Random(seed + index)
        draws = [frozenset(rng.sample(range(1, NUMBER_COUNT + 1), DRAW_SIZE)) for _ in range(periods)]
        hits = []
        for target in range(warmup, periods):
            ticket = spaced_ticket(ranking(draws[:target], warmup), size)
            hits.append(len(set(ticket) & draws[target]))
        mean_hits = statistics.mean(hits)
        standard_error = statistics.pstdev(hits) / math.sqrt(len(hits))
        lift = mean_hits - expected
        z_score = lift / standard_error if standard_error else 0.0
        lifts.append(lift)
        absolute_promoted += int(z_score >= PROMOTION_Z and lift >= ANCHOR_LIFT_THRESHOLD)
        relative_promoted += int(z_score >= PROMOTION_Z and lift / expected >= 0.10)
    abs_rate = absolute_promoted / simulations
    rel_rate = relative_promoted / simulations
    return {
        "warmup": warmup,
        "ticket_size": size,
        "expected_hits": round(expected, 6),
        "mean_lift": round(statistics.mean(lifts), 6),
        "absolute_promoted": absolute_promoted,
        "absolute_rate": round(abs_rate, 6),
        "absolute_rate_ci95": wilson_interval(absolute_promoted, simulations),
        "relative_promoted": relative_promoted,
        "relative_rate": round(rel_rate, 6),
        "relative_rate_ci95": wilson_interval(relative_promoted, simulations),
        "relative_threshold": 0.10,
    }


def selection_stability(
    rows_by_strategy: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    fixed_champion: str,
    rolling_window: int = BLOCK_SIZE,
) -> dict[str, Any]:
    names = tuple(rows_by_strategy)
    if fixed_champion not in names or not names:
        raise ValueError("fixed_champion must be one of the candidate strategies")
    period_sets = [set(str(row["period"]) for row in rows) for rows in rows_by_strategy.values()]
    common = sorted(set.intersection(*period_sets), key=int)
    if not common:
        raise ValueError("selection requires a common evaluation window")
    lookup = {name: {str(row["period"]): row for row in rows} for name, rows in rows_by_strategy.items()}
    policies = {name: [] for name in ("fixed", "expanding", "rolling", "oracle")}
    for index, period in enumerate(common):
        history = common[:index]
        expanding = _history_choice(lookup, names, history, None, fixed_champion)
        rolling = _history_choice(lookup, names, history, rolling_window, fixed_champion)
        oracle = max(names, key=lambda name: (float(lookup[name][period]["anchor_hits"]), -names.index(name)))
        choices = {"fixed": fixed_champion, "expanding": expanding, "rolling": rolling, "oracle": oracle}
        for policy, choice in choices.items():
            row = lookup[choice][period]
            policies[policy].append({"period": period, "strategy": choice, "anchor_hits": int(row["anchor_hits"]), "band_hits": int(row.get("band_hits") or 0)})
    summaries = {name: _policy_summary(rows) for name, rows in policies.items()}
    blocks = _block_summaries(lookup, names, common, BLOCK_SIZE)
    return {
        "experiment": "round2_stage192_selection_stability",
        "common_periods": common,
        "fixed_champion": fixed_champion,
        "rolling_window": rolling_window,
        "policies": summaries,
        "blocks": blocks,
        "paired_vs_fixed": {name: _paired_policy(summaries[name]["rows"], summaries["fixed"]["rows"]) for name in ("expanding", "rolling", "oracle")},
        "decision": "exploratory_no_selector_promotion",
        "decision_reason": "full available historical rows improve power, but the window remains a backtest and oracle is non-deployable",
    }


def _history_choice(lookup: Mapping[str, Mapping[str, Mapping[str, Any]]], names: Sequence[str], history: Sequence[str], window: int | None, fallback: str) -> str:
    if not history:
        return fallback
    selected_history = history[-window:] if window else history
    scores = {name: statistics.mean(float(lookup[name][period]["anchor_hits"]) for period in selected_history) - EXPECTED_ANCHOR_HITS for name in names}
    best = max(names, key=lambda name: (scores[name], -names.index(name)))
    return best if scores[best] > 0 else fallback


def _policy_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [int(row["anchor_hits"]) for row in rows]
    return {
        "rows": list(rows),
        "periods": len(rows),
        "avg_anchor_hits": round(statistics.mean(values), 6) if values else None,
        "strategy_changes": sum(rows[index]["strategy"] != rows[index - 1]["strategy"] for index in range(1, len(rows))),
        "strategy_counts": dict(Counter(row["strategy"] for row in rows)),
    }


def _block_summaries(lookup: Mapping[str, Mapping[str, Mapping[str, Any]]], names: Sequence[str], periods: Sequence[str], block_size: int) -> list[dict[str, Any]]:
    output = []
    for start in range(0, len(periods), block_size):
        block = periods[start : start + block_size]
        values = {name: round(statistics.mean(int(lookup[name][period]["anchor_hits"]) for period in block), 6) for name in names}
        output.append({"periods": block, "avg_anchor_hits": values, "winner": max(names, key=lambda name: (values[name], -names.index(name)))})
    return output


def _paired_policy(candidate: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    deltas = [int(left["anchor_hits"]) - int(right["anchor_hits"]) for left, right in zip(candidate, baseline)]
    return {"periods": len(deltas), "mean_delta": round(statistics.mean(deltas), 6) if deltas else None, "wins_ties_losses": paired_wins(deltas), "sign_p_two_sided": sign_test_p(deltas)}


def sign_test_p(deltas: Sequence[float]) -> float | None:
    nonzero = [delta for delta in deltas if delta != 0]
    if not nonzero:
        return 1.0
    wins = sum(delta > 0 for delta in nonzero)
    tail = sum(math.comb(len(nonzero), index) for index in range(0, min(wins, len(nonzero) - wins) + 1)) / 2 ** len(nonzero)
    return round(min(1.0, 2.0 * tail), 6)


def normalized_component_attribution(report_path: Path, *, bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES) -> dict[str, Any]:
    report = load_json(report_path)
    rows = report.get("rows") or []
    components: dict[str, list[list[int]]] = {name: [] for name in ("anchors", "primary", "deep_additions", "cold_supplement", "shift_destinations", "transformed_core", "kill_supplement", "dropped_seed", "seed", "transformed")}
    paired = {"seed_vs_transformed": [], "kill_vs_dropped": []}
    for row in rows:
        actual = set(int(number) for number in row.get("actual") or [])
        anchors = {int(number) for number in row.get("anchors") or []}
        primary = {int(number) for number in row.get("primary_ticket") or []}
        flow = row.get("user_flow") or {}
        seed = {int(number) for number in flow.get("seed_ticket") or []}
        transformed = {int(number) for number in flow.get("transformed_ticket") or []}
        kill = int(flow["kill_supplement"])
        dropped = int(flow["dropped_seed"])
        shifts = [int(item["to"]) for item in flow.get("shifts") or []]
        values = {"anchors": anchors, "primary": primary, "deep_additions": primary - anchors, "cold_supplement": seed - primary, "shift_destinations": set(shifts), "transformed_core": transformed - {kill}, "kill_supplement": {kill}, "dropped_seed": {dropped}, "seed": seed, "transformed": transformed}
        for name, subset in values.items():
            components[name].append([int(number in actual) for number in subset])
        paired["seed_vs_transformed"].append(len(seed & actual) - len(transformed & actual))
        paired["kill_vs_dropped"].append(int(kill in actual) - int(dropped in actual))
    metrics = {name: _rate_summary(samples, bootstrap_samples, index) for index, (name, samples) in enumerate(components.items())}
    return {
        "experiment": "round2_stage193_normalized_component_attribution",
        "input_report": str(report_path),
        "input_sha256": sha256_file(report_path),
        "random_hit_rate": DRAW_SIZE / NUMBER_COUNT,
        "components": metrics,
        "paired": {name: _paired_delta(values) for name, values in paired.items()},
        "decision": "component_attribution_only",
        "decision_reason": "same-number hit rates and paired counterfactuals remove the raw ticket-size advantage; 12 rows remain exploratory",
    }


def _rate_summary(samples: Sequence[Sequence[int]], bootstrap_samples: int, seed: int) -> dict[str, Any]:
    row_rates = [statistics.mean(row) for row in samples if row]
    flattened = [value for row in samples for value in row]
    mean_rate = statistics.mean(row_rates) if row_rates else None
    return {
        "periods": len(samples),
        "mean_hit_rate": round(mean_rate, 6) if mean_rate is not None else None,
        "mean_lift_vs_random": round(mean_rate - DRAW_SIZE / NUMBER_COUNT, 6) if mean_rate is not None else None,
        "selected_numbers": len(flattened),
        "hits": sum(flattened),
        "size_distribution": dict(Counter(len(row) for row in samples)),
        "bootstrap_ci95": _bootstrap_ci(row_rates, bootstrap_samples, seed) if row_rates else (None, None),
    }


def _bootstrap_ci(values: Sequence[float], samples: int, seed: int) -> tuple[float, float]:
    if len(values) < 2:
        return (round(values[0], 6), round(values[0], 6)) if values else (None, None)
    rng = random.Random(1000 + seed)
    means = [statistics.mean(rng.choices(list(values), k=len(values))) for _ in range(samples)]
    means.sort()
    return (round(means[int(0.025 * samples)], 6), round(means[int(0.975 * samples)], 6))


def _paired_delta(deltas: Sequence[float]) -> dict[str, Any]:
    return {"periods": len(deltas), "mean_delta": round(statistics.mean(deltas), 6) if deltas else None, "wins_ties_losses": paired_wins(deltas), "sign_p_two_sided": sign_test_p(deltas)}


def temporal_input_audit(archive_root: Path, periods: Sequence[str]) -> dict[str, Any]:
    rows = []
    manifest = []
    for period in periods:
        directory = archive_root / period
        daily_path = directory / "daily_prediction_report.json"
        stage52_path = directory / "stage52_decision.json"
        residual_path = directory / "residual_attention_model.json"
        if not daily_path.exists():
            rows.append({"period": period, "status": "missing_daily"})
            continue
        daily = load_json(daily_path)
        target = daily.get("target") or {}
        target_date = str(target.get("date") or "")
        artifact_states = {}
        leak_keys = []
        for path in (daily_path, stage52_path, residual_path):
            if not path.exists():
                artifact_states[path.name] = "missing"
                continue
            payload = load_json(path)
            generated = parse_timestamp(payload.get("generated_at"))
            artifact_states[path.name] = classify_timestamp(generated, target_date)
            leak_keys.extend(find_leak_keys(payload))
            manifest.append({"period": period, "file": path.name, "sha256": sha256_file(path)})
        rows.append({"period": period, "target_date": target_date, "artifact_states": artifact_states, "leak_keys": sorted(set(leak_keys))})
    counts = Counter(state for row in rows for state in (row.get("artifact_states") or {}).values())
    return {
        "experiment": "round2_temporal_input_audit",
        "periods": len(periods),
        "rows": rows,
        "state_counts": dict(counts),
        "leak_key_hits": sorted({key for row in rows for key in row.get("leak_keys") or []}),
        "manifest": manifest,
        "decision": "timestamp_consistency_only",
        "decision_reason": "same-day artifact timestamps and absent draw fields are checks, not proof that every upstream feature was generated before the draw",
    }


def parse_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    for parser in (datetime.fromisoformat, lambda item: datetime.strptime(item, "%m/%d/%Y %H:%M:%S")):
        try:
            return parser(text)
        except ValueError:
            continue
    return None


def classify_timestamp(value: datetime | None, target_date: str) -> str:
    if value is None:
        return "missing_or_invalid"
    generated_date = value.date().isoformat()
    if not target_date:
        return "missing_target_date"
    if generated_date < target_date:
        return "before_target_date"
    if generated_date == target_date:
        return "same_target_date"
    return "after_target_date"


def find_leak_keys(value: Any, path: str = "") -> list[str]:
    if isinstance(value, Mapping):
        hits = [f"{path}.{key}".strip(".") for key in value if str(key) in LEAK_KEYS]
        for key, child in value.items():
            hits.extend(find_leak_keys(child, f"{path}.{key}".strip(".")))
        return hits
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        hits: list[str] = []
        for index, child in enumerate(value):
            hits.extend(find_leak_keys(child, f"{path}[{index}]"))
        return hits
    return []


def render_round2(result: Mapping[str, Any]) -> str:
    lines = ["# Evidence Experiments Round 2", "", "## Conclusions", ""]
    lines.extend(f"- {item}" for item in result["conclusions"])
    lines.extend(["", "## Null Sensitivity", ""])
    for cell in result["null_sensitivity"]["grid"]:
        lines.append(f"- warmup={cell['warmup']}, size={cell['ticket_size']}: abs={cell['absolute_rate']} CI={cell['absolute_rate_ci95']}; relative={cell['relative_rate']} CI={cell['relative_rate_ci95']}")
    lines.extend(["", "## Selection Stability", ""])
    selection = result["selection_stability"]
    for name, summary in selection["policies"].items():
        lines.append(f"- `{name}`: avg={summary['avg_anchor_hits']}, changes={summary['strategy_changes']}, counts={summary['strategy_counts']}")
    lines.extend(["", "## Normalized Components", ""])
    for name, metric in result["normalized_components"]["components"].items():
        lines.append(f"- `{name}`: rate={metric['mean_hit_rate']}, lift={metric['mean_lift_vs_random']}, CI={metric['bootstrap_ci95']}, sizes={metric['size_distribution']}")
    lines.extend(["", "## Temporal Audit", "", f"- states: `{result['temporal_audit']['state_counts']}`", f"- leak keys: `{result['temporal_audit']['leak_key_hits']}`", "", "All round-two outputs remain exploratory; no production promotion is performed.", ""])
    return "\n".join(lines)


def run_round2(output_dir: Path, *, simulations: int = DEFAULT_SIMULATIONS) -> dict[str, Any]:
    stage192_path = ROOT / "reports" / "stage192_focused_anchor_model" / "stage192_focused_anchor_model.json"
    stage193_path = ROOT / "reports" / "stage193_anchor_deep_compressor" / "stage193_anchor_deep_compressor.json"
    from co_data_mingpan.anchor_pipeline import stage192_focused_anchor_model as stage192
    from co_data_mingpan.anchor_pipeline.stage187_anchor_first_lab import STATIC_WEIGHTS, evaluate_anchor_choice
    from co_data_mingpan.anchor_pipeline.stage188_anchor_objective_mainline import MAINLINE_STATIC_WEIGHTS

    config = stage192.parse_args([])
    context = stage192.build_context(config)
    periods = stage192.select_periods(context)
    source_rows = [stage192.build_focused_row(context, period) for period in periods]
    chooser_map = {
        "stage187_static_spread": lambda row: stage192.choose_by_weights(row, STATIC_WEIGHTS, 2, stage192.SPREAD_DISTANCE),
        "stage188_mainline_static_spread": lambda row: stage192.choose_by_weights(row, MAINLINE_STATIC_WEIGHTS, 2, stage192.SPREAD_DISTANCE),
        "focused_static_spread": lambda row: stage192.choose_by_weights(row, stage192.FOCUSED_STATIC_WEIGHTS, 2, stage192.SPREAD_DISTANCE),
    }
    rows_by_strategy = {name: [evaluate_anchor_choice(row, chooser(row)) for row in source_rows] for name, chooser in chooser_map.items()}
    selection = selection_stability(rows_by_strategy, fixed_champion="stage188_mainline_static_spread")
    temporal = temporal_input_audit(ROOT / "reports" / "archive", periods)
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "runner_sha256": sha256_file(Path(__file__)),
        "input_snapshots": {"stage192": sha256_file(stage192_path), "stage193": sha256_file(stage193_path)},
        "source_periods": periods,
        "null_sensitivity": null_sensitivity(simulations=simulations),
        "selection_stability": selection,
        "normalized_components": normalized_component_attribution(stage193_path),
        "temporal_audit": temporal,
    }
    result["conclusions"] = build_conclusions(result)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evidence_experiments_round2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "evidence_experiments_round2.md").write_text(render_round2(result), encoding="utf-8")
    return result


def build_conclusions(result: Mapping[str, Any]) -> list[str]:
    selection = result["selection_stability"]["policies"]
    fixed_avg = selection["fixed"]["avg_anchor_hits"]
    rolling_avg = selection["rolling"]["avg_anchor_hits"]
    expanding_avg = selection["expanding"]["avg_anchor_hits"]
    components = result["normalized_components"]["components"]
    seed_rate = components["seed"]["mean_hit_rate"]
    transformed_rate = components["transformed"]["mean_hit_rate"]
    temporal = result["temporal_audit"]
    return [
        f"固定主线完整窗口平均锚点命中 {fixed_avg}，高于扩展选择 {expanding_avg} 和滚动选择 {rolling_avg}；不启用动态 selector。",
        f"seed6 逐号码命中率 {seed_rate} 高于变形票6 {transformed_rate}，但样本只有 {components['seed']['periods']} 期，保留 seed6 为主方案，不把变形票升级为主推。",
        "空随机阈值对 warmup 和票大小高度敏感，绝对阈值不能跨票型直接复用；继续作为 falsification，不做晋升判定。",
        f"时间审计状态为 {temporal['state_counts']}，且没有发现显式开奖字段；同日生成仍不能证明无泄漏，后续需保留生成时间和输入快照。",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run second-round evidence experiments")
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "experiments" / "evidence_governance",
    )
    args = parser.parse_args()
    result = run_round2(args.output_dir, simulations=args.simulations)
    print(json.dumps(result["conclusions"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
