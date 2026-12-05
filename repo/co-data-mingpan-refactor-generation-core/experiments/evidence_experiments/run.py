"""Run the three evidence experiments proposed in the mainline review.

These experiments are deliberately detached from production entry points. Each
result records its frozen rule, input hashes, and whether the evidence is
exploratory or suitable for a future decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
NUMBER_COUNT = 80
DRAW_SIZE = 20
TOP_K = 5
WARMUP_PERIODS = 40
SIMULATION_PERIODS = 120
SIMULATION_COUNT = 100
PROMOTION_Z = 1.2815515655446004
ANCHOR_LIFT_THRESHOLD = 0.15
EXPECTED_TOP2_ANCHOR_HITS = 1.177


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_top5_hits() -> float:
    return DRAW_SIZE * TOP_K / NUMBER_COUNT


def random_draws(seed: int, periods: int) -> list[frozenset[int]]:
    rng = random.Random(seed)
    return [frozenset(rng.sample(range(1, NUMBER_COUNT + 1), DRAW_SIZE)) for _ in range(periods)]


def frequency_ranking(history: Sequence[frozenset[int]]) -> list[int]:
    counts = Counter(number for draw in history[-WARMUP_PERIODS:] for number in draw)
    return sorted(range(1, NUMBER_COUNT + 1), key=lambda number: (-counts[number], number))


def spaced_ticket(ranking: Sequence[int], size: int) -> tuple[int, ...]:
    chosen: list[int] = []
    for number in ranking:
        if all(abs(number - existing) >= 4 for existing in chosen):
            chosen.append(number)
        if len(chosen) == size:
            break
    return tuple(chosen)


def random_falsification(seed: int = 20260723, simulations: int = SIMULATION_COUNT) -> dict[str, Any]:
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    simulation_rows = []
    for index in range(simulations):
        draws = random_draws(seed + index, SIMULATION_PERIODS)
        hits: list[int] = []
        for target_index in range(WARMUP_PERIODS, len(draws)):
            ranking = frequency_ranking(draws[:target_index])
            ticket = spaced_ticket(ranking, TOP_K)
            hits.append(len(set(ticket) & draws[target_index]))
        mean_hits = statistics.mean(hits)
        standard_error = statistics.pstdev(hits) / math.sqrt(len(hits))
        z_score = (mean_hits - expected_top5_hits()) / standard_error if standard_error else 0.0
        simulation_rows.append({
            "simulation": index,
            "seed": seed + index,
            "periods": len(hits),
            "mean_hits": round(mean_hits, 6),
            "lift_vs_random": round(mean_hits - expected_top5_hits(), 6),
            "z_vs_random": round(z_score, 6),
            "promoted": bool(z_score >= PROMOTION_Z and mean_hits - expected_top5_hits() >= ANCHOR_LIFT_THRESHOLD),
        })
    promoted = sum(row["promoted"] for row in simulation_rows)
    return {
        "experiment": "random_falsification",
        "rule": {
            "generator": "uniform_without_replacement_80_choose_20",
            "pipeline_scope": "null_frozen_frequency_anchor_proxy; not full Stage52 artifact replay",
            "selector": "frequency_last_40_then_spaced_top5",
            "warmup_periods": WARMUP_PERIODS,
            "promotion_z": PROMOTION_Z,
            "promotion_lift": ANCHOR_LIFT_THRESHOLD,
        },
        "seed": seed,
        "simulation_count": simulations,
        "simulation_periods": SIMULATION_PERIODS,
        "false_promotion_rate": round(promoted / simulations, 6),
        "promoted_runs": promoted,
        "rows": simulation_rows,
        "decision": "falsification_only",
        "decision_reason": "randomized null control; no production promotion permitted",
    }


def load_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"expected object: {path}")
    return payload


def strategy_rows(report: Mapping[str, Any], strategy: str, count: int = 2) -> dict[str, Mapping[str, Any]]:
    rows = ((report.get("strategies") or {}).get(strategy) or {}).get(f"top{count}", {}).get("recent_rows") or []
    return {str(row["period"]): row for row in rows}


def selection_policy_forward(report_path: Path) -> dict[str, Any]:
    report = load_json(report_path)
    recommendation = report.get("recommendation") or {}
    candidates = ("stage188_mainline_static_spread", "focused_static_spread", "stage187_static_spread")
    rows_by_strategy = {name: strategy_rows(report, name) for name in candidates}
    common = sorted(set.intersection(*(set(rows) for rows in rows_by_strategy.values())), key=int)
    fixed = str(recommendation.get("best_top2_strategy") or candidates[0])
    policies = {"fixed_champion": [], "prequential_selector": [], "threshold_abstain": []}
    for index, period in enumerate(common):
        history_periods = common[:index]
        scores = {
            name: statistics.mean(float(rows_by_strategy[name][past]["anchor_hits"]) for past in history_periods)
            - EXPECTED_TOP2_ANCHOR_HITS if history_periods else 0.0
            for name in candidates
        }
        best = max(candidates, key=lambda name: (scores[name], -candidates.index(name)))
        selected = best if history_periods and scores[best] > 0 else fixed
        threshold_choice = best if history_periods and scores[best] >= ANCHOR_LIFT_THRESHOLD else None
        for policy, choice in (("fixed_champion", fixed), ("prequential_selector", selected), ("threshold_abstain", threshold_choice)):
            row = rows_by_strategy[choice][period] if choice else None
            policies[policy].append({
                "period": period,
                "strategy": choice,
                "abstained": choice is None,
                "anchor_hits": row.get("anchor_hits") if row else None,
                "band_hits": row.get("band_hits") if row else None,
                "selection_history_periods": len(history_periods),
            })
    summaries = {policy: summarize_policy(rows) for policy, rows in policies.items()}
    return {
        "experiment": "stage192_selection_policy_forward",
        "input_report": str(report_path),
        "input_sha256": sha256_file(report_path),
        "candidate_strategies": list(candidates),
        "common_periods": common,
        "selection_independence": "choice at t uses only periods < t",
        "frozen_champion": fixed,
        "policies": summaries,
        "rows": policies,
        "decision": "exploratory_future_period_comparison",
        "decision_reason": "12-period current report window is exploratory, not promotion evidence",
    }


def summarize_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    observed = [row for row in rows if not row["abstained"]]
    anchors = [int(row["anchor_hits"]) for row in observed]
    bands = [int(row["band_hits"]) for row in observed]
    return {
        "periods": len(rows),
        "observed_periods": len(observed),
        "abstentions": len(rows) - len(observed),
        "avg_anchor_hits": round(statistics.mean(anchors), 6) if anchors else None,
        "avg_band_hits": round(statistics.mean(bands), 6) if bands else None,
        "strategy_sequence": [row["strategy"] for row in rows],
    }


def component_attribution(report_path: Path) -> dict[str, Any]:
    report = load_json(report_path)
    rows = report.get("rows") or []
    component_rows = []
    for row in rows:
        actual = set(row.get("actual") or [])
        anchors = set(row.get("anchors") or [])
        flow = row.get("user_flow") or {}
        transformed = set(flow.get("transformed_ticket") or [])
        kill_number = flow.get("kill_supplement")
        without_kill = transformed - {int(kill_number)} if kill_number is not None else transformed
        transformed_hits = len(transformed & actual)
        without_kill_hits = len(without_kill & actual)
        values = {
            "anchors_only": len(anchors & actual),
            "deep_fusion": int(row.get("primary_hits") or 0),
            "cold_supplement": int(flow.get("seed_hits") or 0),
            "neighbor_shift": without_kill_hits,
            "kill_ring": transformed_hits,
        }
        component_rows.append({"period": str(row["period"]), **values})
    components = ("anchors_only", "deep_fusion", "cold_supplement", "neighbor_shift", "kill_ring")
    summary = {}
    for component in components:
        values = [row[component] for row in component_rows]
        deltas = [value - row["anchors_only"] for value, row in zip(values, component_rows)]
        summary[component] = {
            "periods": len(values),
            "avg_hits": round(statistics.mean(values), 6) if values else None,
            "paired_delta_vs_anchors": round(statistics.mean(deltas), 6) if deltas else None,
            "wins_ties_losses": paired_wins(deltas),
        }
    return {
        "experiment": "stage193_component_attribution",
        "input_report": str(report_path),
        "input_sha256": sha256_file(report_path),
        "components_in_order": list(components),
        "paired_baseline": "anchors_only",
        "summary": summary,
        "rows": component_rows,
        "decision": "component_attribution_only",
        "decision_reason": "same settled rows and paired differences; no component promotion",
    }


def paired_wins(deltas: Sequence[float]) -> dict[str, int]:
    return {
        "wins": sum(delta > 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
        "losses": sum(delta < 0 for delta in deltas),
    }


def run_all(output_dir: Path, *, simulations: int = SIMULATION_COUNT) -> dict[str, Any]:
    stage192 = ROOT / "reports" / "stage192_focused_anchor_model" / "stage192_focused_anchor_model.json"
    stage193 = ROOT / "reports" / "stage193_anchor_deep_compressor" / "stage193_anchor_deep_compressor.json"
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runner_sha256": sha256_file(Path(__file__)),
        "input_snapshots": {
            "stage192": sha256_file(stage192),
            "stage193": sha256_file(stage193),
        },
        "random_falsification": random_falsification(simulations=simulations),
        "stage192_selection_policy_forward": selection_policy_forward(stage192),
        "stage193_component_attribution": component_attribution(stage193),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evidence_experiments.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "evidence_experiments.md").write_text(render_markdown(result), encoding="utf-8")
    return result


def render_markdown(result: Mapping[str, Any]) -> str:
    random_result = result["random_falsification"]
    lines = ["# Evidence Experiments", "", "## Random Falsification", "", f"- false promotion rate: `{random_result['false_promotion_rate']}` ({random_result['promoted_runs']}/{random_result['simulation_count']})"]
    lines.extend(["", "## Stage192 Selection Policies", ""])
    for name, summary in result["stage192_selection_policy_forward"]["policies"].items():
        lines.append(f"- `{name}`: observed={summary['observed_periods']}, abstentions={summary['abstentions']}, avg_anchor_hits={summary['avg_anchor_hits']}")
    lines.extend(["", "## Stage193 Components", ""])
    for name, summary in result["stage193_component_attribution"]["summary"].items():
        lines.append(f"- `{name}`: avg={summary['avg_hits']}, paired_delta={summary['paired_delta_vs_anchors']}, W/T/L={summary['wins_ties_losses']}")
    lines.extend(["", "All three outputs are exploratory evidence only; no production promotion is performed.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the three evidence-governance experiments")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "evidence_governance")
    parser.add_argument("--simulations", type=int, default=SIMULATION_COUNT)
    args = parser.parse_args()
    result = run_all(args.output_dir, simulations=args.simulations)
    print(json.dumps({key: value.get("decision") for key, value in result.items() if isinstance(value, Mapping) and "decision" in value}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
