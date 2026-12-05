"""Stage119 - audit source-level cycle/statistical indicators for 3D / 排列三."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import product
import json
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

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.multi_lottery.specs import THREED_PRIZES, get_spec
from experiments.stage119_digit3_source_cycle_audit.model import (
    BUDGETS,
    EVAL_PERIODS,
    POSITION_NAMES,
    SOURCE_HISTORY,
    TOP_ROWS,
    TUNE_PERIODS,
    WIDTH_VALUES,
    Candidate,
    Config,
    Panel,
    breakeven_hit_rate,
    random_hit_rate,
    stake_per_period,
    ticket_count,
    width_label,
)
from experiments.stage119_digit3_source_cycle_audit.reporting import markdown
from experiments.stage119_digit3_source_cycle_audit.sources import rank_source, source_map, source_specs

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v159_stage119_digit3_source_cycle_audit_20260712"
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = tuple(load_history(lottery))
    panel = build_panel(rows, config)
    evaluated = [candidate_payload(panel, candidate) for candidate in panel.candidates]
    ranked_tune = rank_candidates(evaluated, segment="tune")
    ranked_eval = rank_candidates(evaluated, segment="eval")
    selected = dict(ranked_tune[0])
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "candidate_count": len(panel.candidates),
        "source_count": len(source_specs()),
        "tune_scope": segment_scope(panel, panel.tune_offsets),
        "eval_scope": segment_scope(panel, panel.eval_offsets),
        "selected": selected,
        "top_by_tune": ranked_tune[:TOP_ROWS],
        "top_by_eval_diagnostic": ranked_eval[:TOP_ROWS],
        "source_family_audit": source_family_audit(ranked_eval),
        "forward": forward_row(panel, candidate_by_name(panel.candidates, str(selected["name"]))),
        "verdict": lottery_verdict(selected),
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


def build_panel(rows: tuple[dict, ...], config: Config) -> Panel:
    tune_start = len(rows) - config.eval_periods - config.tune_periods
    eval_start = len(rows) - config.eval_periods
    if tune_start < SOURCE_HISTORY:
        raise ValueError(f"not enough history for Stage119: got {len(rows)} rows")
    all_indices = tuple(range(tune_start, len(rows)))
    offsets = {index: offset for offset, index in enumerate(all_indices)}
    return Panel(
        rows=rows,
        all_indices=all_indices,
        tune_offsets=tuple(offsets[index] for index in range(tune_start, eval_start)),
        eval_offsets=tuple(offsets[index] for index in range(eval_start, len(rows))),
        candidates=candidate_list(),
        vectors=build_vectors(rows, all_indices),
    )


def build_vectors(rows: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> dict[tuple[str, int, int], np.ndarray]:
    vectors: dict[tuple[str, int, int], np.ndarray] = {}
    specs = source_specs()
    for spec in specs:
        for position in range(3):
            rankings = [rank_source(rows, index, position, spec) for index in indices]
            draws = np.asarray([int(rows[index]["main"][position]) for index in indices], dtype=np.int16)
            for width in WIDTH_VALUES:
                vectors[(spec.name, position, width)] = np.fromiter(
                    (digit in set(ranking[:width]) for digit, ranking in zip(draws, rankings, strict=True)),
                    dtype=np.bool_,
                    count=len(indices),
                )
    return vectors


def candidate_list() -> tuple[Candidate, ...]:
    sources = source_sets()
    rows: list[Candidate] = []
    for tier, bounds in BUDGETS.items():
        for widths in width_options(bounds):
            rows.extend(make_candidate(tier, widths, names) for names in sources)
    return tuple(rows)


def source_sets() -> tuple[tuple[str, str, str], ...]:
    same = tuple((spec.name, spec.name, spec.name) for spec in source_specs())
    mixes = (
        ("trend_hot_30_120", "phase_mod7_hot", "prev_sum_mod_w720"),
        ("phase_mod7_hot", "trend_hot_30_120", "prev_span_w720"),
        ("prev_sum_mod_w720", "transition_w120", "trend_hot_60_365"),
        ("mirror_w60", "gap_w60", "hot_w60"),
        ("neighbor_w60", "phase_mod5_hot", "trend_cold_30_120"),
        ("phase_mod10_hot", "phase_mod7_hot", "phase_mod5_hot"),
        ("trend_cold_60_365", "prev_span_w365", "cold_w120"),
        ("sum_mod_w120", "phase_mod12_hot", "transition_w60"),
    )
    return same + mixes


def width_options(bounds: tuple[int, int]) -> tuple[tuple[int, int, int], ...]:
    low, high = bounds
    rows = [widths for widths in product(WIDTH_VALUES, repeat=3) if low <= ticket_count(widths) <= high]
    return tuple(sorted(rows, key=lambda item: (ticket_count(item), item)))


def make_candidate(tier: str, widths: tuple[int, int, int], sources: tuple[str, str, str]) -> Candidate:
    name = f"{tier}_{width_label(widths)}_{'-'.join(sources)}"
    return Candidate(name=name, tier=tier, sources=sources, widths=widths)


def candidate_payload(panel: Panel, candidate: Candidate) -> dict[str, Any]:
    hits = candidate_hits(panel, candidate)
    row = base_payload(panel, candidate)
    row["tune"] = summarize_segment(panel, candidate, hits, panel.tune_offsets)
    row["eval"] = summarize_segment(panel, candidate, hits, panel.eval_offsets)
    row["eval_bonferroni_p"] = round(min(1.0, row["eval"]["binomial_p"] * len(panel.candidates)), 8)
    row["selection_score"] = selection_score(row)
    return row


def base_payload(panel: Panel, candidate: Candidate) -> dict[str, Any]:
    return {
        "name": candidate.name,
        "tier": candidate.tier,
        "sources": list(candidate.sources),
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
        panel.vectors[(candidate.sources[position], position, candidate.widths[position])]
        for position in range(3)
    ]
    return parts[0] & parts[1] & parts[2]


def summarize_segment(panel: Panel, candidate: Candidate, hits: np.ndarray, offsets: Sequence[int]) -> dict[str, Any]:
    segment = hits[list(offsets)]
    periods = len(offsets)
    hit_count = int(segment.sum())
    stake = periods * stake_per_period(candidate.widths)
    gross = hit_count * THREED_PRIZES["zhixuan"]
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
        "total_net": round(float(gross - stake), 4),
        "roi": round(float((gross - stake) / stake), 8) if stake else 0.0,
        "binomial_p": binomial_tail(periods, hit_count, random_hit_rate(candidate.widths)),
    }


def selection_score(row: Mapping[str, Any]) -> float:
    tune = row["tune"]
    return round(float(tune["lift_vs_random"]) * 4.0 + float(tune["roi"]) * 0.20, 8)


def rank_candidates(rows: Sequence[Mapping[str, Any]], *, segment: str) -> list[dict[str, Any]]:
    return sorted(
        (dict(row) for row in rows),
        key=lambda row: (
            -float(row["selection_score"] if segment == "tune" else row[segment]["lift_vs_random"]),
            -float(row[segment]["roi"]),
            int(row["ticket_count"]),
            str(row["name"]),
        ),
    )


def source_family_audit(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        family = family_name(row)
        current = best.get(family)
        if current is None or float(row["eval"]["roi"]) > float(current["eval"]["roi"]):
            best[family] = row
    return [family_payload(name, row) for name, row in sorted(best.items())]


def family_name(row: Mapping[str, Any]) -> str:
    sources = tuple(str(source) for source in row.get("sources") or ())
    if any(source.startswith("phase_") for source in sources):
        return "phase_cycle"
    if any(source.startswith("trend_") for source in sources):
        return "short_long_trend"
    if any(source.startswith("prev_") for source in sources):
        return "previous_state"
    return "classic"


def family_payload(name: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "family": name,
        "top_eval_roi": row["eval"]["roi"],
        "top_eval_lift": row["eval"]["lift_vs_random"],
        "candidate": row["name"],
    }


def forward_row(panel: Panel, candidate: Candidate) -> dict[str, Any]:
    pools = pools_for(panel.rows, len(panel.rows), candidate)
    return {
        "target_period": str(int(panel.rows[-1]["period"]) + 1),
        "action": candidate.name,
        "tier": candidate.tier,
        "sources": list(candidate.sources),
        "widths_label": width_label(candidate.widths),
        "ticket_count": ticket_count(candidate.widths),
        "stake_per_period": stake_per_period(candidate.widths),
        "pools": format_pools(pools),
    }


def pools_for(rows: Sequence[Mapping[str, Any]], index: int, candidate: Candidate) -> tuple[tuple[int, ...], ...]:
    specs = source_map()
    return tuple(
        rank_source(rows, index, position, specs[candidate.sources[position]])[: candidate.widths[position]]
        for position in range(3)
    )


def format_pools(pools: Sequence[Sequence[int]]) -> dict[str, str]:
    return {name: "".join(str(digit) for digit in pools[idx]) for idx, name in enumerate(POSITION_NAMES)}


def candidate_by_name(candidates: Sequence[Candidate], name: str) -> Candidate:
    for candidate in candidates:
        if candidate.name == name:
            return candidate
    raise ValueError(f"candidate not found: {name}")


def segment_scope(panel: Panel, offsets: Sequence[int]) -> dict[str, Any]:
    return {
        "periods": len(offsets),
        "first_period": panel.rows[panel.all_indices[offsets[0]]]["period"],
        "latest_period": panel.rows[panel.all_indices[offsets[-1]]]["period"],
    }


def lottery_verdict(selected: Mapping[str, Any]) -> dict[str, Any]:
    eval_row = selected["eval"]
    return {
        "production_allowed": False,
        "selected_candidate": selected["name"],
        "selected_eval_roi": eval_row["roi"],
        "selected_eval_net": eval_row["total_net"],
        "selected_eval_bonferroni_p": selected["eval_bonferroni_p"],
        "recommendation": "source/cycle signal is shadow-only unless tune-selected OOS beats no-buy and survives correction",
    }


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage119_digit3_source_cycle_audit",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
        "lotteries": list(reports),
        "verdict": overall_verdict(),
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "lotteries": list(config.lotteries),
        "output_dir": str(config.output_dir),
        "tune_periods": config.tune_periods,
        "eval_periods": config.eval_periods,
        "source_count": len(source_specs()),
        "budget_tiers": [f"{name}={bounds[0]}..{bounds[1]}" for name, bounds in BUDGETS.items()],
    }


def overall_verdict() -> dict[str, Any]:
    return {
        "production_allowed": False,
        "recommendation": "use Stage119 to judge source families; do not promote cycle narratives without forward OOS",
        "known_risk": "cycle/phase indicators are especially prone to visual pattern overfit in iid digit streams",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage119_digit3_source_cycle_audit_report.json", dict(payload))
    (output_dir / "stage119_digit3_source_cycle_audit_summary.md").write_text(markdown(payload), encoding="utf-8")


def binomial_tail(periods: int, hits: int, probability: float) -> float:
    if hits <= 0:
        return 1.0
    mass = (1.0 - probability) ** periods
    total = 0.0
    for k in range(periods + 1):
        if k >= hits:
            total += mass
        if k < periods:
            mass *= (periods - k) / (k + 1) * probability / (1.0 - probability)
    return round(min(1.0, max(0.0, total)), 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="3d,pl3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tune-periods", type=int, default=TUNE_PERIODS)
    parser.add_argument("--eval-periods", type=int, default=EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    lotteries = tuple(part.strip() for part in args.lotteries.split(",") if part.strip())
    return Config(lotteries=lotteries, output_dir=args.output_dir, tune_periods=args.tune_periods, eval_periods=args.eval_periods)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
