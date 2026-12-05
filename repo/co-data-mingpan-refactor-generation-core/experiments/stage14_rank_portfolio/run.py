"""Rank-portfolio experiments on top of the current GPT/source candidates."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.models.regime_features import ALL_NUMBERS

STAGE11_PATH = ROOT / "experiments" / "stage11_source_gate" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v23_rank_portfolio_20260516"
DEFAULT_GPT_CHECKPOINT = (
    ROOT
    / "reports"
    / "experiments"
    / "v8_native_token_retrieval_20260516_train"
    / "t5_struct_native_ret_sorted_s20260516"
    / "stage1_lottery_gpt_model.pt"
)
DEFAULT_IN_CONTEXT_CHECKPOINT = (
    ROOT / "reports" / "experiments" / "v12_in_context_table_20260516" / "t11_support64_e12" / "stage8_in_context_model.pt"
)
PRIMARY = "gpt_data"
CUTS = (5, 8, 12, 20)
WINDOWS = ("last60", "last120", "last240")


@dataclass(frozen=True)
class PortfolioConfig:
    config_path: str
    gpt_checkpoint: Path
    in_context_checkpoint: Path
    output_dir: Path
    source_top_k: int
    validation_tail_limit: int
    temperature: float
    top_k: int
    top_p: float
    rolling_window: int
    warmup_periods: int
    grid_step: float
    prior: str


@dataclass(frozen=True)
class Recipe:
    name: str
    kind: str
    sources: tuple[str, ...]
    weights: tuple[float, ...] = ()
    front_size: int = 0


def recipe_grid() -> tuple[Recipe, ...]:
    return (
        Recipe("blend_data75_residual25", "blend", (PRIMARY, "gpt_data_residual"), (0.75, 0.25)),
        Recipe("blend_data50_residual50", "blend", (PRIMARY, "gpt_data_residual"), (0.50, 0.50)),
        Recipe("blend_data75_gate25", "blend", (PRIMARY, "source_gate"), (0.75, 0.25)),
        Recipe("blend_data50_gate50", "blend", (PRIMARY, "source_gate"), (0.50, 0.50)),
        Recipe("blend_data50_residual25_gate25", "blend", (PRIMARY, "gpt_data_residual", "source_gate"), (0.50, 0.25, 0.25)),
        Recipe("blend_data34_residual33_gate33", "blend", (PRIMARY, "gpt_data_residual", "source_gate"), (0.34, 0.33, 0.33)),
        Recipe("front5_gate_fill_data", "front_fill", ("source_gate", PRIMARY), front_size=5),
        Recipe("front8_gate_fill_data", "front_fill", ("source_gate", PRIMARY), front_size=8),
        Recipe("front12_gate_fill_data", "front_fill", ("source_gate", PRIMARY), front_size=12),
        Recipe("front5_residual_fill_data", "front_fill", ("gpt_data_residual", PRIMARY), front_size=5),
        Recipe("front8_residual_fill_data", "front_fill", ("gpt_data_residual", PRIMARY), front_size=8),
        Recipe("front5_gate_fill_residual", "front_fill", ("source_gate", "gpt_data_residual"), front_size=5),
        Recipe("front8_gate_fill_residual", "front_fill", ("source_gate", "gpt_data_residual"), front_size=8),
    )


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_stage11_config(stage11: Any, config: PortfolioConfig):
    return stage11.GateConfig(
        config_path=config.config_path,
        gpt_checkpoint=config.gpt_checkpoint,
        in_context_checkpoint=config.in_context_checkpoint,
        output=config.output_dir / "_unused_source_gate.json",
        source_top_k=config.source_top_k,
        validation_tail_limit=config.validation_tail_limit,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        native_data_source_names=stage11.DEFAULT_NATIVE_NAMES,
        rolling_window=config.rolling_window,
        warmup_periods=config.warmup_periods,
        grid_step=config.grid_step,
        prior=stage11.parse_prior(config.prior),
    )


def full_current_rankings(stage11: Any, bundle: Any, diagnostics: Mapping[str, Any], gate_config: Any) -> dict[str, tuple[int, ...]]:
    candidates = tuple(diagnostics["candidates"])
    events = {name: bundle.events_by_name[name] for name in candidates}
    by_period = {(name, event.period): event for name, rows in events.items() for event in rows}
    periods = stage11.common_periods(events, candidates)
    grid = stage11.weight_grid(len(candidates), gate_config.grid_step)
    weights = stage11.choose_weights(candidates, by_period, periods[-gate_config.rolling_window :], grid, gate_config.prior)
    rankings = [bundle.current_by_name[name] for name in candidates]
    result = {name: tuple(bundle.current_by_name[name]) for name in candidates}
    result["source_gate"] = stage11.blend_rankings(rankings, weights)
    return result


def base_events(stage11: Any, gate_config: Any) -> tuple[dict[str, tuple[RankingEvent, ...]], dict[str, tuple[int, ...]], Mapping[str, Any]]:
    bundle = stage11.build_candidates(gate_config)
    gate_events, diagnostics = stage11.gate_events(bundle, gate_config)
    events = {name: tuple(rows) for name, rows in bundle.events_by_name.items()}
    events["source_gate"] = tuple(gate_events)
    current = full_current_rankings(stage11, bundle, diagnostics, gate_config)
    return events, current, diagnostics


def recipe_events(base: Mapping[str, Sequence[RankingEvent]], recipes: Sequence[Recipe]) -> list[RankingEvent]:
    rows: list[RankingEvent] = []
    for recipe in recipes:
        for period in common_periods(base, recipe.sources):
            ranking = apply_recipe(recipe, {source: event_for(base, source, period).ranked for source in recipe.sources})
            actual = event_for(base, recipe.sources[0], period).actual
            rows.append(RankingEvent(period, recipe.name, ranking, actual))
    return rows


def current_recipes(current: Mapping[str, Sequence[int]], recipes: Sequence[Recipe]) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for recipe in recipes:
        ranking = apply_recipe(recipe, {source: tuple(current[source]) for source in recipe.sources})
        result[recipe.name] = list(ranking[:20])
    return result


def apply_recipe(recipe: Recipe, rankings: Mapping[str, Sequence[int]]) -> tuple[int, ...]:
    if recipe.kind == "blend":
        return blend_rankings([rankings[source] for source in recipe.sources], recipe.weights)
    if recipe.kind == "front_fill":
        front, back = (rankings[source] for source in recipe.sources)
        return merge_front(front, back, recipe.front_size)
    raise ValueError(f"unknown recipe kind: {recipe.kind}")


def blend_rankings(rankings: Sequence[Sequence[int]], weights: Sequence[float]) -> tuple[int, ...]:
    if len(rankings) != len(weights):
        raise ValueError("rankings and weights length mismatch")
    scores = {number: 0.0 for number in ALL_NUMBERS}
    for ranking, weight in zip(rankings, weights):
        for index, number in enumerate(ranking):
            scores[int(number)] += float(weight) * (len(ALL_NUMBERS) - index)
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-scores[number], number)))


def merge_front(front: Sequence[int], back: Sequence[int], front_size: int) -> tuple[int, ...]:
    values: list[int] = []
    seen: set[int] = set()
    for number in [*front[:front_size], *back, *ALL_NUMBERS]:
        value = int(number)
        if value not in seen:
            values.append(value)
            seen.add(value)
    return tuple(values)


def common_periods(events: Mapping[str, Sequence[RankingEvent]], sources: Sequence[str]) -> tuple[str, ...]:
    period_sets = [{event.period for event in events[source]} for source in sources]
    periods = set.intersection(*period_sets)
    if not periods:
        raise ValueError(f"no common periods for {sources}")
    return tuple(sorted(periods, key=int))


def event_for(events: Mapping[str, Sequence[RankingEvent]], source: str, period: str) -> RankingEvent:
    for event in events[source]:
        if event.period == period:
            return event
    raise KeyError(f"missing event {source}/{period}")


def reports(events: Sequence[RankingEvent]) -> dict[str, Any]:
    return {
        "full": ranking_report(events, cuts=CUTS, baseline_name=PRIMARY),
        "last60": ranking_report(events, cuts=CUTS, window=60, baseline_name=PRIMARY),
        "last120": ranking_report(events, cuts=CUTS, window=120, baseline_name=PRIMARY),
        "last240": ranking_report(events, cuts=CUTS, window=240, baseline_name=PRIMARY),
    }


def score_table(report_map: Mapping[str, Any]) -> list[dict[str, Any]]:
    models = sorted((report_map["last240"].get("summary") or {}).keys())
    rows = [score_model(model, report_map) for model in models]
    return sorted(rows, key=lambda row: (row["robust_score"], row["last240_top20"], row["last240_top12"]), reverse=True)


def score_model(model: str, report_map: Mapping[str, Any]) -> dict[str, Any]:
    weights = {"last60": 0.2, "last120": 0.3, "last240": 0.5}
    score = 0.0
    for window, weight in weights.items():
        row = report_map[window]["summary"][model]
        score += weight * cut_score(row)
    last240 = report_map["last240"]["summary"][model]
    return {
        "model": model,
        "robust_score": round(score, 6),
        "last240_top5": metric_avg(last240, 5),
        "last240_top8": metric_avg(last240, 8),
        "last240_top12": metric_avg(last240, 12),
        "last240_top20": metric_avg(last240, 20),
    }


def cut_score(row: Mapping[str, Any]) -> float:
    return 0.10 * metric_avg(row, 5) + 0.20 * metric_avg(row, 8) + 0.30 * metric_avg(row, 12) + 0.40 * metric_avg(row, 20)


def metric_avg(row: Mapping[str, Any], cut: int) -> float:
    block = row.get(f"top{cut}")
    if not isinstance(block, Mapping) or "avg" not in block:
        raise KeyError(f"missing top{cut}.avg")
    return float(block["avg"])


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage14 Rank Portfolio", ""]
    lines.append(f"primary_baseline: {PRIMARY}")
    lines.append("")
    lines.append("| rank | model | robust | top5 | top8 | top12 | top20 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for index, row in enumerate(payload["score_table"][:20], start=1):
        lines.append(
            f"| {index} | {row['model']} | {row['robust_score']} | {row['last240_top5']} | "
            f"{row['last240_top8']} | {row['last240_top12']} | {row['last240_top20']} |"
        )
    lines.extend(["", "## Current Top Predictions", ""])
    for name, ranking in payload["current_prediction"].items():
        lines.append(f"- {name}: {nums(ranking)}")
    lines.append("")
    return "\n".join(lines)


def nums(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values[:20])


def run(config: PortfolioConfig) -> dict[str, Any]:
    stage11 = load_experiment_module(STAGE11_PATH, "stage11_rank_portfolio")
    gate_config = build_stage11_config(stage11, config)
    base, current, diagnostics = base_events(stage11, gate_config)
    recipes = recipe_grid()
    events = [event for name in sorted(base) for event in base[name]]
    events.extend(recipe_events(base, recipes))
    report_map = reports(events)
    current_prediction = {name: list(values[:20]) for name, values in current.items()}
    current_prediction.update(current_recipes(current, recipes))
    payload = {
        "config": report_config(config),
        "gate_diagnostics": diagnostics,
        "recipes": [recipe.__dict__ for recipe in recipes],
        "reports": report_map,
        "score_table": score_table(report_map),
        "current_prediction": current_prediction,
    }
    write_outputs(payload, config.output_dir)
    return payload


def report_config(config: PortfolioConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "gpt_checkpoint": str(config.gpt_checkpoint),
        "in_context_checkpoint": str(config.in_context_checkpoint),
        "source_top_k": config.source_top_k,
        "validation_tail_limit": config.validation_tail_limit,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage14_rank_portfolio_report.json", dict(payload))
    (output_dir / "stage14_rank_portfolio_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> PortfolioConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--gpt-checkpoint", type=Path, default=DEFAULT_GPT_CHECKPOINT)
    parser.add_argument("--in-context-checkpoint", type=Path, default=DEFAULT_IN_CONTEXT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--validation-tail-limit", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--rolling-window", type=int, default=60)
    parser.add_argument("--warmup-periods", type=int, default=30)
    parser.add_argument("--grid-step", type=float, default=0.25)
    parser.add_argument("--prior", default="0.25,0.45,0.15,0.05,0.10")
    args = parser.parse_args(argv)
    return PortfolioConfig(
        config_path=args.config,
        gpt_checkpoint=args.gpt_checkpoint,
        in_context_checkpoint=args.in_context_checkpoint,
        output_dir=args.output_dir,
        source_top_k=args.source_top_k,
        validation_tail_limit=args.validation_tail_limit,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        rolling_window=args.rolling_window,
        warmup_periods=args.warmup_periods,
        grid_step=args.grid_step,
        prior=args.prior,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
