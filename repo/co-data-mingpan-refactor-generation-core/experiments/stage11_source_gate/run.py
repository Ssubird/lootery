"""Rolling source-gate ensemble for LotteryGPT rankings."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.fusion.metrics import hit_count
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.in_context_table import build_in_context_dataset, load_in_context_checkpoint
from co_data_mingpan.models.regime_features import ALL_NUMBERS, RegimeFeatureConfig, RegimeRerankWeights, rank_score, regime_rerank
from co_data_mingpan.models.source_conditioning import current_source_rankings, source_rankings_by_period
from co_data_mingpan.sources.source_set import build_source_set

STAGE7_PATH = ROOT / "experiments" / "stage7_embedding_gpt" / "run.py"
STAGE8_PATH = ROOT / "experiments" / "stage8_in_context_table" / "run.py"
DEFAULT_SOURCE_TOP_K = 12
DEFAULT_NATIVE_NAMES = "short_frequency,medium_frequency,omission,repeat_neighbor"
DEFAULT_CANDIDATES = ("gpt_set", "gpt_data", "gpt_data_residual", "gpt_all_four", "table_source")
CUT_WEIGHTS: tuple[tuple[int, float], ...] = ((5, 0.50), (12, 0.30), (20, 0.20))


@dataclass(frozen=True)
class GateConfig:
    config_path: str
    gpt_checkpoint: Path
    in_context_checkpoint: Path
    output: Path
    source_top_k: int
    validation_tail_limit: int
    temperature: float
    top_k: int
    top_p: float
    native_data_source_names: str
    rolling_window: int
    warmup_periods: int
    grid_step: float
    prior: tuple[float, ...]


@dataclass(frozen=True)
class CandidateBundle:
    events_by_name: dict[str, tuple[RankingEvent, ...]]
    current_by_name: dict[str, tuple[int, ...]]


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def normalize(values: np.ndarray) -> np.ndarray:
    low = float(values.min()) if values.size else 0.0
    high = float(values.max()) if values.size else 0.0
    if high <= low + 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / (high - low)


def blend_rankings(rankings: Sequence[Sequence[int]], weights: Sequence[float]) -> tuple[int, ...]:
    if len(rankings) != len(weights):
        raise ValueError("rankings and weights length mismatch")
    score = np.zeros(len(ALL_NUMBERS), dtype=np.float64)
    for ranking, weight in zip(rankings, weights):
        score += float(weight) * normalize(rank_score(ranking))
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-float(score[number - 1]), number)))


def weight_grid(count: int, step: float) -> tuple[tuple[float, ...], ...]:
    units = int(round(1.0 / float(step)))
    if units <= 0 or abs(units * float(step) - 1.0) > 1e-9:
        raise ValueError("grid_step must evenly divide 1.0")
    rows = [tuple(value / units for value in row) for row in integer_simplex(count, units)]
    if not rows:
        raise ValueError("weight grid is empty")
    return tuple(rows)


def integer_simplex(count: int, total: int) -> tuple[tuple[int, ...], ...]:
    if count <= 0:
        raise ValueError("count must be positive")
    if count == 1:
        return ((int(total),),)
    rows: list[tuple[int, ...]] = []
    for value in range(total + 1):
        for tail in integer_simplex(count - 1, total - value):
            rows.append((value, *tail))
    return tuple(rows)


def composite_hit(event: RankingEvent) -> float:
    return sum(float(weight) * hit_count(event.ranked[:cut], event.actual) / float(cut) for cut, weight in CUT_WEIGHTS)


def grid_score(
    candidates: Sequence[str],
    by_name_period: Mapping[tuple[str, str], RankingEvent],
    periods: Sequence[str],
    weights: Sequence[float],
) -> float:
    scores = []
    for period in periods:
        rankings = [by_name_period[(name, period)].ranked for name in candidates]
        actual = by_name_period[(candidates[0], period)].actual
        blended = blend_rankings(rankings, weights)
        scores.append(composite_hit(RankingEvent(period, "gate", blended, actual)))
    if not scores:
        return float("-inf")
    return float(np.mean(scores))


def choose_weights(
    candidates: Sequence[str],
    by_name_period: Mapping[tuple[str, str], RankingEvent],
    periods: Sequence[str],
    grid: Sequence[Sequence[float]],
    prior: Sequence[float],
) -> tuple[float, ...]:
    scored = []
    prior_arr = np.asarray(prior, dtype=np.float64)
    for weights in grid:
        weight_arr = np.asarray(weights, dtype=np.float64)
        score = grid_score(candidates, by_name_period, periods, weights)
        distance = float(np.linalg.norm(weight_arr - prior_arr))
        scored.append((score, -distance, tuple(float(value) for value in weights)))
    return sorted(scored, key=lambda row: (-row[0], -row[1], row[2]))[0][2]


def build_stage7_base_events(stage7: Any, rows: Sequence[Mapping[str, Any]], config: GateConfig):
    app_config = load_config(config.config_path)
    source_set = build_source_set(app_config)
    source_mapping = source_rankings_by_period(source_set.historical, ("data_line",), top_k=config.source_top_k)
    eval_config = stage7.EvalConfig(
        source_top_k=config.source_top_k,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        validation_fraction=0.2,
        validation_tail_limit=config.validation_tail_limit,
        blend_weights=(0.25, 0.5, 0.75),
    )
    events, _split, _coverage = stage7.build_events(
        rows=rows,
        checkpoint=config.gpt_checkpoint,
        source_mapping=source_mapping,
        config=eval_config,
        regime_config=RegimeFeatureConfig(source_cut=config.source_top_k),
    )
    current = stage7.current_prediction(
        rows=rows,
        checkpoint=config.gpt_checkpoint,
        current_sources=current_source_rankings(source_set, ("data_line",), top_k=config.source_top_k),
        config=eval_config,
        regime_config=RegimeFeatureConfig(source_cut=config.source_top_k),
    )
    return events, current


def source_maps(config: GateConfig) -> dict[str, dict[str, tuple[tuple[int, ...], ...]]]:
    app_config = load_config(config.config_path)
    source_set = build_source_set(app_config)
    combos = {
        "gpt_data": ("data_line",),
        "gpt_data_residual": ("data_line", "residual_attention_line"),
        "gpt_all_four": ("data_line", "fusion_line", "residual_attention_line", "codex_target20"),
    }
    return {
        name: source_rankings_by_period(source_set.historical, combo, top_k=config.source_top_k)
        for name, combo in combos.items()
    }


def current_source_maps(config: GateConfig) -> dict[str, tuple[tuple[int, ...], ...]]:
    app_config = load_config(config.config_path)
    source_set = build_source_set(app_config)
    combos = {
        "gpt_data": ("data_line",),
        "gpt_data_residual": ("data_line", "residual_attention_line"),
        "gpt_all_four": ("data_line", "fusion_line", "residual_attention_line", "codex_target20"),
    }
    return {
        name: current_source_rankings(source_set, combo, top_k=config.source_top_k)
        for name, combo in combos.items()
    }


def source_rerank_event(event: RankingEvent, history_draws: Sequence[Sequence[int]], source_rankings) -> RankingEvent:
    reranked, _diag = regime_rerank(
        event.ranked,
        history_draws,
        source_rankings=source_rankings,
        config=RegimeFeatureConfig(source_cut=DEFAULT_SOURCE_TOP_K),
        weights=RegimeRerankWeights(base=1.0, source=1.25, short_momentum=0.0, mean_reversion=0.0, omission=0.0, zone_balance=0.0, last_draw_neighbor=0.0),
    )
    return RankingEvent(event.period, "source_rerank", reranked, event.actual)


def build_table_events(stage8: Any, rows: Sequence[Mapping[str, Any]], config: GateConfig):
    app_config = load_config(config.config_path)
    args = argparse.Namespace(
        config=config.config_path,
        source_names="data_line,residual_attention_line",
        native_data_source_names=config.native_data_source_names,
        source_top_k=config.source_top_k,
        validation_tail_limit=config.validation_tail_limit,
    )
    sources = stage8.build_source_maps(app_config, rows, args)
    model, history = load_in_context_checkpoint(config.in_context_checkpoint)
    dataset = build_in_context_dataset(rows, model.config, feature_rankings_by_period=sources.feature_mapping)
    events = stage8.build_events(model, dataset, history, sources.external_mapping, args)
    current = stage8.current_prediction(args, config.in_context_checkpoint, sources)
    return events, current


def build_candidates(config: GateConfig, *, include_table: bool = True) -> CandidateBundle:
    stage7 = load_experiment_module(STAGE7_PATH, "stage7_source_gate")
    stage8 = load_experiment_module(STAGE8_PATH, "stage8_source_gate")
    app_config = load_config(config.config_path)
    rows = read_json(app_config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    base_events, base_current = build_stage7_base_events(stage7, rows, config)
    set_events = tuple(event for event in base_events if event.model == "set_head")
    if not set_events:
        raise ValueError("stage7 did not produce set_head events")
    events_by_name = {"gpt_set": rename_events(set_events, "gpt_set")}
    events_by_name.update(source_candidate_events(rows, set_events, config))
    current_by_name = {"gpt_set": tuple(base_current["set_head"])}
    current_by_name.update(current_source_candidates(rows, current_by_name["gpt_set"], config))
    if include_table:
        table_events, table_current = build_table_events(stage8, rows, config)
        events_by_name["table_source"] = rename_events(filter_model(table_events, "in_context_source"), "table_source")
        current_by_name["table_source"] = tuple(table_current["in_context_source"])
    return CandidateBundle(events_by_name=events_by_name, current_by_name=current_by_name)


def source_candidate_events(rows: Sequence[Mapping[str, Any]], set_events: Sequence[RankingEvent], config: GateConfig):
    settled = settled_rows(rows)
    by_period_index = {str(row.get("period")): index for index, row in enumerate(settled)}
    maps = source_maps(config)
    result: dict[str, tuple[RankingEvent, ...]] = {}
    for name, mapping in maps.items():
        reranked = []
        for event in set_events:
            target_index = by_period_index[event.period]
            history_draws = [row_numbers(row) for row in settled[:target_index]]
            reranked.append(source_rerank_event(event, history_draws, mapping.get(event.period)))
        result[name] = rename_events(reranked, name)
    return result


def current_source_candidates(rows: Sequence[Mapping[str, Any]], base_ranking: Sequence[int], config: GateConfig):
    settled = settled_rows(rows)
    history_draws = [row_numbers(row) for row in settled]
    result: dict[str, tuple[int, ...]] = {}
    for name, source_rankings in current_source_maps(config).items():
        reranked, _diag = regime_rerank(
            base_ranking,
            history_draws,
            source_rankings=source_rankings,
            config=RegimeFeatureConfig(source_cut=config.source_top_k),
            weights=RegimeRerankWeights(base=1.0, source=1.25, short_momentum=0.0, mean_reversion=0.0, omission=0.0, zone_balance=0.0, last_draw_neighbor=0.0),
        )
        result[name] = reranked
    return result


def rename_events(events: Sequence[RankingEvent], name: str) -> tuple[RankingEvent, ...]:
    return tuple(RankingEvent(event.period, name, event.ranked, event.actual) for event in events)


def filter_model(events: Sequence[RankingEvent], model_name: str) -> tuple[RankingEvent, ...]:
    rows = tuple(event for event in events if event.model == model_name)
    if not rows:
        raise ValueError(f"no events for model {model_name}")
    return rows


def gate_events(bundle: CandidateBundle, config: GateConfig) -> tuple[list[RankingEvent], dict[str, Any]]:
    candidates = tuple(name for name in DEFAULT_CANDIDATES if name in bundle.events_by_name)
    prior = effective_prior(config.prior, len(candidates))
    by_name_period = {
        (name, event.period): event
        for name, events in bundle.events_by_name.items()
        for event in events
    }
    periods = common_periods(bundle.events_by_name, candidates)
    grid = weight_grid(len(candidates), config.grid_step)
    rows: list[RankingEvent] = []
    selections = []
    for index, period in enumerate(periods):
        weights = weights_for_period(candidates, by_name_period, periods, index, grid, config, prior)
        rankings = [by_name_period[(name, period)].ranked for name in candidates]
        actual = by_name_period[(candidates[0], period)].actual
        ranking = blend_rankings(rankings, weights)
        rows.append(RankingEvent(period, "source_gate", ranking, actual))
        selections.append({"period": period, "weights": dict(zip(candidates, weights))})
    diagnostics = {
        "candidates": list(candidates),
        "prior": list(prior),
        "grid_size": len(grid),
        "selections_tail": selections[-20:],
    }
    return rows, diagnostics


def effective_prior(prior: Sequence[float], count: int) -> tuple[float, ...]:
    """Trim and renormalize priors when an optional legacy source is unavailable."""
    if count <= 0:
        raise ValueError("source gate requires at least one candidate")
    values = tuple(float(value) for value in prior[:count])
    if len(values) < count or sum(values) <= 0:
        return tuple(1.0 / count for _ in range(count))
    total = sum(values)
    return tuple(value / total for value in values)


def weights_for_period(candidates, by_name_period, periods, index: int, grid, config: GateConfig, prior: Sequence[float]) -> tuple[float, ...]:
    if index < config.warmup_periods:
        return tuple(prior)
    start = max(0, index - config.rolling_window)
    train_periods = periods[start:index]
    return choose_weights(candidates, by_name_period, train_periods, grid, prior)


def common_periods(events_by_name: Mapping[str, Sequence[RankingEvent]], candidates: Sequence[str]) -> tuple[str, ...]:
    period_sets = [{event.period for event in events_by_name[name]} for name in candidates]
    periods = set.intersection(*period_sets)
    if not periods:
        raise ValueError("candidate events have no common periods")
    return tuple(sorted(periods, key=int))


def current_prediction(bundle: CandidateBundle, diagnostics: Mapping[str, Any], config: GateConfig) -> dict[str, list[int]]:
    candidates = tuple(diagnostics["candidates"])
    events = {name: bundle.events_by_name[name] for name in candidates}
    by_name_period = {(name, event.period): event for name, rows in events.items() for event in rows}
    periods = common_periods(events, candidates)
    grid = weight_grid(len(candidates), config.grid_step)
    weights = choose_weights(
        candidates,
        by_name_period,
        periods[-config.rolling_window :],
        grid,
        effective_prior(config.prior, len(candidates)),
    )
    rankings = [bundle.current_by_name[name] for name in candidates]
    result = {name: list(bundle.current_by_name[name][:20]) for name in candidates}
    result["source_gate"] = list(blend_rankings(rankings, weights)[:20])
    result["source_gate_weights"] = dict(zip(candidates, weights))
    return result


def run(config: GateConfig) -> dict[str, Any]:
    bundle = build_candidates(config)
    gate_rows, diagnostics = gate_events(bundle, config)
    base_rows = [event for name in DEFAULT_CANDIDATES for event in bundle.events_by_name.get(name, ())]
    events = [*base_rows, *gate_rows]
    payload = {
        "config": report_config(config),
        "gate_diagnostics": diagnostics,
        "reports": {
            "full": ranking_report(events, cuts=(5, 8, 12, 20), baseline_name="gpt_data"),
            "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name="gpt_data"),
            "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name="gpt_data"),
            "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name="gpt_data"),
        },
        "current_prediction": current_prediction(bundle, diagnostics, config),
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(config.output, payload)
    return payload


def report_config(config: GateConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "gpt_checkpoint": str(config.gpt_checkpoint),
        "in_context_checkpoint": str(config.in_context_checkpoint),
        "source_top_k": config.source_top_k,
        "validation_tail_limit": config.validation_tail_limit,
        "rolling_window": config.rolling_window,
        "warmup_periods": config.warmup_periods,
        "grid_step": config.grid_step,
        "prior": list(config.prior),
    }


def parse_prior(raw: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("prior must not be empty")
    total = sum(values)
    if total <= 0:
        raise ValueError("prior sum must be positive")
    return tuple(value / total for value in values)


def parse_args(argv: list[str] | None = None) -> GateConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--gpt-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v8_native_token_retrieval_20260516_train" / "t5_struct_native_ret_sorted_s20260516" / "stage1_lottery_gpt_model.pt")
    parser.add_argument("--in-context-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v12_in_context_table_20260516" / "t11_support64_e12" / "stage8_in_context_model.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "experiments" / "v19_source_gate_20260516" / "source_gate_report.json")
    parser.add_argument("--source-top-k", type=int, default=DEFAULT_SOURCE_TOP_K)
    parser.add_argument("--validation-tail-limit", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--native-data-source-names", default=DEFAULT_NATIVE_NAMES)
    parser.add_argument("--rolling-window", type=int, default=60)
    parser.add_argument("--warmup-periods", type=int, default=30)
    parser.add_argument("--grid-step", type=float, default=0.25)
    parser.add_argument("--prior", default="0.25,0.45,0.15,0.05,0.10")
    args = parser.parse_args(argv)
    return GateConfig(
        config_path=args.config,
        gpt_checkpoint=args.gpt_checkpoint,
        in_context_checkpoint=args.in_context_checkpoint,
        output=args.output,
        source_top_k=args.source_top_k,
        validation_tail_limit=args.validation_tail_limit,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        native_data_source_names=args.native_data_source_names,
        rolling_window=args.rolling_window,
        warmup_periods=args.warmup_periods,
        grid_step=args.grid_step,
        prior=parse_prior(args.prior),
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
