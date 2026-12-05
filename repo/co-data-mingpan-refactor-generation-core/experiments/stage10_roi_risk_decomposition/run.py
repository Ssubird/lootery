"""ROI and drawdown decomposition for selected ranking strategies."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.data.repositories import Draw, LotteryHistoryRepository
from co_data_mingpan.evaluation.roi_backtest import evaluate_play_plan
from co_data_mingpan.models.regime_features import RegimeFeatureConfig
from co_data_mingpan.models.source_conditioning import source_rankings_by_period
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan
from co_data_mingpan.sampler.ticket_sampler import probabilities_from_ranking
from co_data_mingpan.sources.source_set import build_source_set

STAGE7_PATH = ROOT / "experiments" / "stage7_embedding_gpt" / "run.py"
STAGE8_PATH = ROOT / "experiments" / "stage8_in_context_table" / "run.py"
STAGE9_PATH = ROOT / "experiments" / "stage9_gpt_in_context_ensemble" / "run.py"
DEFAULT_SOURCE_NAMES = "data_line,residual_attention_line"
DEFAULT_NATIVE_NAMES = "short_frequency,medium_frequency,omission,repeat_neighbor"


@dataclass(frozen=True)
class RoiRiskConfig:
    config_path: str
    e1_checkpoint: Path
    t5_checkpoint: Path
    in_context_checkpoint: Path
    output_dir: Path
    source_names: str
    native_data_source_names: str
    source_top_k: int
    validation_tail_limit: int
    temperature: float
    top_k: int
    top_p: float
    multiplier: int
    single_count: int
    candidate_count: int
    dantuo_dan_count: int
    dantuo_tuo_count: int
    seed: int


@dataclass(frozen=True)
class StrategyEvents:
    name: str
    source: str
    events: tuple[Any, ...]


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def stage7_events(
    stage7: Any,
    rows: Sequence[Mapping[str, Any]],
    config: RoiRiskConfig,
    checkpoint: Path,
    *,
    source_names: str | None = None,
) -> list[Any]:
    app_config = load_config(config.config_path)
    source_set = build_source_set(app_config)
    names = stage7.parse_source_names(source_names or config.source_names)
    source_mapping = source_rankings_by_period(source_set.historical, names, top_k=config.source_top_k)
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
        checkpoint=checkpoint,
        source_mapping=source_mapping,
        config=eval_config,
        regime_config=RegimeFeatureConfig(source_cut=config.source_top_k),
    )
    return events


def stage9_events(stage8: Any, stage9: Any, rows: Sequence[Mapping[str, Any]], config: RoiRiskConfig) -> list[Any]:
    ensemble_config = stage9.EnsembleConfig(
        config_path=config.config_path,
        gpt_checkpoint=config.t5_checkpoint,
        in_context_checkpoint=config.in_context_checkpoint,
        output=config.output_dir / "_unused_stage9.json",
        gpt_model_name="set_head_source",
        in_context_model_name="in_context_source",
        source_names=config.source_names,
        native_data_source_names=config.native_data_source_names,
        source_top_k=config.source_top_k,
        validation_fraction=0.2,
        validation_tail_limit=config.validation_tail_limit,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        blend_weights=(0.25, 0.5, 0.75),
    )
    gpt_events, _split, _coverage, _current = stage9.build_gpt_events(rows, stage9.load_experiment_module(STAGE7_PATH, "stage7_for_stage10"), ensemble_config)
    table_events, _history, _source_mapping, _table_current = stage9.build_table_events(rows, stage8, ensemble_config)
    return stage9.ensemble_events(gpt_events, table_events, ensemble_config)


def selected_strategies(config: RoiRiskConfig) -> tuple[StrategyEvents, ...]:
    stage7 = load_experiment_module(STAGE7_PATH, "stage7_roi_risk")
    stage8 = load_experiment_module(STAGE8_PATH, "stage8_roi_risk")
    stage9 = load_experiment_module(STAGE9_PATH, "stage9_roi_risk")
    app_config = load_config(config.config_path)
    rows = read_json(app_config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    e1 = stage7_events(stage7, rows, config, config.e1_checkpoint)
    gpt_data = stage7_events(stage7, rows, config, config.t5_checkpoint, source_names="data_line")
    combined = stage9_events(stage8, stage9, rows, config)
    return (
        StrategyEvents("e1_hybrid5_set_generated", "stage7_e1", filter_events(e1, "hybrid5_set_generated")),
        StrategyEvents("gpt_data", "stage7_t5_data_line", filter_events(gpt_data, "set_head_source")),
        StrategyEvents("t5_set_head_source", "stage9_t5", filter_events(combined, "gpt_set_head_source")),
        StrategyEvents("front5_gpt_then_table", "stage9_ensemble", filter_events(combined, "front5_gpt_then_table")),
        StrategyEvents("adaptive_recent60_composite", "stage9_adaptive", filter_events(combined, "adaptive_recent60_composite")),
    )


def filter_events(events: Sequence[Any], model_name: str) -> tuple[Any, ...]:
    rows = tuple(event for event in events if event.model == model_name)
    if not rows:
        raise ValueError(f"no events for model: {model_name}")
    return rows


def run(config: RoiRiskConfig) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    app_config = load_config(config.config_path)
    draws = LotteryHistoryRepository(app_config.paths.raw_history).settled_draws()
    strategies = selected_strategies(config)
    report = {
        "config": report_config(config),
        "period_count": config.validation_tail_limit,
        "strategies": {
            strategy.name: evaluate_strategy(strategy, draws, config)
            for strategy in strategies
        },
    }
    write_json(config.output_dir / "stage10_roi_risk_report.json", report)
    (config.output_dir / "stage10_roi_risk_summary.md").write_text(markdown_report(report), encoding="utf-8")
    return report


def evaluate_strategy(strategy: StrategyEvents, draws: Sequence[Draw], config: RoiRiskConfig) -> dict[str, Any]:
    rows = []
    by_period = {draw.period: index for index, draw in enumerate(draws)}
    for event in sorted(strategy.events, key=lambda row: int(row.period)):
        index = by_period.get(event.period)
        if index is None:
            raise ValueError(f"period not found in raw history: {event.period}")
        plan = build_plan(event, draws[:index], config)
        rows.append(evaluate_play_plan(period=event.period, actual_numbers=event.actual, ranking=event.ranked, plan=plan, multiplier=config.multiplier))
    return {
        "source": strategy.source,
        "period_count": len(rows),
        "first_period": rows[0]["period"] if rows else None,
        "last_period": rows[-1]["period"] if rows else None,
        "ranking_hits": ranking_hit_summary(rows),
        "singles": section_summary(rows, "singles"),
        "dantuo": section_summary(rows, "dantuo"),
        "recent_periods": rows[-10:],
    }


def build_plan(event: Any, train_draws: Sequence[Draw], config: RoiRiskConfig) -> Mapping[str, Any]:
    probabilities = probabilities_from_ranking(event.ranked)
    return build_default_play_plan(
        probabilities,
        draws=train_draws,
        config=PlayPlanConfig(
            multiplier=config.multiplier,
            single_count=config.single_count,
            candidate_count=config.candidate_count,
            dantuo_dan_count=config.dantuo_dan_count,
            dantuo_tuo_count=config.dantuo_tuo_count,
            seed=stable_seed(config.seed, event.model, event.period),
        ),
    )


def ranking_hit_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for cut in (5, 8, 12, 20):
        key = f"top{cut}"
        values = [int(row["ranking_hits"][key]) for row in rows]
        result[key] = numeric_summary(values)
    return result


def section_summary(rows: Sequence[Mapping[str, Any]], section: str) -> dict[str, Any]:
    payloads = [row[section] for row in rows]
    evaluations = [row["evaluation"] for row in payloads]
    stakes = [float(row["stake"]) for row in evaluations]
    grosses = [float(row["gross_prize"]) for row in evaluations]
    nets = [float(row["net_profit"]) for row in evaluations]
    best_hits = [int(row.get("best_hits", 0)) for row in payloads]
    total_stake = sum(stakes)
    total_gross = sum(grosses)
    return {
        "stake": round(total_stake, 4),
        "gross_prize": round(total_gross, 4),
        "net_profit": round(total_gross - total_stake, 4),
        "roi": round((total_gross - total_stake) / total_stake, 6) if total_stake else 0.0,
        "positive_periods": sum(net >= 0 for net in nets),
        "median_net": round(median(nets), 4) if nets else 0.0,
        "p10_net": percentile(nets, 10),
        "p90_net": percentile(nets, 90),
        "max_drawdown": max_drawdown(nets),
        "top3_gross_share": top_gross_share(grosses, 3),
        "best_hit_summary": numeric_summary(best_hits),
        "best_hit_exact": histogram(best_hits),
        "winning_ticket_periods": sum(int(row.get("winning_ticket_count", 0)) > 0 for row in payloads),
        "hit_histogram": merge_hit_histograms(evaluations),
    }


def numeric_summary(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"avg": 0.0, "min": 0, "max": 0, "exact": {}}
    return {
        "avg": round(mean(values), 4),
        "min": min(values),
        "max": max(values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "zero": sum(value == 0 for value in values),
        "exact": histogram(values),
    }


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = int(round((len(ordered) - 1) * float(pct) / 100.0))
    return round(ordered[index], 4)


def max_drawdown(nets: Sequence[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for net in nets:
        cumulative += float(net)
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)
    return round(abs(worst), 4)


def top_gross_share(grosses: Sequence[float], count: int) -> float:
    total = sum(float(value) for value in grosses)
    if total <= 0:
        return 0.0
    top = sum(sorted((float(value) for value in grosses), reverse=True)[:count])
    return round(top / total, 6)


def histogram(values: Sequence[int]) -> dict[int, int]:
    result: dict[int, int] = {}
    for value in values:
        key = int(value)
        result[key] = result.get(key, 0) + 1
    return dict(sorted(result.items()))


def merge_hit_histograms(evaluations: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    merged: dict[int, int] = {}
    for row in evaluations:
        for key, value in row.get("hit_histogram", {}).items():
            hit = int(key)
            merged[hit] = merged.get(hit, 0) + int(value)
    return dict(sorted(merged.items()))


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = ["# Stage10 ROI Risk Decomposition", ""]
    lines.append(f"period_count: {report.get('period_count')}")
    lines.append("")
    lines.append("| strategy | top20 avg | singles ROI | singles net | singles positive | singles max DD | dantuo ROI | dantuo net | dantuo positive | dantuo max DD |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, payload in sorted((report.get("strategies") or {}).items()):
        ranking = payload["ranking_hits"]["top20"]
        singles = payload["singles"]
        dantuo = payload["dantuo"]
        lines.append(
            f"| {name} | {ranking['avg']} | {singles['roi']} | {singles['net_profit']} | {singles['positive_periods']} | {singles['max_drawdown']} | "
            f"{dantuo['roi']} | {dantuo['net_profit']} | {dantuo['positive_periods']} | {dantuo['max_drawdown']} |"
        )
    lines.append("")
    return "\n".join(lines)


def report_config(config: RoiRiskConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "e1_checkpoint": str(config.e1_checkpoint),
        "t5_checkpoint": str(config.t5_checkpoint),
        "in_context_checkpoint": str(config.in_context_checkpoint),
        "source_names": config.source_names,
        "native_data_source_names": config.native_data_source_names,
        "validation_tail_limit": config.validation_tail_limit,
        "multiplier": config.multiplier,
        "single_count": config.single_count,
        "candidate_count": config.candidate_count,
        "dantuo_dan_count": config.dantuo_dan_count,
        "dantuo_tuo_count": config.dantuo_tuo_count,
    }


def stable_seed(*parts: object) -> int:
    import hashlib

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def parse_args(argv: list[str] | None = None) -> RoiRiskConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--e1-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v3_20260515_multiseed" / "e1_sorted_s20260515" / "stage1_lottery_gpt_model.pt")
    parser.add_argument("--t5-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v8_native_token_retrieval_20260516_train" / "t5_struct_native_ret_sorted_s20260516" / "stage1_lottery_gpt_model.pt")
    parser.add_argument("--in-context-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v12_in_context_table_20260516" / "t11_support64_e12" / "stage8_in_context_model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "v16_roi_risk_20260516")
    parser.add_argument("--source-names", default=DEFAULT_SOURCE_NAMES)
    parser.add_argument("--native-data-source-names", default=DEFAULT_NATIVE_NAMES)
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--validation-tail-limit", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--single-count", type=int, default=12)
    parser.add_argument("--candidate-count", type=int, default=1500)
    parser.add_argument("--dantuo-dan-count", type=int, default=2)
    parser.add_argument("--dantuo-tuo-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260516)
    args = parser.parse_args(argv)
    return RoiRiskConfig(
        config_path=args.config,
        e1_checkpoint=args.e1_checkpoint,
        t5_checkpoint=args.t5_checkpoint,
        in_context_checkpoint=args.in_context_checkpoint,
        output_dir=args.output_dir,
        source_names=args.source_names,
        native_data_source_names=args.native_data_source_names,
        source_top_k=args.source_top_k,
        validation_tail_limit=args.validation_tail_limit,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        multiplier=args.multiplier,
        single_count=args.single_count,
        candidate_count=args.candidate_count,
        dantuo_dan_count=args.dantuo_dan_count,
        dantuo_tuo_count=args.dantuo_tuo_count,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
