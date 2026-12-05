"""ROI backtest for fused Source/GPT rankings."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
STAGE_DIR = Path(__file__).resolve().parent
for path in (SRC, STAGE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.roi_backtest import RoiBacktestConfig, evaluate_play_plan, stable_seed, strategy_report
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt import build_gpt_dataset, encode_prompt, generate_next_draw, load_checkpoint
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan
from co_data_mingpan.sampler.ticket_sampler import probabilities_from_ranking
from co_data_mingpan.sources.source_set import build_source_set

from run import fused_ranking
from sweep import SOURCE_GROUPS


DEFAULT_VARIANTS = (
    ("gpt", "gpt_only", 0.0),
    ("fused", "recent_residual_core", 1.25),
    ("fused", "recent_residual_core", 1.5),
    ("fused", "data_only", 2.5),
)


@dataclass(frozen=True)
class FusionVariant:
    name: str
    source_names: tuple[str, ...]
    source_weight: float


@dataclass(frozen=True)
class RuntimeContext:
    rows: Sequence[Mapping[str, Any]]
    checkpoint: Path
    temperature: float
    top_k: int
    validation_fraction: float
    validation_tail_limit: int | None


@dataclass(frozen=True)
class BacktestInputs:
    validation_rows: Sequence[Mapping[str, Any]]
    lookup: Mapping[tuple[str, str], tuple[int, ...]]
    config: RoiBacktestConfig


def parse_variants(raw: str | None) -> tuple[FusionVariant, ...]:
    if not raw:
        return tuple(default_variant_rows())
    rows: list[FusionVariant] = []
    for item in raw.split(";"):
        name, group, weight = [part.strip() for part in item.split(":")]
        rows.append(FusionVariant(name, SOURCE_GROUPS[group], float(weight)))
    return tuple(rows)


def default_variant_rows() -> list[FusionVariant]:
    rows: list[FusionVariant] = []
    for kind, group, weight in DEFAULT_VARIANTS:
        source_names = () if group == "gpt_only" else SOURCE_GROUPS[group]
        rows.append(FusionVariant(f"{kind}_{group}_w{weight:g}", source_names, weight))
    return rows


def gpt_validation_rows(context: RuntimeContext) -> tuple[dict[str, Any], ...]:
    model, history = load_checkpoint(context.checkpoint)
    dataset = build_gpt_dataset(context.rows, model.config)
    train_size = int(history.get("train_size") or len(dataset) - max(1, int(round(len(dataset) * context.validation_fraction))))
    start_index = train_size
    if context.validation_tail_limit is not None:
        start_index = max(train_size, len(dataset) - int(context.validation_tail_limit))
    settled = settled_rows(context.rows)
    rows: list[dict[str, Any]] = []
    for sample_index in range(start_index, len(dataset)):
        target_index = model.config.context_draws + sample_index
        context_rows = settled[target_index - model.config.context_draws : target_index]
        prompt = encode_prompt([row_numbers(row) for row in context_rows])
        generated = generate_next_draw(
            model,
            prompt,
            seed=model.config.seed + sample_index,
            temperature=context.temperature,
            top_k=context.top_k,
        )
        rows.append(
            {
                "period": str(settled[target_index]["period"]),
                "ranked": tuple(generated["generated_order"]),
                "actual": frozenset(row_numbers(settled[target_index])),
            }
        )
    return tuple(rows)


def source_lookup(config_path: str, source_names: Sequence[str]) -> dict[tuple[str, str], tuple[int, ...]]:
    config = load_config(config_path)
    keep = set(source_names)
    result: dict[tuple[str, str], tuple[int, ...]] = {}
    for source in build_source_set(config).historical:
        if source.name in keep and source.actual_numbers:
            result[(source.name, source.period)] = source.ranked_numbers
    return result


def ranking_for_variant(
    *,
    gpt_ranked: Sequence[int],
    period: str,
    lookup: Mapping[tuple[str, str], tuple[int, ...]],
    variant: FusionVariant,
) -> tuple[int, ...] | None:
    if not variant.source_names:
        return tuple(gpt_ranked)
    available = [name for name in variant.source_names if (name, period) in lookup]
    if not available:
        return None
    rankings = [(gpt_ranked, 1.0)]
    rankings.extend((lookup[(name, period)], variant.source_weight) for name in available)
    return fused_ranking(rankings)


def period_rows_for_variant(inputs: BacktestInputs, variant: FusionVariant) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for row in inputs.validation_rows:
        period = str(row["period"])
        ranking = ranking_for_variant(gpt_ranked=row["ranked"], period=period, lookup=inputs.lookup, variant=variant)
        if ranking is None:
            continue
        probabilities = probabilities_from_ranking(ranking)
        plan = build_default_play_plan(
            probabilities,
            draws=(),
            config=PlayPlanConfig(
                multiplier=inputs.config.multiplier,
                single_count=inputs.config.single_count,
                candidate_count=inputs.config.candidate_count,
                dantuo_dan_count=inputs.config.dantuo_dan_count,
                dantuo_tuo_count=inputs.config.dantuo_tuo_count,
                seed=stable_seed(inputs.config.seed, variant.name, period),
            ),
        )
        rows.append(
            evaluate_play_plan(
                period=period,
                actual_numbers=row["actual"],
                ranking=ranking,
                plan=plan,
                multiplier=inputs.config.multiplier,
            )
        )
    return tuple(rows)


def aligned_strategy_reports(strategy_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    common = common_periods(strategy_rows)
    return {
        "period_count": len(common),
        "first_period": common[0] if common else None,
        "last_period": common[-1] if common else None,
        "strategies": {name: strategy_report_with_risk(filter_periods(rows, common)) for name, rows in sorted(strategy_rows.items())},
    }


def common_periods(strategy_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[str, ...]:
    period_sets = [set(str(row["period"]) for row in rows) for rows in strategy_rows.values()]
    if not period_sets:
        return ()
    return tuple(sorted(set.intersection(*period_sets), key=int))


def filter_periods(rows: Sequence[Mapping[str, Any]], periods: Sequence[str]) -> tuple[Mapping[str, Any], ...]:
    keep = set(periods)
    return tuple(row for row in rows if str(row["period"]) in keep)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    variants = parse_variants(args.variants)
    all_source_names = sorted({name for variant in variants for name in variant.source_names})
    lookup = source_lookup(args.config, all_source_names)
    validation_rows = gpt_validation_rows(
        RuntimeContext(rows, args.checkpoint, args.temperature, args.top_k, args.validation_fraction, args.validation_tail_limit)
    )
    roi_config = RoiBacktestConfig(
        window=len(validation_rows),
        min_train_periods=0,
        multiplier=args.multiplier,
        single_count=args.single_count,
        candidate_count=args.candidate_count,
        dantuo_dan_count=args.dantuo_dan_count,
        dantuo_tuo_count=args.dantuo_tuo_count,
        seed=args.seed,
    )
    inputs = BacktestInputs(validation_rows, lookup, roi_config)
    rows_by_strategy = {variant.name: period_rows_for_variant(inputs, variant) for variant in variants}
    return {
        "config": {
            "checkpoint": str(args.checkpoint),
            "temperature": args.temperature,
            "top_k": args.top_k,
            "validation_fraction": args.validation_fraction,
            "validation_tail_limit": args.validation_tail_limit,
            **roi_config.__dict__,
        },
        "period_count": len(validation_rows),
        "first_period": validation_rows[0]["period"] if validation_rows else None,
        "last_period": validation_rows[-1]["period"] if validation_rows else None,
        "strategies": {name: strategy_report_with_risk(rows) for name, rows in sorted(rows_by_strategy.items())},
        "aligned_common": aligned_strategy_reports(rows_by_strategy),
    }


def strategy_report_with_risk(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    report = strategy_report(rows)
    report["risk"] = {
        "singles": risk_summary(rows, "singles"),
        "dantuo": risk_summary(rows, "dantuo"),
    }
    return report


def risk_summary(rows: Sequence[Mapping[str, Any]], section: str) -> dict[str, Any]:
    values = period_net_rows(rows, section)
    net_values = [row["net_profit"] for row in values]
    gross_values = [row["gross_prize"] for row in values]
    total_gross = sum(gross_values)
    top_gross = sorted(gross_values, reverse=True)[:3]
    return {
        "period_count": len(values),
        "positive_periods": sum(value > 0 for value in net_values),
        "break_even_periods": sum(value >= 0 for value in net_values),
        "min_net": round(min(net_values), 4) if net_values else 0.0,
        "median_net": round(percentile(net_values, 0.5), 4),
        "p90_net": round(percentile(net_values, 0.9), 4),
        "max_net": round(max(net_values), 4) if net_values else 0.0,
        "top3_gross_share": round(sum(top_gross) / total_gross, 6) if total_gross else 0.0,
        "top_periods": sorted(values, key=lambda row: row["net_profit"], reverse=True)[:5],
    }


def period_net_rows(rows: Sequence[Mapping[str, Any]], section: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        payload = row[section]["evaluation"]
        result.append(
            {
                "period": str(row["period"]),
                "net_profit": float(payload["net_profit"]),
                "gross_prize": float(payload["gross_prize"]),
                "best_hits": int(row[section]["best_hits"]),
                "winning_ticket_count": int(row[section]["winning_ticket_count"]),
            }
        )
    return result


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * float(q)))))
    return ordered[index]


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = ["# Stage5 Fusion ROI Backtest", ""]
    lines.append(f"period_count: {report.get('period_count')}")
    lines.append(f"period_range: {report.get('first_period')} -> {report.get('last_period')}")
    lines.append("")
    lines.append("| strategy | n | top5 | top12 | top20 | singles ROI | singles ge3/ge4/ge5 | dantuo ROI | dantuo ge3/ge4/ge5 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, payload in sorted((report.get("strategies") or {}).items()):
        lines.append(strategy_row(name, payload))
    aligned = report.get("aligned_common")
    if isinstance(aligned, Mapping):
        lines.append("")
        lines.append("## Common Periods")
        lines.append("")
        lines.append(f"period_count: {aligned.get('period_count')}")
        lines.append(f"period_range: {aligned.get('first_period')} -> {aligned.get('last_period')}")
        lines.append("")
        lines.append("| strategy | n | top5 | top12 | top20 | singles ROI | singles ge3/ge4/ge5 | dantuo ROI | dantuo ge3/ge4/ge5 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, payload in sorted((aligned.get("strategies") or {}).items()):
            lines.append(strategy_row(name, payload))
        lines.extend(risk_markdown(aligned.get("strategies") or {}))
    lines.append("")
    return "\n".join(lines)


def risk_markdown(strategies: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Common Period Dantuo Risk", ""]
    lines.append("| strategy | positive periods | median net | p90 net | max net | top3 gross share |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, payload in sorted(strategies.items()):
        risk = payload["risk"]["dantuo"]
        lines.append(
            f"| {name} | {risk['positive_periods']} | {risk['median_net']} | {risk['p90_net']} | "
            f"{risk['max_net']} | {risk['top3_gross_share']} |"
        )
    return lines


def strategy_row(name: str, payload: Mapping[str, Any]) -> str:
        ranking = payload["ranking_hits"]
        singles = payload["singles"]
        dantuo = payload["dantuo"]
        return (
            f"| {name} | {payload['period_count']} | {ranking['top5']['avg']} | {ranking['top12']['avg']} | "
            f"{ranking['top20']['avg']} | {singles['roi']} | {hit_triplet(singles)} | {dantuo['roi']} | {hit_triplet(dantuo)} |"
        )


def hit_triplet(payload: Mapping[str, Any]) -> str:
    return f"{payload.get('periods_ge3')}/{payload.get('periods_ge4')}/{payload.get('periods_ge5')}"


def write_outputs(output_dir: Path, report: Mapping[str, Any]) -> dict[str, str]:
    json_path = output_dir / "source_gpt_fusion_roi_backtest.json"
    markdown_path = output_dir / "source_gpt_fusion_roi_backtest.md"
    write_json(json_path, report)
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage5_source_gpt_fusion")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int, default=183)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--variants")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--single-count", type=int, default=12)
    parser.add_argument("--candidate-count", type=int, default=800)
    parser.add_argument("--dantuo-dan-count", type=int, default=2)
    parser.add_argument("--dantuo-tuo-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260513)
    args = parser.parse_args(argv)
    report = build_report(args)
    outputs = write_outputs(args.output_dir, report)
    print(json.dumps({"outputs": outputs, "period_count": report["period_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
