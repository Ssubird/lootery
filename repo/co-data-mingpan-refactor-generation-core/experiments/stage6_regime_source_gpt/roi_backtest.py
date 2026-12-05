"""ROI risk backtest for Stage6 LotteryGPT + regime/source rankings."""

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
from co_data_mingpan.models.regime_features import RegimeFeatureConfig, RegimeRerankWeights, regime_rerank
from co_data_mingpan.models.source_conditioning import source_coverage_report, source_rankings_by_period
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan
from co_data_mingpan.sampler.ticket_sampler import probabilities_from_ranking
from co_data_mingpan.sources.source_set import build_source_set

from run import parse_source_names, source_prompt_for_checkpoint


DEFAULT_VARIANTS = ("gpt", "default", "source_only", "source_reversion", "source_weight_175")


@dataclass(frozen=True)
class RoiVariant:
    name: str
    weights: RegimeRerankWeights | None


@dataclass(frozen=True)
class RankingRow:
    period: str
    actual: frozenset[int]
    rankings: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class RankingBuildResult:
    rows: tuple[RankingRow, ...]
    source_coverage: Mapping[str, Any]
    diagnostics_recent: tuple[Mapping[str, Any], ...]


def variant_names(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_VARIANTS
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise ValueError("variants must contain at least one name")
    return names


def variant_for_name(name: str, args: argparse.Namespace) -> RoiVariant:
    if name == "gpt":
        return RoiVariant(name, None)
    if name == "default":
        return RoiVariant(name, args_to_weights(args))
    if name == "source_only":
        return RoiVariant(
            name,
            RegimeRerankWeights(
                base=1.0,
                source=1.25,
                short_momentum=0.0,
                mean_reversion=0.0,
                omission=0.0,
                zone_balance=0.0,
                last_draw_neighbor=0.0,
            ),
        )
    if name == "source_reversion":
        return RoiVariant(
            name,
            RegimeRerankWeights(
                base=1.0,
                source=1.25,
                short_momentum=0.0,
                mean_reversion=0.20,
                omission=0.15,
                zone_balance=0.12,
                last_draw_neighbor=0.0,
            ),
        )
    if name == "source_weight_175":
        return RoiVariant(
            name,
            RegimeRerankWeights(
                base=1.0,
                source=1.75,
                short_momentum=0.30,
                mean_reversion=0.20,
                omission=0.15,
                zone_balance=0.12,
                last_draw_neighbor=0.05,
            ),
        )
    if name == "regime_only":
        return RoiVariant(
            name,
            RegimeRerankWeights(
                base=1.0,
                source=0.0,
                short_momentum=0.30,
                mean_reversion=0.20,
                omission=0.15,
                zone_balance=0.12,
                last_draw_neighbor=0.05,
            ),
        )
    raise ValueError(f"unknown ROI variant: {name}")


def args_to_weights(args: argparse.Namespace) -> RegimeRerankWeights:
    return RegimeRerankWeights(
        base=args.base_weight,
        source=args.source_weight,
        short_momentum=args.short_momentum_weight,
        mean_reversion=args.mean_reversion_weight,
        omission=args.omission_weight,
        zone_balance=args.zone_balance_weight,
        last_draw_neighbor=args.last_draw_neighbor_weight,
    )


def regime_config_from_args(args: argparse.Namespace) -> RegimeFeatureConfig:
    return RegimeFeatureConfig(
        short_window=args.short_window,
        medium_window=args.medium_window,
        long_window=args.long_window,
        half_life=args.half_life,
        source_cut=args.source_top_k,
    )


def build_ranking_rows(args: argparse.Namespace, variants: Sequence[RoiVariant]) -> RankingBuildResult:
    config = load_config(args.config)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    source_names = parse_source_names(args.source_names)
    source_set = build_source_set(config)
    source_mapping = source_rankings_by_period(source_set.historical, source_names, top_k=args.source_top_k)
    model, history = load_checkpoint(args.checkpoint)
    dataset = build_gpt_dataset(rows, model.config)
    train_size = int(history.get("train_size") or len(dataset) - max(1, int(round(len(dataset) * args.validation_fraction))))
    start_index = train_size
    if args.validation_tail_limit is not None:
        start_index = max(train_size, len(dataset) - int(args.validation_tail_limit))
    settled = settled_rows(rows)
    ranking_rows: list[RankingRow] = []
    diagnostics: list[Mapping[str, Any]] = []
    regime_config = regime_config_from_args(args)
    for sample_index in range(start_index, len(dataset)):
        row, diag = build_sample_row(
            args=args,
            model=model,
            history=history,
            settled=settled,
            source_mapping=source_mapping,
            sample_index=sample_index,
            variants=variants,
            regime_config=regime_config,
        )
        ranking_rows.append(row)
        diagnostics.append(diag)
    coverage_periods = [row.period for row in ranking_rows]
    return RankingBuildResult(
        rows=tuple(ranking_rows),
        source_coverage=source_coverage_report(source_mapping, coverage_periods),
        diagnostics_recent=tuple(diagnostics[-20:]),
    )


def build_sample_row(
    *,
    args: argparse.Namespace,
    model: Any,
    history: Mapping[str, Any],
    settled: Sequence[Mapping[str, Any]],
    source_mapping: Mapping[str, Sequence[Sequence[int]]],
    sample_index: int,
    variants: Sequence[RoiVariant],
    regime_config: RegimeFeatureConfig,
) -> tuple[RankingRow, Mapping[str, Any]]:
    target_index = model.config.context_draws + sample_index
    period = str(settled[target_index].get("period"))
    context_rows = settled[target_index - model.config.context_draws : target_index]
    history_draws = [row_numbers(row) for row in settled[:target_index]]
    source_rankings = source_mapping.get(period)
    prompt_sources, prompt_status = source_prompt_for_checkpoint(model, history, source_rankings, source_top_k=args.source_top_k)
    prompt = encode_prompt([row_numbers(row) for row in context_rows], source_rankings=prompt_sources, source_top_k=args.source_top_k)
    generated = generate_next_draw(
        model,
        prompt,
        seed=model.config.seed + sample_index,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    gpt_ranked = tuple(generated["generated_order"])
    rankings = build_variant_rankings(
        gpt_ranked=gpt_ranked,
        history_draws=history_draws,
        source_rankings=source_rankings,
        variants=variants,
        regime_config=regime_config,
    )
    diag = {"period": period, "source_count": len(source_rankings or ()), "source_prompt_status": prompt_status}
    return RankingRow(period, frozenset(row_numbers(settled[target_index])), rankings), diag


def build_variant_rankings(
    *,
    gpt_ranked: Sequence[int],
    history_draws: Sequence[Sequence[int]],
    source_rankings: Sequence[Sequence[int]] | None,
    variants: Sequence[RoiVariant],
    regime_config: RegimeFeatureConfig,
) -> Mapping[str, tuple[int, ...]]:
    rows: dict[str, tuple[int, ...]] = {}
    for variant in variants:
        if variant.weights is None:
            rows[variant.name] = tuple(gpt_ranked)
            continue
        reranked, _diag = regime_rerank(
            gpt_ranked,
            history_draws,
            source_rankings=source_rankings,
            config=regime_config,
            weights=variant.weights,
        )
        rows[variant.name] = tuple(reranked)
    return rows


def rows_for_strategy(*, ranking_rows: Sequence[RankingRow], name: str, config: RoiBacktestConfig) -> tuple[Mapping[str, Any], ...]:
    rows: list[Mapping[str, Any]] = []
    for row in ranking_rows:
        ranking = row.rankings[name]
        probabilities = probabilities_from_ranking(ranking)
        plan = build_default_play_plan(
            probabilities,
            draws=(),
            config=PlayPlanConfig(
                multiplier=config.multiplier,
                single_count=config.single_count,
                candidate_count=config.candidate_count,
                dantuo_dan_count=config.dantuo_dan_count,
                dantuo_tuo_count=config.dantuo_tuo_count,
                seed=stable_seed(config.seed, name, row.period),
            ),
        )
        rows.append(evaluate_play_plan(period=row.period, actual_numbers=row.actual, ranking=ranking, plan=plan, multiplier=config.multiplier))
    return tuple(rows)


def build_report(args: argparse.Namespace) -> Mapping[str, Any]:
    variants = tuple(variant_for_name(name, args) for name in variant_names(args.variants))
    ranking_result = build_ranking_rows(args, variants)
    roi_config = RoiBacktestConfig(
        window=len(ranking_result.rows),
        min_train_periods=0,
        multiplier=args.multiplier,
        single_count=args.single_count,
        candidate_count=args.candidate_count,
        dantuo_dan_count=args.dantuo_dan_count,
        dantuo_tuo_count=args.dantuo_tuo_count,
        seed=args.seed,
    )
    strategy_rows = {variant.name: rows_for_strategy(ranking_rows=ranking_result.rows, name=variant.name, config=roi_config) for variant in variants}
    return {
        "config": report_config(args, roi_config, variants),
        "period_count": len(ranking_result.rows),
        "first_period": ranking_result.rows[0].period if ranking_result.rows else None,
        "last_period": ranking_result.rows[-1].period if ranking_result.rows else None,
        "source_coverage": ranking_result.source_coverage,
        "diagnostics_recent": list(ranking_result.diagnostics_recent),
        "strategies": {name: strategy_report_with_risk(rows) for name, rows in sorted(strategy_rows.items())},
    }


def report_config(args: argparse.Namespace, roi_config: RoiBacktestConfig, variants: Sequence[RoiVariant]) -> Mapping[str, Any]:
    return {
        "checkpoint": str(args.checkpoint),
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "validation_fraction": args.validation_fraction,
        "validation_tail_limit": args.validation_tail_limit,
        "source_names": list(parse_source_names(args.source_names)),
        "source_top_k": args.source_top_k,
        "regime_config": regime_config_from_args(args).__dict__,
        "variants": [variant.name for variant in variants],
        **roi_config.__dict__,
    }


def strategy_report_with_risk(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    report = strategy_report(rows)
    report["risk"] = {
        "singles": risk_summary(rows, "singles"),
        "dantuo": risk_summary(rows, "dantuo"),
    }
    return report


def risk_summary(rows: Sequence[Mapping[str, Any]], section: str) -> Mapping[str, Any]:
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
        "max_drawdown": max_drawdown(net_values),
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


def max_drawdown(values: Sequence[float]) -> float:
    peak = 0.0
    equity = 0.0
    worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return round(worst, 4)


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = ["# Stage6 Regime Source ROI Backtest", ""]
    lines.append(f"period_count: {report.get('period_count')}")
    lines.append(f"period_range: {report.get('first_period')} -> {report.get('last_period')}")
    lines.append("")
    lines.append("| strategy | top5 | top12 | top20 | singles ROI | singles ge3/ge4/ge5 | dantuo ROI | dantuo ge3/ge4/ge5 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, payload in sorted((report.get("strategies") or {}).items()):
        lines.append(strategy_row(name, payload))
    lines.extend(risk_markdown(report.get("strategies") or {}))
    lines.append("")
    return "\n".join(lines)


def strategy_row(name: str, payload: Mapping[str, Any]) -> str:
    ranking = payload["ranking_hits"]
    singles = payload["singles"]
    dantuo = payload["dantuo"]
    return (
        f"| {name} | {ranking['top5']['avg']} | {ranking['top12']['avg']} | {ranking['top20']['avg']} | "
        f"{singles['roi']} | {hit_triplet(singles)} | {dantuo['roi']} | {hit_triplet(dantuo)} |"
    )


def hit_triplet(payload: Mapping[str, Any]) -> str:
    return f"{payload.get('periods_ge3')}/{payload.get('periods_ge4')}/{payload.get('periods_ge5')}"


def risk_markdown(strategies: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Dantuo Risk", ""]
    lines.append("| strategy | positive periods | median net | p90 net | max net | max drawdown | top3 gross share |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, payload in sorted(strategies.items()):
        risk = payload["risk"]["dantuo"]
        lines.append(
            f"| {name} | {risk['positive_periods']} | {risk['median_net']} | {risk['p90_net']} | "
            f"{risk['max_net']} | {risk['max_drawdown']} | {risk['top3_gross_share']} |"
        )
    return lines


def write_outputs(output_dir: Path, report: Mapping[str, Any]) -> Mapping[str, str]:
    json_path = output_dir / "stage6_regime_source_roi_backtest.json"
    markdown_path = output_dir / "stage6_regime_source_roi_backtest.md"
    write_json(json_path, report)
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage6_regime_source_gpt")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--source-names", default="data_line,fusion_line,residual_attention_line,codex_target20")
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--short-window", type=int, default=12)
    parser.add_argument("--medium-window", type=int, default=36)
    parser.add_argument("--long-window", type=int, default=120)
    parser.add_argument("--half-life", type=float, default=18.0)
    parser.add_argument("--base-weight", type=float, default=1.0)
    parser.add_argument("--source-weight", type=float, default=1.25)
    parser.add_argument("--short-momentum-weight", type=float, default=0.30)
    parser.add_argument("--mean-reversion-weight", type=float, default=0.20)
    parser.add_argument("--omission-weight", type=float, default=0.15)
    parser.add_argument("--zone-balance-weight", type=float, default=0.12)
    parser.add_argument("--last-draw-neighbor-weight", type=float, default=0.05)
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
