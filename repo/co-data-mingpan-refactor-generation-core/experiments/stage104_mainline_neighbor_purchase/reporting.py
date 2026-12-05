"""Markdown reporting for Stage104 neighbor purchase audit."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += near_table(payload)
    lines += top_strategy_table(payload)
    lines += selected_model_tables(payload)
    lines += forward_lines(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    return [
        "# Stage104 - Mainline Neighbor Purchase Audit",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval_periods: `{config['eval_periods']}`",
        f"- extra_actual_period: `{config['extra_actual_period']}`",
        f"- source_names: `{', '.join(config['source_names'])}`",
        "",
    ]


def near_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Near-Miss Diagnostics",
        "",
        "| model | periods | range | exact avg | halo1 avg | halo1 random | halo1 lift | near-only | halo2 avg | halo2 lift |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["near_miss_diagnostics"].values():
        lines.append(
            f"| `{row['model']}` | {row['periods']} | `{row['first_period']}-{row['last_period']}` | "
            f"{row['avg_exact_hits']:.3f} | {row['avg_halo1_hits']:.3f} | "
            f"{row['halo1_random_expected']:.3f} | {row['halo1_lift']:+.3f} | "
            f"{row['avg_near1_only_hits']:.3f} | {row['avg_halo2_hits']:.3f} | "
            f"{row['halo2_lift']:+.3f} |"
        )
    return lines + [""]


def top_strategy_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Top Strategies By No-Top ROI",
        "",
        "| rank | model | strategy | periods | stake | net | ROI | no-top net | no-top ROI | avg tickets | ge3 | ge4 | ge5 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(payload["top_by_no_top_roi"][:15], start=1):
        lines.append(strategy_row(index, row))
    return lines + [""]


def strategy_row(index: int, row: Mapping[str, Any]) -> str:
    return (
        f"| {index} | `{row['model']}` | `{row['strategy']}` | {row['periods']} | "
        f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | {row['roi']:+.2%} | "
        f"{row['total_net_no_top']:+.0f} | {row['no_top_roi']:+.2%} | "
        f"{row['avg_tickets']:.2f} | {row['ge3_periods']} | {row['ge4_periods']} | "
        f"{row['ge5_periods']} |"
    )


def selected_model_tables(payload: Mapping[str, Any]) -> list[str]:
    metrics = payload["strategy_metrics"]
    names = ("fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")
    lines = ["## Mainline Strategy Details", ""]
    for model in names:
        rows = [row for row in metrics.values() if row["model"] == model]
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: (-float(row["no_top_roi"]), row["strategy"]))
        lines += [
            f"### `{model}`",
            "",
            "| strategy | stake | net | ROI | no-top ROI | avg tickets | avg hits | ge3 | ge4 | ge5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| `{row['strategy']}` | {row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['roi']:+.2%} | {row['no_top_roi']:+.2%} | {row['avg_tickets']:.2f} | "
                f"{row['avg_best_hits']:.3f} | {row['ge3_periods']} | {row['ge4_periods']} | {row['ge5_periods']} |"
            )
        lines.append("")
    return lines


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    forward = payload["forward"]
    lines = [
        "## Forward Check",
        "",
        f"- extra_actual_period: `{forward['extra_actual_period']}`",
        "",
    ]
    manual = forward.get("manual_pool")
    if manual:
        lines += manual_lines(manual)
    for model in ("fusion_line", "residual_attention_line", "rrf_fusion_residual_ml"):
        if model not in forward["models"]:
            continue
        lines += forward_model_lines(model, forward["models"][model])
    return lines


def manual_lines(manual: Mapping[str, Any]) -> list[str]:
    evaluation = manual.get("evaluation") or {}
    return [
        "### User Manual Pool",
        "",
        f"- pool: `{fmt(manual['pool'])}`",
        f"- halo1: `{fmt(manual['halo1'])}`",
        f"- pool_hits: `{fmt(manual['pool_hits'])}`",
        f"- halo1_hits: `{fmt(manual['halo1_hits'])}`",
        f"- fushi tickets: `{manual['ticket_count']}`",
        f"- stake/net: `{manual['stake']:.0f}` / `{evaluation.get('net_profit')}`",
        "",
    ]


def forward_model_lines(model: str, rows: Mapping[str, Any]) -> list[str]:
    keep = ("base_xuan5", "one_swap_pm_xuan5", "two_swap_pm_budget20_xuan5", "halo_pool6_xuan5", "halo_xuan7_single")
    lines = [f"### `{model}`", ""]
    for strategy in keep:
        row = rows[strategy]
        evaluation = row.get("evaluation") or {}
        lines.append(
            f"- `{strategy}` top5=`{fmt(row['rank_top5'])}` "
            f"stake={evaluation.get('stake')} net={evaluation.get('net')} "
            f"best_hits={evaluation.get('best_hits')}"
        )
    return lines + [""]


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict['production_allowed']}`",
        f"- best_no_top: `{verdict['best_no_top']}`",
        f"- best_no_top_roi: `{verdict['best_no_top_roi']:+.2%}`",
        f"- positive_no_top_count: `{verdict['positive_no_top_count']}`",
        f"- near_miss_helped: `{verdict['near_miss_helped']}`",
        f"- recommendation: {verdict['recommendation']}",
        "",
    ]


def fmt(values: object) -> str:
    if not isinstance(values, list):
        return str(values)
    return " ".join(f"{int(number):02d}" for number in values)
