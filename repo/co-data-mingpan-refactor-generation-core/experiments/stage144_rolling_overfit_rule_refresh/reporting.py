"""Markdown reporting for Stage144."""

from __future__ import annotations

from typing import Mapping


def build_summary(payload: Mapping[str, object]) -> str:
    outputs = payload["outputs"]
    lines = [
        "# Stage144 - Rolling Overfit Rule Refresh",
        "",
        f"Latest settled: {payload['latest_settled']['period']} -> target {payload['target']['period']}",
        f"Generated: {payload['generated_at']}",
        "",
        "## Output",
        "",
        f"- pool12: `{fmt(outputs['pool12'])}`",
        f"- direct6: `{fmt(outputs['direct6'])}`",
        "",
        "## Top Rules",
        "",
        "| # | rule | ge5 | ge4 | avg hits | avg size | lift |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["top_rules"][:10]:
        metric = row["metrics"]
        lines.append(
            f"| {row['rank']} | {row['label']} | {metric['ge5']} | {metric['ge4']} | "
            f"{metric['avg_hits']:.2f} | {metric['avg_size']:.1f} | {metric['lift']:.2f} |"
        )
    lines.extend(["", "## Cover Tickets", ""])
    for name, tickets in outputs["cover"].items():
        lines.append(f"- {name}:")
        lines.extend(f"  - `{fmt(ticket)}`" for ticket in tickets)
    lines.append("")
    return "\n".join(lines)


def fmt(numbers: list[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)
