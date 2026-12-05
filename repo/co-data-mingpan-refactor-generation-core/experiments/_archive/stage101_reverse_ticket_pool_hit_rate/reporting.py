"""Markdown reporting for Stage101 reverse ticket-pool hit-rate audit."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += pool_table(payload)
    lines += threshold_table(payload)
    lines += block_table(payload)
    lines += forward_lines(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    return [
        "# Stage101 - Reverse Ticket Pool Hit Rate",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- yield_model: `{payload['models']['yield_model']}`",
        f"- jackpot_model: `{payload['models']['jackpot_model']}`",
        "",
    ]


def pool_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Pool Coverage",
        "",
        "| pool | active | avg size | avg hits | random exp | lift | ge5 | ge6 | ge7 | max hits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["pool_metrics"].values():
        lines.append(
            f"| `{row['name']}` | {row['active_periods']} | {row['avg_pool_size']:.2f} | "
            f"{row['avg_hits_active']:.3f} | {row['random_expected_hits']:.3f} | "
            f"{row['hit_lift']:+.3f} | {row['ge5_active']} | {row['ge6_active']} | "
            f"{row['ge7_active']} | {row['max_hits']} |"
        )
    return lines + [""]


def threshold_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Random Threshold Audit",
        "",
        "| pool | ge5 active/random | ge6 active/random | ge7 active/random |",
        "|---|---:|---:|---:|",
    ]
    for row in payload["pool_metrics"].values():
        lines.append(
            f"| `{row['name']}` | {row['ge5_rate_active']:.2%}/{row['random_ge5_rate']:.2%} | "
            f"{row['ge6_rate_active']:.2%}/{row['random_ge6_rate']:.2%} | "
            f"{row['ge7_rate_active']:.2%}/{row['random_ge7_rate']:.2%} |"
        )
    return lines + [""]


def block_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Block Audit",
        "",
        "| pool | block | period range | active | avg size | avg hits | ge5 | ge6 | ge7 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in payload["block_audit"].items():
        for row in rows:
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['active_periods']} | {row['avg_pool_size']:.2f} | "
                f"{row['avg_hits_active']:.3f} | {row['ge5_active']} | "
                f"{row['ge6_active']} | {row['ge7_active']} |"
            )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Pools", ""]
    for name, row in payload["forward_pools"].items():
        numbers = " ".join(f"{number:02d}" for number in row["numbers"])
        lines.append(f"- `{name}` size={row['size']}: `{numbers}`")
    return lines + [""]


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- best_pool: `{verdict['best_pool']}`",
        f"- best_lift: `{verdict['best_lift']:+.3f}`",
        f"- reverse_pool_helped: `{verdict['reverse_pool_helped']}`",
        f"- recommendation: {verdict['recommendation']}",
        "",
    ]
