"""Markdown reporting for Stage89 deep strategy split."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage89 - Deep Strategy Split",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{payload['data_scope']['eval_first_period']}` to `{payload['data_scope']['eval_last_period']}`",
        f"- actions: `{payload['config']['action_count']}`",
        f"- feature_dim: `{payload['config']['feature_dim']}`",
        "",
        "## Selectors",
        "",
        "| selector | bet periods | stake | net | ROI | no-large-top ROI | max DD | best share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["selectors"].values():
        lines.append(
            f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | {row['no_large_top_roi']:+.2%} | "
            f"{row['max_drawdown']:.0f} | {row['best_win_share']:.2%} |"
        )
    lines.extend(["", "## Baselines", ""])
    for name, row in payload["baselines"].items():
        lines.append(f"- `{name}` ROI {row['roi']:+.2%}, no-large-top {row['no_large_top_roi']:+.2%}, net {row['total_net']:+.0f}")
    lines.extend(["", "## Null Compare", ""])
    for name, row in payload["random_null"].items():
        lines.append(
            f"- `{name}` p_random_no_top_ge={row['p_random_no_top_ge_selector']:.4f}, "
            f"p_random_net_ge={row['p_random_net_ge_selector']:.4f}"
        )
    lines.extend(["", "## Forward Shadow", ""])
    for name, row in payload["forward_shadow"]["selectors"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return "\n".join(lines).rstrip() + "\n"
