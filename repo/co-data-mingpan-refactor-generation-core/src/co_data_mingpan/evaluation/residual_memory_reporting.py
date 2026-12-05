"""Human-readable reporting for residual-memory generation."""

from __future__ import annotations

from typing import Any, Mapping

LEADERBOARD_ROWS = 10


def markdown(payload: Mapping[str, Any]) -> str:
    config = payload["config"]
    summary = payload["summary"]
    walk = summary["walk_forward"]
    lines = [
        "# Residual Candidate Augmentation",
        "",
        f"event_count: `{summary['event_count']}`",
        f"sweep_size: `{summary['sweep_size']}`",
        "",
        "## Forward evidence (nested walk-forward)",
        "",
        "Every scored period ran under a config re-selected from earlier events only.",
        "These are the only numbers in this report that may be cited as evidence.",
        "",
        f"- scored_periods: `{walk['scored_periods']}` (warmup `{walk['warmup_periods']}` excluded)",
        f"- reselect_every: `{walk['reselect_every']}` · selections: `{walk['selections']}`"
        f" · configs_per_selection: `{walk['configs_per_selection']}`",
        "",
        "| prefix | base avg | aug avg | delta avg | delta ge4 | delta ge5 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(_prefix_rows(config, walk))
    lines.extend(_selection_rows(summary))
    lines.extend(_in_sample_rows(summary))
    return "\n".join(lines).rstrip() + "\n"


def _prefix_rows(config: Mapping[str, Any], scored: Mapping[str, Any]) -> list[str]:
    rows = []
    for cut in config["prefix_cuts"]:
        label = str(int(cut))
        base = scored["base_prefix"][label]
        augmented = scored["augmented_prefix"][label]
        delta = scored["delta"][label]
        rows.append(
            f"| {label} | {base['avg']} | {augmented['avg']} | "
            f"{delta['avg']} | {delta['ge4']} | {delta['ge5']} |"
        )
    return rows


def _selection_rows(summary: Mapping[str, Any]) -> list[str]:
    rows = [
        "",
        "## Config path",
        "",
        "| effective from | selected from events | protected | decay | add | suppress | hit |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary["selection_path"]:
        config = item["config"]
        rows.append(
            f"| {item['effective_from_period']} | {item['selected_from_events']} | "
            f"{config['protected_depth']} | {config['decay']} | {config['add_weight']} | "
            f"{config['suppress_weight']} | {config['hit_weight']} |"
        )
    return rows


def _in_sample_rows(summary: Mapping[str, Any]) -> list[str]:
    rows = [
        "",
        "## In-sample sweep (NOT evidence)",
        "",
        summary["in_sample_caveat"],
        "",
        f"gate_passes: `{summary['gate_pass_count']}` of `{summary['sweep_size']}`",
        "",
        "| protected | decay | add | suppress | hit | delta prefix20 | delta prefix12 | gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary["in_sample_leaderboard"][:LEADERBOARD_ROWS]:
        config = item["config"]
        gate = "pass" if item["gate"]["passes"] else "fail"
        rows.append(
            f"| {config['protected_depth']} | {config['decay']} | {config['add_weight']} | "
            f"{config['suppress_weight']} | {config['hit_weight']} | "
            f"{item['delta']['20']['avg']} | {item['delta']['12']['avg']} | {gate} |"
        )
    return rows
