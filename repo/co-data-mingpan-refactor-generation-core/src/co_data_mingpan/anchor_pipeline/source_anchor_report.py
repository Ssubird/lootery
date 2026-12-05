"""Report builders for the source-anchor pipeline."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def build_payload(
    *,
    report_basename: str,
    variants: Sequence[str],
    profile_weights: Mapping[str, Any],
    config: Any,
    versions: Sequence[Any],
    targets: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    current: Mapping[str, Any],
    started: float,
    pipeline_fingerprint: str,
    version_fingerprints: Mapping[str, str],
    target_history_fingerprints: Mapping[str, str],
    research_scope: Mapping[str, Any],
    cache_schema: str,
) -> dict[str, Any]:
    return {
        "component": report_basename,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - started, 3),
        "architecture": architecture_payload(variants, profile_weights),
        "config": config_payload(config),
        "data_scope": {
            **scope(config, versions, targets),
            "cache_schema": cache_schema,
            "pipeline_fingerprint": pipeline_fingerprint,
            "version_fingerprints": dict(version_fingerprints),
            "target_history_fingerprints": dict(target_history_fingerprints),
            **dict(research_scope),
        },
        "summary": summary(rows, variants),
        "current": current,
        "rows": list(rows),
    }


def architecture_payload(variants: Sequence[str], profile_weights: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "variants": list(variants),
        "root_change": (
            "Root variants rerank base events, residual-memory rankings, policy tickets/outcomes, "
            "and synthetic forward inputs with prior-only anchor factors."
        ),
        "anchor_definition": "A center number succeeds when n-1, n, or n+1 appears in the actual draw.",
        "profile_weights": profile_weights,
    }


def config_payload(config: Any) -> dict[str, Any]:
    return {
        "target_count": config.target_count,
        "lag_periods": list(config.lag_periods),
        "topk_size": config.topk_size,
        "max_main": config.max_main,
        "max_exploration": config.max_exploration,
        "max_shared_numbers": config.max_shared_numbers,
        "classifier_seed": config.classifier_seed,
        "max_pairs_per_period": config.max_pairs_per_period,
        "reuse_published": config.reuse_published,
    }


def scope(config: Any, versions: Sequence[Any], targets: Sequence[str]) -> dict[str, Any]:
    return {
        "targets": list(targets),
        "lag_periods": list(config.lag_periods),
        "max_pairs_per_period": config.max_pairs_per_period,
        "available_base_versions": len(versions),
        "base_cutoff_min": versions[0].cutoff,
        "base_cutoff_max": versions[-1].cutoff,
    }


def summary(rows: Sequence[Mapping[str, Any]], variants: Sequence[str]) -> dict[str, Any]:
    grouped = {variant: [row for row in rows if row["variant"] == variant] for variant in variants}
    result = {variant: objective_summary(grouped[variant]) for variant in variants}
    result["winner"] = max(variants, key=lambda name: result[name]["best_anchor_avg"])
    result["delta_root_blend_minus_anchor_source"] = deltas(result["root_anchor_blend"], result["anchor_source"])
    result["delta_root_blend_minus_upstream_rows"] = deltas(result["root_anchor_blend"], result["upstream_anchor_rows"])
    return result


def objective_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "main1_anchor_avg": avg(rows, "main1_anchor_hits"),
        "best_anchor_avg": avg(rows, "best_anchor_hits"),
        "avg_anchor_ticket_avg": avg(rows, "avg_anchor_hits"),
        "main1_band_avg": avg(rows, "main1_band_hits"),
        "best_band_avg": avg(rows, "best_band_hits"),
        "main1_direct_avg": avg(rows, "main1_direct_hits"),
        "best_direct_avg": avg(rows, "best_direct_hits"),
        "band_union_avg": avg(rows, "band_union_hits"),
        "band_union_expected_avg": avg(rows, "band_union_expected"),
        "band_union_lift": safe_ratio(avg(rows, "band_union_hits"), avg(rows, "band_union_expected")),
        "last6_best_anchor": [int(row["best_anchor_hits"]) for row in rows[-6:]],
    }


def deltas(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, float]:
    keys = ("main1_anchor_avg", "best_anchor_avg", "avg_anchor_ticket_avg", "band_union_lift")
    return {key: round(float(left[key]) - float(right[key]), 6) for key in keys}


def write_outputs(output_dir: Path, report_basename: str, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{report_basename}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{report_basename}.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    variants = tuple((payload.get("architecture") or {}).get("variants") or [])
    lines = ["# Source Anchor Pipeline", ""]
    lines.extend(scope_lines(payload))
    lines.extend(summary_lines(payload["summary"], variants))
    lines.extend(current_lines(payload["current"], variants))
    return "\n".join(lines).rstrip() + "\n"


def scope_lines(payload: Mapping[str, Any]) -> list[str]:
    data = payload["data_scope"]
    return [
        "## Scope",
        "",
        f"- targets: `{', '.join(data['targets'])}`",
        f"- lags: `{data['lag_periods']}`",
        f"- max_pairs_per_period: `{data['max_pairs_per_period']}`",
        f"- runtime_seconds: `{payload['runtime_seconds']}`",
    ]


def summary_lines(data: Mapping[str, Any], variants: Sequence[str]) -> list[str]:
    lines = ["", "## Summary", ""]
    lines.append("| variant | n | main1 anchor | best anchor | avg anchor | band union | lift | main1 direct | last6 best |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for variant in variants:
        row = data[variant]
        lines.append(summary_table_row(variant, row))
    lines.append(f"- winner: `{data['winner']}`")
    lines.append(f"- delta_root_blend_minus_anchor_source: `{data['delta_root_blend_minus_anchor_source']}`")
    lines.append(f"- delta_root_blend_minus_upstream_rows: `{data['delta_root_blend_minus_upstream_rows']}`")
    return lines


def summary_table_row(variant: str, row: Mapping[str, Any]) -> str:
    return (
        f"| {variant} | {row['n']} | {row['main1_anchor_avg']:.3f} | {row['best_anchor_avg']:.3f} | "
        f"{row['avg_anchor_ticket_avg']:.3f} | {row['band_union_avg']:.3f} | {row['band_union_lift']:.3f} | "
        f"{row['main1_direct_avg']:.3f} | `{row['last6_best_anchor']}` |"
    )


def current_lines(current: Mapping[str, Any], variants: Sequence[str]) -> list[str]:
    target = current["target"]
    stamp = current["base_stamp"]
    cutoff = current["base_cutoff"]
    lines = ["", "## Current", "", f"- target: `{target}` base `{stamp}` cutoff `{cutoff}`"]
    for variant in variants:
        row = current[variant]
        lines.append(f"- {variant}: main1 `{row['main1_copy']}` band `{row['main1_band_copy']}` main `{row['main_tickets_copy']}`")
    return lines


def avg(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 6) if rows else 0.0


def safe_ratio(left: float, right: float) -> float:
    return round(left / right, 6) if right else 0.0
