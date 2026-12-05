"""Report helpers for the focused anchor-center model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPORT_BASENAME = "focused_anchor_model"
COUNTS = (2, 3, 5)


def best_strategy_name(strategies: Mapping[str, Any], key: str) -> str:
    return strategy_ranking(strategies, key)[0]["name"]


def strategy_ranking(strategies: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    rows = [
        {"name": name, **result[key].get("common_window_summary", result[key]["summary"])}
        for name, result in strategies.items()
        if result[key]["summary"]["periods"]
    ]
    return sorted(rows, key=ranking_key, reverse=True)


def ranking_key(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    passes_random = float(row["avg_anchor_lift"]) > 0 and float(row["avg_band_lift"]) >= 0
    return (
        1.0 if passes_random else 0.0,
        float(row["avg_anchor_lift"]),
        float(row["avg_band_lift"]),
        float(row["recent_avg_anchor_hits"]),
    )


def build_payload(context: Any, artifacts: Any) -> dict[str, Any]:
    return {
        "component": REPORT_BASENAME,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - artifacts.started, 3),
        "architecture": architecture_notes(),
        "data_scope": data_scope(context, artifacts),
        "strategies": artifacts.strategies,
        "feature_weights": artifacts.feature_weights,
        "recommendation": recommendation(artifacts.strategies, artifacts.current_view),
        "current": artifacts.current_view,
    }


def architecture_notes() -> dict[str, str]:
    return {
        "goal": "train a per-number model to find anchor centers before ticket construction",
        "label": "positive when actual contains n-1/n/n+1",
        "focused_inputs": "daily fusion/residual/mingpan/data lines, upstream-ranker features, source-anchor tickets",
        "selector": "rank 1-80 center probabilities, spread anchors, then expand each center to n-1/n/n+1 bands",
    }


def data_scope(context: Any, artifacts: Any) -> dict[str, Any]:
    latest = [row for row in context.predict_rows if row.get("numbers")][-1]
    return {
        "latest_settled_period": str(latest.get("period") or ""),
        "latest_settled_date": latest.get("date") or "",
        "evaluation_periods": len(artifacts.rows),
        "evaluation_range": [artifacts.periods[0], artifacts.periods[-1]],
        "current_target_period": artifacts.current.period,
        "current_target_date": artifacts.current.date,
        "ml_min_train": context.config.ml_min_train,
        "train_window": context.config.train_window,
        "source_anchor_report": context.source_anchor.source,
        "latest_upstream_decision": str(context.config.latest_upstream_decision),
        "development_trained_through": context.development_trained_through,
        "lockbox_count": len(context.locked_periods),
        "lockbox_periods": list(context.locked_periods),
        "history_data_sha256": context.history_data_sha,
    }


def recommendation(strategies: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    from co_data_mingpan.anchor_pipeline.focused_anchor_model import FROZEN_CHAMPIONS

    output: dict[str, Any] = {
        "primary": "focused-anchor-center-model",
        "selection_policy": "frozen_champion",
        "selection_uses_current_report_ranking": False,
    }
    for count in COUNTS:
        key = f"top{count}"
        strategy = FROZEN_CHAMPIONS[key]
        if strategy not in strategies:
            raise ValueError(f"frozen focused-anchor champion missing: {key}={strategy}")
        output[f"best_{key}_strategy"] = strategy
        output[f"best_{key}_current"] = current["strategies"][strategy][key]
        output[f"ranking_{key}"] = strategy_ranking(strategies, key)[:8]
    return output


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{REPORT_BASENAME}.md").write_text(render_markdown(payload), encoding="utf-8")


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Focused Anchor Model", ""]
    lines.extend(scope_lines(payload))
    lines.extend(recommendation_lines(payload["recommendation"]))
    for count in COUNTS:
        lines.extend(ranking_lines(f"Top{count}", payload["recommendation"][f"ranking_top{count}"]))
    lines.extend(weight_lines(payload["feature_weights"]))
    return "\n".join(lines).rstrip() + "\n"


def scope_lines(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    return [
        "## Scope",
        "",
        f"- latest_settled: `{scope['latest_settled_period']}` `{scope['latest_settled_date']}`",
        f"- evaluation: `{scope['evaluation_range'][0]} - {scope['evaluation_range'][1]}` `{scope['evaluation_periods']}` periods",
        f"- current_target: `{scope['current_target_period']}` `{scope['current_target_date']}`",
        f"- runtime_seconds: `{payload['runtime_seconds']}`",
    ]


def recommendation_lines(recommendation_data: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Recommendation", ""]
    for count in COUNTS:
        key = f"top{count}"
        current = recommendation_data[f"best_{key}_current"]
        lines.append(
            f"- {key}: `{recommendation_data[f'best_{key}_strategy']}` anchors `{current['copy_text']}` "
            f"band `{current['band_copy_text']}`"
        )
    return lines


def ranking_lines(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["", f"## {title} Ranking", ""]
    lines.append("| rank | strategy | periods | anchor lift | band lift | avg anchor | recent | zero | last6 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"| {index} | {row['name']} | {row['periods']} | {row['avg_anchor_lift']:.3f} | "
            f"{row['avg_band_lift']:.3f} | {row['avg_anchor_hits']:.3f} | {row['recent_avg_anchor_hits']:.3f} | "
            f"{row['zero_anchor']} | `{row['last6_anchor_hits']}` |"
        )
    return lines


def weight_lines(weights: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Learned Feature Weights", ""]
    lines.append("- positive: " + ", ".join(f"`{row['feature']}={row['weight']}`" for row in weights["positive_top12"][:8]))
    lines.append("- negative: " + ", ".join(f"`{row['feature']}={row['weight']}`" for row in weights["negative_top12"][:8]))
    return lines
