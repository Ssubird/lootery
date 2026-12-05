"""Residual report writer."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.fusion.residual_attention import build_residual_report
from co_data_mingpan.sources.source_set import SourceSet


def write_residual_report(config: AppConfig, sources: SourceSet) -> dict[str, str]:
    report = build_residual_report(config, sources)
    out_dir = config.paths.reports_dir / "fusion_meta_experiment"
    json_path = out_dir / "keno8_residual_attention_model.json"
    md_path = out_dir / "keno8_residual_attention_model.md"
    write_json(json_path, report)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}


def format_markdown(report: Mapping[str, Any]) -> str:
    current = report["current"]
    lines = [
        "# Keno8 Residual Attention",
        "",
        f"- source: {report['source']}",
        f"- pool12: {nums(current['pool12'])}",
        f"- metric: {report['metric']}",
        f"- feature_matrix: {report.get('feature_matrix', {})}",
        f"- codex_source_backtest: {report['codex_source_backtest']}",
        "",
    ]
    return "\n".join(lines)


def nums(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)
