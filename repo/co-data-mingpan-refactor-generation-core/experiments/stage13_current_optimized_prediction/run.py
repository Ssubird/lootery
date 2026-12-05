"""Consolidate the current optimized LotteryGPT line."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.models.dataset import row_numbers, settled_rows

DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v22_current_optimized_20260516"
DEFAULT_SOURCE_GATE_REPORT = ROOT / "reports" / "experiments" / "v19_source_gate_20260516" / "source_gate_report.json"
DEFAULT_LEARNED_GATE_REPORT = (
    ROOT / "reports" / "experiments" / "v20_learned_source_gate_20260516" / "stage12_learned_source_gate_report.json"
)
DEFAULT_ROI_REPORT = ROOT / "reports" / "experiments" / "v16_roi_risk_20260516" / "stage10_roi_risk_report.json"
PRIMARY_LINE = "gpt_data"
STABLE_COMPANION = "gpt_data_residual"
PRECISION_COMPANION = "source_gate"
FAILED_LINE = "learned_source_gate"
CUTS = (5, 8, 12, 20)
WINDOWS = ("last60", "last120", "last240")
DISPLAY_LINES = (PRIMARY_LINE, STABLE_COMPANION, PRECISION_COMPANION)


@dataclass(frozen=True)
class ConsolidationConfig:
    config_path: str
    source_gate_report: Path
    learned_gate_report: Path
    roi_report: Path
    output_dir: Path


def top_cuts(ranking: Sequence[int], cuts: Sequence[int] = CUTS) -> dict[str, list[int]]:
    return {f"top{cut}": [int(number) for number in ranking[:cut]] for cut in cuts}


def load_mapping(path: Path) -> Mapping[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def target_context(config_path: str) -> dict[str, Any]:
    app_config = load_config(config_path)
    predict_rows = read_json(app_config.paths.predict_data)
    raw_rows = read_json(app_config.paths.raw_history)
    if not isinstance(predict_rows, list):
        raise TypeError("predict_data must be a list")
    if not isinstance(raw_rows, list):
        raise TypeError("raw_history must be a list")
    settled = settled_rows(predict_rows)
    target = predict_rows[-1]
    latest = settled[-1]
    return {
        "target_period": str(target.get("period")),
        "target_date": str(target.get("date", "")),
        "predict_row_count": len(predict_rows),
        "settled_count": len(settled),
        "raw_history_count": len(settled_rows(raw_rows)),
        "latest_settled_period": str(latest.get("period")),
        "latest_settled_date": str(latest.get("date", "")),
        "latest_settled_numbers": list(row_numbers(latest)),
    }


def prediction_lines(source_gate_report: Mapping[str, Any]) -> dict[str, Any]:
    current = source_gate_report.get("current_prediction")
    if not isinstance(current, Mapping):
        raise TypeError("source gate report missing current_prediction")
    return {
        "primary": prediction_payload(current, PRIMARY_LINE, "best breadth line"),
        "stable_companion": prediction_payload(current, STABLE_COMPANION, "near-tie stable companion"),
        "precision_companion": prediction_payload(current, PRECISION_COMPANION, "front precision companion"),
        "source_gate_weights": current.get("source_gate_weights", {}),
    }


def prediction_payload(current: Mapping[str, Any], key: str, role: str) -> dict[str, Any]:
    ranking = current.get(key)
    if not isinstance(ranking, (list, tuple)):
        raise TypeError(f"current prediction missing ranking: {key}")
    return {"key": key, "role": role, "ranking": [int(number) for number in ranking], "cuts": top_cuts(ranking)}


def window_metric_table(report: Mapping[str, Any], lines: Sequence[str] = DISPLAY_LINES) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for window in WINDOWS:
        summary = (((report.get("reports") or {}).get(window) or {}).get("summary") or {})
        if not isinstance(summary, Mapping):
            raise TypeError(f"missing summary window: {window}")
        result[window] = {line: metric_payload(summary, line) for line in lines}
    return result


def metric_payload(summary: Mapping[str, Any], line: str) -> dict[str, float]:
    row = summary.get(line)
    if not isinstance(row, Mapping):
        raise TypeError(f"missing metrics for line: {line}")
    result = {}
    for cut in CUTS:
        key = f"top{cut}"
        metric = row.get(key)
        if not isinstance(metric, Mapping):
            raise TypeError(f"missing metric block: {line}.{key}")
        if "avg" not in metric:
            raise KeyError(f"missing metric avg: {line}.{key}")
        result[key] = float(metric["avg"])
    return result


def roi_table(report: Mapping[str, Any]) -> dict[str, Any]:
    strategies = report.get("strategies")
    if not isinstance(strategies, Mapping):
        raise TypeError("ROI report missing strategies")
    selected = ("gpt_data", "t5_set_head_source", "front5_gpt_then_table", "adaptive_recent60_composite")
    return {name: roi_payload(strategies, name) for name in selected}


def roi_payload(strategies: Mapping[str, Any], name: str) -> dict[str, Any]:
    row = strategies.get(name)
    if not isinstance(row, Mapping):
        raise TypeError(f"missing ROI strategy: {name}")
    singles = row.get("singles")
    ranking = row.get("ranking_hits")
    if not isinstance(singles, Mapping) or not isinstance(ranking, Mapping):
        raise TypeError(f"invalid ROI strategy payload: {name}")
    top20 = ranking.get("top20")
    if not isinstance(top20, Mapping):
        raise TypeError(f"missing top20 ROI ranking block: {name}")
    return {
        "top20_avg": required_float(top20, "avg", name),
        "singles_roi": required_float(singles, "roi", name),
        "singles_net_profit": required_float(singles, "net_profit", name),
        "positive_periods": required_int(singles, "positive_periods", name),
        "max_drawdown": required_float(singles, "max_drawdown", name),
        "top3_gross_share": required_float(singles, "top3_gross_share", name),
    }


def required_float(row: Mapping[str, Any], key: str, context: str) -> float:
    if key not in row:
        raise KeyError(f"missing field {context}.{key}")
    return float(row[key])


def required_int(row: Mapping[str, Any], key: str, context: str) -> int:
    if key not in row:
        raise KeyError(f"missing field {context}.{key}")
    return int(row[key])


def rejected_line_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    summary = (((report.get("reports") or {}).get("last240") or {}).get("summary") or {})
    if not isinstance(summary, Mapping):
        raise TypeError("learned gate report missing last240 summary")
    return {
        "line": FAILED_LINE,
        "verdict": "rejected",
        "reason": "learned gate underperformed gpt_data across top5/top12/top20 on last240",
        "last240": metric_payload(summary, FAILED_LINE),
    }


def research_status() -> list[dict[str, str]]:
    return [
        {"direction": "retrieval_memory_tokens", "status": "implemented", "verdict": "useful"},
        {"direction": "structural_feature_tokens", "status": "implemented", "verdict": "useful"},
        {"direction": "draw_patch_encoder", "status": "implemented", "verdict": "not promoted"},
        {"direction": "per_number_covariates", "status": "implemented", "verdict": "not promoted"},
        {"direction": "token_level_moe_router", "status": "implemented", "verdict": "diagnostic only"},
        {"direction": "in_context_table_predictor", "status": "implemented", "verdict": "companion only"},
    ]


def build_payload(config: ConsolidationConfig) -> dict[str, Any]:
    source_gate = load_mapping(config.source_gate_report)
    learned_gate = load_mapping(config.learned_gate_report)
    roi = load_mapping(config.roi_report)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": report_config(config),
        "target": target_context(config.config_path),
        "verdict": {
            "primary_line": PRIMARY_LINE,
            "stable_companion": STABLE_COMPANION,
            "precision_companion": PRECISION_COMPANION,
            "production_daily_changed": False,
        },
        "current_prediction": prediction_lines(source_gate),
        "window_metrics": window_metric_table(source_gate),
        "roi_risk": roi_table(roi),
        "rejected_lines": [rejected_line_summary(learned_gate)],
        "research_status": research_status(),
        "source_reports": source_reports(config),
    }


def report_config(config: ConsolidationConfig) -> dict[str, str]:
    return {
        "config": config.config_path,
        "source_gate_report": str(config.source_gate_report),
        "learned_gate_report": str(config.learned_gate_report),
        "roi_report": str(config.roi_report),
        "output_dir": str(config.output_dir),
    }


def source_reports(config: ConsolidationConfig) -> dict[str, str]:
    return {
        "source_gate": str(config.source_gate_report),
        "learned_source_gate": str(config.learned_gate_report),
        "roi_risk": str(config.roi_report),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "current_optimized_prediction.json"
    md_path = output_dir / "current_optimized_prediction.md"
    write_json(json_path, dict(payload))
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}


def markdown_report(payload: Mapping[str, Any]) -> str:
    target = payload["target"]
    verdict = payload["verdict"]
    lines = [
        "# Current Optimized LotteryGPT Line",
        "",
        f"- target: {target['target_period']} / {target['target_date']}",
        f"- latest settled: {target['latest_settled_period']} / {target['latest_settled_date']}",
        f"- primary: {verdict['primary_line']}",
        f"- stable companion: {verdict['stable_companion']}",
        f"- precision companion: {verdict['precision_companion']}",
        "",
        "## Current Prediction",
        "",
    ]
    lines.extend(prediction_markdown(payload["current_prediction"]))
    lines.extend(["", "## Window Metrics", ""])
    lines.extend(metric_markdown(payload["window_metrics"]))
    lines.extend(["", "## ROI Risk", ""])
    lines.extend(roi_markdown(payload["roi_risk"]))
    lines.extend(["", "## Rejected", ""])
    lines.extend(rejected_markdown(payload["rejected_lines"]))
    lines.extend(["", "## Research Status", ""])
    lines.extend(status_markdown(payload["research_status"]))
    return "\n".join(lines).rstrip() + "\n"


def prediction_markdown(prediction: Mapping[str, Any]) -> list[str]:
    rows = ["| role | key | top5 | top12 | top20 |", "|---|---|---|---|---|"]
    for key in ("primary", "stable_companion", "precision_companion"):
        row = prediction[key]
        cuts = row["cuts"]
        rows.append(f"| {key} | {row['key']} | {nums(cuts['top5'])} | {nums(cuts['top12'])} | {nums(cuts['top20'])} |")
    return rows


def metric_markdown(metrics: Mapping[str, Any]) -> list[str]:
    rows = ["| window | line | top5 | top8 | top12 | top20 |", "|---|---|---:|---:|---:|---:|"]
    for window in WINDOWS:
        for line in DISPLAY_LINES:
            row = metrics[window][line]
            rows.append(f"| {window} | {line} | {row['top5']} | {row['top8']} | {row['top12']} | {row['top20']} |")
    return rows


def roi_markdown(roi: Mapping[str, Any]) -> list[str]:
    rows = ["| strategy | top20 | singles ROI | net | positive | max DD | top3 gross share |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in roi.items():
        rows.append(
            f"| {name} | {row['top20_avg']} | {row['singles_roi']} | {row['singles_net_profit']} | "
            f"{row['positive_periods']} | {row['max_drawdown']} | {row['top3_gross_share']} |"
        )
    return rows


def rejected_markdown(rejected: Sequence[Mapping[str, Any]]) -> list[str]:
    rows = ["| line | verdict | top5 | top12 | top20 | reason |", "|---|---|---:|---:|---:|---|"]
    for row in rejected:
        metrics = row["last240"]
        rows.append(f"| {row['line']} | {row['verdict']} | {metrics['top5']} | {metrics['top12']} | {metrics['top20']} | {row['reason']} |")
    return rows


def status_markdown(status: Sequence[Mapping[str, str]]) -> list[str]:
    rows = ["| direction | status | verdict |", "|---|---|---|"]
    for row in status:
        rows.append(f"| {row['direction']} | {row['status']} | {row['verdict']} |")
    return rows


def nums(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def run(config: ConsolidationConfig) -> dict[str, Any]:
    payload = build_payload(config)
    outputs = write_outputs(payload, config.output_dir)
    return {**payload, "outputs": outputs}


def parse_args(argv: list[str] | None = None) -> ConsolidationConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--source-gate-report", type=Path, default=DEFAULT_SOURCE_GATE_REPORT)
    parser.add_argument("--learned-gate-report", type=Path, default=DEFAULT_LEARNED_GATE_REPORT)
    parser.add_argument("--roi-report", type=Path, default=DEFAULT_ROI_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return ConsolidationConfig(
        config_path=args.config,
        source_gate_report=args.source_gate_report,
        learned_gate_report=args.learned_gate_report,
        roi_report=args.roi_report,
        output_dir=args.output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
