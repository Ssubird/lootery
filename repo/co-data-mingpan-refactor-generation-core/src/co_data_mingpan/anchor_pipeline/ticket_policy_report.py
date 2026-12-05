"""JSON and Markdown rendering for ticket-policy evidence artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

REPORT_BASENAME = "shadow_evidence_report"


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{REPORT_BASENAME}.json"
    markdown_path = output_dir / f"{REPORT_BASENAME}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    current = payload["current"]
    summary_data = payload["summary"]
    evidence = payload.get("evidence") or {}
    flow = current["user_flow"]
    flow_summary = summary_data["user_flow"]
    lines = [
        "# Ticket Policy Shadow Evidence",
        "",
        f"- target: `{current['period']}`",
        f"- evidence_status: `{payload.get('evidence_status')}`",
        f"- matched_null: `{evidence.get('null_id')}`",
        f"- forward: `{evidence.get('forward_periods_completed', 0)}/{evidence.get('forward_periods_required', 120)}`",
        f"- seed6: `{flow['seed_copy_text']}`",
        f"- transformed6: `{flow['transformed_copy_text']}`",
        f"- retained / dropped / supplement: `{flow['retained_seed']} / {flow['dropped_seed']} / {flow['kill_supplement']}`",
        f"- avg seed / transformed: `{flow_summary['avg_seed_hits']} / {flow_summary['avg_transformed_hits']}`",
        f"- transformed ge3/ge4/ge5: `{flow_summary['ge3_transformed']}/{flow_summary['ge4_transformed']}/{flow_summary['ge5_transformed']}`",
    ]
    return "\n".join(lines) + "\n"
