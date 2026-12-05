"""Compare Stage35b oracle metrics across backbone reruns."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json

DEFAULT_BASELINE = (
    ROOT
    / "reports"
    / "experiments"
    / "v47_stage35_downstream_xuan5_20260518"
    / "stage35b_downstream_xuan5_report.json"
)
DEFAULT_CANDIDATE = (
    ROOT
    / "reports"
    / "experiments"
    / "v56_stage35b_on_gpt_data_20260520"
    / "stage35b_downstream_xuan5_report.json"
)
METRICS = (
    "hits20_avg",
    "oracle_max_hits_avg",
    "any_hit4_count",
    "any_hit5_count",
    "uniform_p_hit4plus_avg",
    "uniform_p_hit5_avg",
)


@dataclass(frozen=True)
class CompareConfig:
    baseline: Path
    candidate: Path
    output: Path | None
    baseline_label: str
    candidate_label: str


def run(config: CompareConfig) -> dict[str, Any]:
    baseline = load_report(config.baseline)
    candidate = load_report(config.candidate)
    rows = [metric_row(metric, baseline, candidate) for metric in METRICS]
    payload = {
        "stage": "stage35b_backbone_compare",
        "config": {
            "baseline": str(config.baseline),
            "candidate": str(config.candidate),
            "baseline_label": config.baseline_label,
            "candidate_label": config.candidate_label,
        },
        "baseline_event_count": baseline["event_count"],
        "candidate_event_count": candidate["event_count"],
        "rows": rows,
        "verdict": verdict(rows),
    }
    write_outputs(payload, config)
    return payload


def load_report(path: Path) -> Mapping[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Stage35b report must be a mapping: {path}")
    if "summary" not in payload:
        raise KeyError(f"Stage35b report missing summary: {path}")
    return payload


def metric_row(metric: str, baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    base_delta = float(baseline["summary"]["delta"][metric])
    candidate_delta = float(candidate["summary"]["delta"][metric])
    return {
        "metric": metric,
        "baseline_base": baseline["summary"]["base"][metric],
        "baseline_augmented": baseline["summary"]["augmented"][metric],
        "baseline_delta": base_delta,
        "candidate_base": candidate["summary"]["base"][metric],
        "candidate_augmented": candidate["summary"]["augmented"][metric],
        "candidate_delta": candidate_delta,
        "delta_vs_baseline_delta": round(candidate_delta - base_delta, 8),
    }


def verdict(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    beat_count = sum(float(row["delta_vs_baseline_delta"]) >= 0.0 for row in rows)
    strict_count = sum(float(row["delta_vs_baseline_delta"]) > 0.0 for row in rows)
    return {
        "candidate_delta_beats_or_ties_baseline_count": beat_count,
        "candidate_delta_strictly_beats_baseline_count": strict_count,
        "candidate_dominates_delta_table": bool(beat_count == len(rows) and strict_count > 0),
    }


def write_outputs(payload: Mapping[str, Any], config: CompareConfig) -> None:
    text = markdown(payload)
    print(text)
    if config.output is None:
        return
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(text, encoding="utf-8")
    json_path = config.output.with_suffix(".json")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# Stage35b Backbone Compare",
        "",
        f"baseline: `{cfg['baseline_label']}`",
        f"candidate: `{cfg['candidate_label']}`",
        f"candidate_dominates_delta_table: `{payload['verdict']['candidate_dominates_delta_table']}`",
        "",
        "| metric | baseline base | baseline augmented | baseline delta | candidate base | candidate augmented | candidate delta | candidate - baseline delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['metric']} | {row['baseline_base']} | {row['baseline_augmented']} | "
            f"{row['baseline_delta']} | {row['candidate_base']} | {row['candidate_augmented']} | "
            f"{row['candidate_delta']} | {row['delta_vs_baseline_delta']} |"
        )
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> CompareConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--baseline-label", default="e4_hybrid_w055")
    parser.add_argument("--candidate-label", default="gpt_data")
    ns = parser.parse_args(argv)
    return CompareConfig(
        baseline=ns.baseline,
        candidate=ns.candidate,
        output=ns.output,
        baseline_label=str(ns.baseline_label),
        candidate_label=str(ns.candidate_label),
    )


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
