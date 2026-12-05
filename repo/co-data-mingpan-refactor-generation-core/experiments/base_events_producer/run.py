"""Emit base candidate events as validation-report JSON."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG  # noqa: E402
from co_data_mingpan.constants import KENO8_DRAW_SIZE, KENO8_NUMBERS  # noqa: E402
from co_data_mingpan.data.json_io import write_json  # noqa: E402
from co_data_mingpan.evaluation.ranking_cache import write_ranking_candidate_cache  # noqa: E402
from co_data_mingpan.evaluation.walk_forward import RankingEvent  # noqa: E402

LEGACY_SOURCE_GATE_PATH = ROOT / "experiments" / "stage11_source_gate" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v54_gpt_data_base_events_20260520"
DEFAULT_CANDIDATE = "gpt_data"
DEFAULT_CANDIDATE_MODE = "fast_gpt_sources"
DEFAULT_FULL_RANKING_MODE = "pad_natural"
DEFAULT_VALIDATION_TAIL_LIMIT = 240
CANDIDATE_CACHE_FILENAME = "ranking_candidate_cache.json"
MIN_EVENT_COUNT = 200
PREFIX_CUTS = (5, 8, 12, 20)
FULL_RANKING_MODES = ("pad_natural", "pad_random", "fail_if_short")
EMIT_CANDIDATES = ("gpt_set", "gpt_data", "gpt_data_residual", "gpt_all_four", "table_source", "source_gate")


@dataclass(frozen=True)
class EmitConfig:
    config_path: str
    candidate: str
    candidate_mode: str
    output_dir: Path
    full_ranking_mode: str
    validation_tail_limit: int
    include_table_source: bool = True


def load_source_gate():
    spec = importlib.util.spec_from_file_location("legacy_source_gate_for_emit", LEGACY_SOURCE_GATE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load source gate from {LEGACY_SOURCE_GATE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["legacy_source_gate_for_emit"] = module
    spec.loader.exec_module(module)
    return module


def require_project_environment(root: Path = ROOT) -> None:
    expected_prefix = (root / ".venv").resolve()
    actual_prefix = Path(sys.prefix).resolve()
    if actual_prefix != expected_prefix:
        raise RuntimeError(
            f"base-events producer must run in {expected_prefix}; "
            "run scripts/setup_project_env.ps1 first and use .venv/Scripts/python.exe"
        )


def run(config: EmitConfig) -> dict[str, Any]:
    source_gate = load_source_gate()
    source_gate_config = build_source_gate_config(source_gate, config)
    include_table = config.candidate in {"table_source", "source_gate"}
    bundle = source_gate.build_candidates(
        source_gate_config,
        include_table=include_table and config.include_table_source,
    )
    write_ranking_candidate_cache(
        config.output_dir / CANDIDATE_CACHE_FILENAME,
        bundle.events_by_name,
        bundle.current_by_name,
        {"candidate_mode": config.candidate_mode, "validation_tail_limit": config.validation_tail_limit},
    )
    events = candidate_events(source_gate, bundle, source_gate_config, candidate=config.candidate)
    payload = build_payload(events, config)
    write_outputs(payload, config)
    return payload


def build_source_gate_config(source_gate: Any, config: EmitConfig) -> Any:
    return source_gate.parse_args(
        [
            "--config",
            config.config_path,
            "--output",
            str(config.output_dir / "_source_gate_cache" / "source_gate_report.json"),
            "--validation-tail-limit",
            str(config.validation_tail_limit),
        ]
    )


def candidate_events(
    source_gate: Any,
    bundle: Any,
    source_gate_config: Any,
    *,
    candidate: str,
) -> tuple[RankingEvent, ...]:
    if candidate == "source_gate":
        gate_rows, _diagnostics = source_gate.gate_events(bundle, source_gate_config)
        return tuple(gate_rows)
    events_by_name = getattr(bundle, "events_by_name")
    if candidate not in events_by_name:
        raise ValueError(f"candidate {candidate!r} not produced by source gate; available={sorted(events_by_name)}")
    return tuple(events_by_name[candidate])


def build_payload(events: Sequence[RankingEvent], config: EmitConfig) -> dict[str, Any]:
    sorted_events = tuple(sorted(events, key=lambda event: int(event.period)))
    if len(sorted_events) < MIN_EVENT_COUNT:
        raise ValueError(f"base-events producer needs at least {MIN_EVENT_COUNT} events, got {len(sorted_events)}")
    recent_examples = [event_payload(event, config) for event in sorted_events]
    summary = top20_summary(recent_examples)
    prefix_summary = {str(cut): prefix_hit_summary(recent_examples, cut) for cut in PREFIX_CUTS}
    return {
        "component": "base_events",
        "config": {
            "candidate": config.candidate,
            "config_path": config.config_path,
            "candidate_mode": config.candidate_mode,
            "full_ranking_mode": config.full_ranking_mode,
            "validation_tail_limit": config.validation_tail_limit,
            "min_ranking_length": len(KENO8_NUMBERS),
            "audit_padding_mode": config.full_ranking_mode,
        },
        "split": {"candidate": config.candidate, "event_count": len(recent_examples)},
        "summary": summary,
        "prefix_summary": prefix_summary,
        "recent_examples": recent_examples,
    }


def event_payload(event: RankingEvent, config: EmitConfig) -> dict[str, Any]:
    ranking = full_ranking(
        event.ranked,
        config.full_ranking_mode,
        event.period,
        candidate=config.candidate,
    )
    actual = sorted(int(number) for number in event.actual)
    if len(actual) != KENO8_DRAW_SIZE:
        raise ValueError(f"event {event.period} actual_numbers length must be {KENO8_DRAW_SIZE}, got {len(actual)}")
    prefix_hits = {str(cut): hit_count(ranking[:cut], actual) for cut in PREFIX_CUTS}
    return {
        "period": str(event.period),
        "generated_order": list(ranking),
        "actual_numbers": actual,
        "decode": config.candidate,
        "hits": prefix_hits["20"],
        "prefix_hits": prefix_hits,
    }


def full_ranking(
    values: Sequence[int],
    mode: str,
    period: str,
    *,
    candidate: str,
) -> tuple[int, ...]:
    prefix = unique_valid_numbers(values)
    if len(prefix) == len(KENO8_NUMBERS):
        return prefix
    if mode == "fail_if_short":
        raise ValueError(f"{candidate} event {period} has only {len(prefix)} ranked numbers")
    remaining = [number for number in KENO8_NUMBERS if number not in set(prefix)]
    if mode == "pad_random":
        random.Random(stable_seed(period, candidate)).shuffle(remaining)
    elif mode != "pad_natural":
        raise ValueError(f"unsupported full-ranking-mode: {mode}")
    return (*prefix, *remaining)


def unique_valid_numbers(values: Sequence[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        number = int(value)
        if number not in KENO8_NUMBERS:
            raise ValueError(f"number out of Keno8 range: {number}")
        if number not in seen:
            seen.add(number)
            result.append(number)
    return tuple(result)


def top20_summary(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hits = tuple(int(event["hits"]) for event in events)
    return hit_summary(hits)


def prefix_hit_summary(events: Sequence[Mapping[str, Any]], cut: int) -> dict[str, Any]:
    hits = tuple(int(event["prefix_hits"][str(cut)]) for event in events)
    return hit_summary(hits)


def hit_summary(hits: Sequence[int]) -> dict[str, Any]:
    if not hits:
        raise ValueError("hit summary requires at least one event")
    return {
        "avg": round(sum(hits) / len(hits), 6),
        "ge3": sum(value >= 3 for value in hits),
        "ge4": sum(value >= 4 for value in hits),
        "ge5": sum(value >= 5 for value in hits),
    }


def hit_count(values: Sequence[int], actual: Sequence[int]) -> int:
    actual_set = {int(number) for number in actual}
    return sum(int(number) in actual_set for number in values)


def write_outputs(payload: Mapping[str, Any], config: EmitConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output = config.output_dir / f"{config.candidate}_validation_report.json"
    write_json(output, dict(payload))
    summary = stdout_summary(payload)
    write_json(config.output_dir / f"{config.candidate}_validation_summary.json", summary)
    (config.output_dir / f"{config.candidate}_validation_summary.md").write_text(
        markdown_summary(summary), encoding="utf-8"
    )


def stdout_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    examples = payload["recent_examples"]
    return {
        "candidate": payload["config"]["candidate"],
        "event_count": payload["split"]["event_count"],
        "summary_avg": payload["summary"]["avg"],
        "summary_ge4": payload["summary"]["ge4"],
        "prefix5_avg": payload["prefix_summary"]["5"]["avg"],
        "prefix5_ge4": payload["prefix_summary"]["5"]["ge4"],
        "first_period": examples[0]["period"],
        "last_period": examples[-1]["period"],
    }


def markdown_summary(summary: Mapping[str, Any]) -> str:
    lines = ["# Base Events Producer", ""]
    for key, value in summary.items():
        lines.append(f"- `{key}`: `{value}`")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> EmitConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE, choices=EMIT_CANDIDATES)
    parser.add_argument("--candidate-mode", default=DEFAULT_CANDIDATE_MODE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--full-ranking-mode", default=DEFAULT_FULL_RANKING_MODE, choices=FULL_RANKING_MODES)
    parser.add_argument("--validation-tail-limit", type=int, default=DEFAULT_VALIDATION_TAIL_LIMIT)
    parser.add_argument(
        "--skip-table-source",
        action="store_true",
        help="旧 in-context checkpoint 不可用时跳过 table_source 候选；主线仍使用 LotteryGPT 候选",
    )
    ns = parser.parse_args(argv)
    if ns.validation_tail_limit < MIN_EVENT_COUNT:
        raise ValueError(f"--validation-tail-limit must be at least {MIN_EVENT_COUNT}")
    return EmitConfig(
        config_path=str(ns.config),
        candidate=str(ns.candidate),
        candidate_mode=str(ns.candidate_mode),
        output_dir=ns.output_dir,
        full_ranking_mode=str(ns.full_ranking_mode),
        validation_tail_limit=int(ns.validation_tail_limit),
        include_table_source=not ns.skip_table_source,
    )


def stable_seed(*parts: object) -> int:
    import hashlib

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def main(argv: Sequence[str] | None = None) -> int:
    require_project_environment()
    payload = run(parse_args(argv))
    print(json.dumps(stdout_summary(payload), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
