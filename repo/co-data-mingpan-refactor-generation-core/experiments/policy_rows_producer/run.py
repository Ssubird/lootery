"""Build xuan5 policy rows from base events and residual memory.

The producer imports the frozen historical candidate implementation, replaces
the configured base candidate with walk-forward residual-memory rankings, and
emits responsibility-named policy-row artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.xuan5_ticket_policy import (
    actual_index,
    build_policy_decisions,
    current_xuan5_policy_tickets,
    evaluate_decision,
    score_table,
    summarize_rows,
)
from co_data_mingpan.evaluation.residual_ranking import valid_full_ranking
from co_data_mingpan.evaluation.ranking_cache import read_ranking_candidate_cache

LEGACY_POLICY_PATH = ROOT / "experiments" / "stage22_xuan5_ticket_policy" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "policy_rows_manual"
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class PolicyRowsConfig:
    config_path: str
    output_dir: Path
    residual_memory: Path
    memory_source_index: int
    candidate_mode: str
    multiplier: int
    windows: tuple[int, ...]
    base_model: str
    front_companion_model: str
    front_model: str
    residual_model: str
    ret_model: str
    mingpan_source_model: str
    mingpan_model: str
    front_depth: int
    calibration_window: int
    min_history: int
    candidate_cache: Path | None = None
    policy_workers: int = 1


def run(config: PolicyRowsConfig) -> dict[str, Any]:
    policy_module = load_policy_module()
    policy_config_input = build_policy_config(policy_module, config)
    events_by_name, current_by_name, diagnostics = build_augmented_candidates(
        policy_module,
        policy_config_input,
        config,
    )
    policy_config = policy_module.xuan5_config(policy_config_input)
    decisions = build_policy_decisions(events_by_name, config=policy_config, worker_count=config.policy_workers)
    rows = evaluated_rows(
        decisions,
        events_by_name=events_by_name,
        base_model=policy_config.base_model,
        multiplier=config.multiplier,
    )
    payload = build_payload(config, diagnostics=diagnostics, rows=rows)
    write_outputs(payload, rows, config.output_dir)
    return payload


def load_policy_module() -> Any:
    spec = importlib.util.spec_from_file_location("legacy_policy_for_rows", LEGACY_POLICY_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load legacy policy module from {LEGACY_POLICY_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["legacy_policy_for_rows"] = module
    spec.loader.exec_module(module)
    return module


def build_policy_config(policy_module: Any, config: PolicyRowsConfig) -> Any:
    return policy_module.Stage22Config(
        config_path=config.config_path,
        output_dir=config.output_dir / "_candidate_cache",
        candidate_mode=config.candidate_mode,
        multiplier=config.multiplier,
        windows=config.windows,
        base_model=config.base_model,
        front_companion_model=config.front_companion_model,
        front_model=config.front_model,
        residual_model=config.residual_model,
        ret_model=config.ret_model,
        mingpan_source_model=config.mingpan_source_model,
        mingpan_model=config.mingpan_model,
        front_depth=config.front_depth,
        calibration_window=config.calibration_window,
        min_history=config.min_history,
    )


def build_augmented_candidates(
    policy_module: Any,
    policy_config: Any,
    config: PolicyRowsConfig,
) -> tuple[dict[str, tuple[RankingEvent, ...]], dict[str, tuple[int, ...]], dict[str, Any]]:
    if config.candidate_cache is None:
        events_by_name, current_by_name, diagnostics = policy_module.build_enriched_candidates(policy_config)
    else:
        events_by_name, current_by_name, diagnostics = load_cached_candidates(
            policy_module,
            policy_config,
            config,
        )
    memory = load_residual_memory(config.residual_memory, config.memory_source_index)
    audit = override_base_events(
        events_by_name,
        current_by_name,
        memory,
        base_model=config.base_model,
    )
    refresh_derived_candidates(
        policy_module,
        events_by_name,
        current_by_name,
        policy_config=policy_config,
    )
    return events_by_name, current_by_name, {**diagnostics, "residual_memory_audit": audit}


def load_cached_candidates(
    policy_module: Any,
    policy_config: Any,
    config: PolicyRowsConfig,
) -> tuple[dict[str, tuple[RankingEvent, ...]], dict[str, tuple[int, ...]], dict[str, Any]]:
    cache = read_ranking_candidate_cache(config.candidate_cache)
    cached_mode = str(cache.metadata.get("candidate_mode") or "")
    if cached_mode != config.candidate_mode:
        raise ValueError(f"candidate cache mode {cached_mode!r} != requested {config.candidate_mode!r}")
    events_by_name = dict(cache.events_by_name)
    current_by_name = dict(cache.current_by_name)
    required = {config.base_model, config.front_companion_model, config.residual_model}
    missing = sorted(required - events_by_name.keys())
    if missing:
        raise ValueError(f"candidate cache missing required models: {missing}")
    mingpan_source = policy_module.load_experiment_module(
        policy_module.STAGE20_PATH,
        "legacy_mingpan_source_for_policy_rows",
    )
    mingpan_config = policy_module.build_stage20_config(mingpan_source, policy_config)
    mingpan_source.add_mingpan_events(
        events_by_name=events_by_name,
        current_by_name=current_by_name,
        config=mingpan_config,
    )
    diagnostics = {
        "candidate_mode": cached_mode,
        "candidate_cache": str(config.candidate_cache),
        "cache_metadata": dict(cache.metadata),
        "enriched_candidates": sorted(events_by_name),
    }
    return events_by_name, current_by_name, diagnostics


def load_residual_memory(path: Path, source_index: int) -> dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise TypeError(f"expected mapping at {path}")
    historical = data.get("historical_rankings_by_period")
    current = data.get("current_rankings")
    if not isinstance(historical, Mapping) or not isinstance(current, list):
        raise KeyError("residual memory must include historical_rankings_by_period and current_rankings")
    if source_index < 0 or source_index >= len(current):
        raise IndexError(f"memory source index {source_index} out of range")
    return {
        "path": str(path),
        "source_names": list(data.get("source_names") or []),
        "historical": historical,
        "current": current,
        "source_index": int(source_index),
    }


def override_base_events(
    events_by_name: dict[str, tuple[RankingEvent, ...]],
    current_by_name: dict[str, tuple[int, ...]],
    memory: Mapping[str, Any],
    *,
    base_model: str,
) -> dict[str, Any]:
    if base_model not in events_by_name:
        raise KeyError(f"base model {base_model!r} missing from policy candidates")
    base_events = index_by_period(events_by_name[base_model])
    memory_rankings = memory_rankings_by_period(memory)
    missing = sorted(set(memory_rankings) - set(base_events), key=int)
    if missing:
        raise ValueError(f"residual memory has periods missing from base events: {missing[:5]}")
    selected_periods = sorted(memory_rankings, key=int)
    events_by_name[base_model] = tuple(
        RankingEvent(
            period=period,
            model=base_model,
            ranked=memory_rankings[period],
            actual=base_events[period].actual,
        )
        for period in selected_periods
    )
    current_by_name[base_model] = current_ranking(memory)
    return {
        "base_model": base_model,
        "memory_path": memory["path"],
        "memory_source": memory_source_name(memory),
        "memory_source_index": memory["source_index"],
        "overridden_period_count": len(selected_periods),
        "first_period": selected_periods[0] if selected_periods else None,
        "last_period": selected_periods[-1] if selected_periods else None,
    }


def memory_rankings_by_period(memory: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    source_index = int(memory["source_index"])
    rankings: dict[str, tuple[int, ...]] = {}
    for period, per_source in memory["historical"].items():
        if not isinstance(per_source, list) or source_index >= len(per_source):
            raise ValueError(f"period {period} does not contain memory source {source_index}")
        rankings[str(period)] = valid_full_ranking(per_source[source_index])
    if not rankings:
        raise ValueError("residual memory has no historical rankings")
    return rankings


def current_ranking(memory: Mapping[str, Any]) -> tuple[int, ...]:
    current = memory["current"]
    source_index = int(memory["source_index"])
    if not isinstance(current, list) or source_index >= len(current):
        raise ValueError(f"current_rankings does not contain memory source {source_index}")
    return valid_full_ranking(current[source_index])


def memory_source_name(memory: Mapping[str, Any]) -> str:
    names = memory.get("source_names") or []
    source_index = int(memory["source_index"])
    if source_index < len(names):
        return str(names[source_index])
    return f"source_{source_index}"


def refresh_derived_candidates(
    policy_module: Any,
    events_by_name: dict[str, tuple[RankingEvent, ...]],
    current_by_name: dict[str, tuple[int, ...]],
    *,
    policy_config: Any,
) -> None:
    policy_module.add_front_fill(events_by_name, current_by_name, policy_config)
    policy_module.add_ret_v2(events_by_name, current_by_name, policy_config)
    policy_module.add_calibrated_mingpan(events_by_name, current_by_name, policy_config)


def evaluated_rows(
    decisions: Sequence[Any],
    *,
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    base_model: str,
    multiplier: int,
) -> list[dict[str, Any]]:
    actual = actual_index(events_by_name, base_model)
    return [evaluate_decision(decision, actual[decision.period], multiplier) for decision in decisions]


def build_payload(
    config: PolicyRowsConfig,
    *,
    diagnostics: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Report the settled policy history only.

    The former ``current_tickets`` block described the open period. Nothing read
    it — the verifier no longer takes target-period policy tickets at all — so it
    is gone rather than left as a dormant field that looks load-bearing.
    """
    reports = {
        f"last{window}": window_report(rows, window=window, multiplier=config.multiplier)
        for window in config.windows
    }
    return {
        "component": "policy_rows",
        "config": report_config(config),
        "candidate_diagnostics": dict(diagnostics),
        "policy_row_count": len(rows),
        "period_count": len({str(row["period"]) for row in rows}),
        "reports": reports,
    }


def window_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    window: int,
    multiplier: int,
) -> dict[str, Any]:
    periods = sorted({str(row["period"]) for row in rows}, key=int)[-int(window) :]
    scoped = [dict(row) for row in rows if str(row["period"]) in set(periods)]
    summaries = summarize_rows(scoped)
    return {
        "window": int(window),
        "period_count": len(periods),
        "multiplier": int(multiplier),
        "summary": summaries,
        "score_table": score_table(summaries),
    }


def index_by_period(events: Sequence[RankingEvent]) -> dict[str, RankingEvent]:
    return {str(event.period): event for event in events}


def report_config(config: PolicyRowsConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "residual_memory": str(config.residual_memory),
        "candidate_cache": str(config.candidate_cache) if config.candidate_cache else None,
        "memory_source_index": config.memory_source_index,
        "candidate_mode": config.candidate_mode,
        "multiplier": config.multiplier,
        "windows": list(config.windows),
        "base_model": config.base_model,
        "front_companion_model": config.front_companion_model,
        "front_model": config.front_model,
        "residual_model": config.residual_model,
        "ret_model": config.ret_model,
        "mingpan_source_model": config.mingpan_source_model,
        "mingpan_model": config.mingpan_model,
        "front_depth": config.front_depth,
        "calibration_window": config.calibration_window,
        "min_history": config.min_history,
        "policy_workers": config.policy_workers,
    }


def write_outputs(payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "policy_rows_report.json", dict(payload))
    write_json(output_dir / "policy_rows.json", list(rows))
    (output_dir / "policy_rows_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Xuan5 Policy Rows", ""]
    audit = payload["candidate_diagnostics"]["residual_memory_audit"]
    lines.append(f"residual_memory: `{payload['config']['residual_memory']}`")
    lines.append(f"memory_source: `{audit['memory_source']}`")
    lines.append(f"periods: `{audit['first_period']}..{audit['last_period']}` ({audit['overridden_period_count']})")
    for name, report in payload["reports"].items():
        lines.extend(["", f"## {name}", ""])
        lines.append("| rank | policy | ROI | ROI no hit5 | hits avg | hit3 | hit4 | hit5 | net | max DD |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(report["score_table"], start=1):
            lines.append(policy_row(index, row))
    return "\n".join(lines).rstrip() + "\n"


def policy_row(index: int, row: Mapping[str, Any]) -> str:
    return (
        f"| {index} | {row['policy']} | {row['roi']} | {row['roi_without_hit5']} | "
        f"{row['avg_hits']} | {row['hit3_periods']} | {row['hit4_periods']} | "
        f"{row['hit5_periods']} | {row['net_profit']} | {row['max_drawdown']} |"
    )


def parse_windows(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one window is required")
    return values


def parse_args(argv: list[str] | None = None) -> PolicyRowsConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--residual-memory", type=Path, required=True)
    parser.add_argument("--candidate-cache", type=Path, default=None)
    parser.add_argument("--memory-source-index", type=int, default=0)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--base-model", default="gpt_data")
    parser.add_argument("--front-companion-model", default="gpt_data_residual")
    parser.add_argument("--front-model", default="front8_companion_fill_data")
    parser.add_argument("--residual-model", default="gpt_data_residual")
    parser.add_argument("--ret-model", default="ret_v2_blend_gpt_data")
    parser.add_argument("--mingpan-source-model", default="mingpan_line")
    parser.add_argument("--mingpan-model", default="calibrated_mingpan_companion")
    parser.add_argument("--front-depth", type=int, default=8)
    parser.add_argument("--calibration-window", type=int, default=120)
    parser.add_argument("--min-history", type=int, default=40)
    # ``process_cpu_count`` was added in Python 3.13; the project venv is
    # intentionally pinned to Python 3.12, where cpu_count is the compatible
    # process-wide worker bound.
    parser.add_argument("--policy-workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    return PolicyRowsConfig(
        config_path=args.config,
        output_dir=args.output_dir,
        residual_memory=args.residual_memory,
        candidate_cache=args.candidate_cache,
        memory_source_index=args.memory_source_index,
        candidate_mode=args.candidate_mode,
        multiplier=args.multiplier,
        windows=parse_windows(args.windows),
        base_model=args.base_model,
        front_companion_model=args.front_companion_model,
        front_model=args.front_model,
        residual_model=args.residual_model,
        ret_model=args.ret_model,
        mingpan_source_model=args.mingpan_source_model,
        mingpan_model=args.mingpan_model,
        front_depth=args.front_depth,
        calibration_window=args.calibration_window,
        min_history=args.min_history,
        policy_workers=args.policy_workers,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
