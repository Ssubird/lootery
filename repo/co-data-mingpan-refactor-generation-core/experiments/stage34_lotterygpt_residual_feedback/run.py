"""Stage34: learn residual feedback between LotteryGPT predictions and draws."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.ranking_cache import read_ranking_candidate_cache  # noqa: E402
from co_data_mingpan.models.lottery_gpt_residual import (  # noqa: E402
    ResidualAdapterConfig,
    ResidualFeedbackState,
    empty_residual_state,
    fit_residual_adapter,
    residual_adapted_ranking,
    update_residual_state,
    valid_full_ranking,
)

DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v45_lotterygpt_residual_feedback_20260518"
DEFAULT_CANDIDATE = "gpt_data"
SOURCE_NAMES = (
    "stage34_residual_corrected",
    "stage34_underpredicted_add",
    "stage34_false_positive_control",
)
MODE_STATIC = "static"
MODE_LEARNED = "learned"
SUPPORTED_MODES = (MODE_STATIC, MODE_LEARNED)


@dataclass(frozen=True)
class Args:
    validation_report: Path
    candidate_cache: Path
    candidate: str
    output_dir: Path
    top_k: int
    prefix_cuts: tuple[int, ...]
    decay: float
    add_weight: float
    suppress_weight: float
    hit_weight: float
    min_events: int
    mode: str
    fit_epochs: int
    fit_learning_rate: float
    fit_seed: int


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"required Stage34 input does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def event_ranking(event: Mapping[str, Any]) -> list[int]:
    for key in ("generated_order", "predicted_numbers"):
        raw = event.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
            return list(valid_full_ranking([int(value) for value in raw]))
    raise KeyError(f"validation event lacks generated_order/predicted_numbers: {event}")


def actual_numbers(event: Mapping[str, Any]) -> set[int]:
    raw = event.get("actual_numbers")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise KeyError(f"validation event lacks actual_numbers: {event}")
    values = {int(number) for number in raw}
    if not values:
        raise ValueError(f"actual_numbers cannot be empty: {event}")
    return values


def period(event: Mapping[str, Any]) -> str:
    if "period" not in event:
        raise KeyError(f"validation event lacks period: {event}")
    return str(event["period"])


def parse_events(report: Mapping[str, Any], min_events: int) -> list[Mapping[str, Any]]:
    events = report.get("recent_examples")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        raise KeyError("validation report must contain recent_examples list")
    result = [event for event in events if isinstance(event, Mapping)]
    if len(result) < int(min_events):
        raise ValueError(
            f"Stage34 needs at least {min_events} validation events, got {len(result)}. "
            "Rerun Stage33 with --max-examples large enough to persist the full validation tail."
        )
    return sorted(result, key=lambda item: int(period(item)))


def adapter_config(args: Args) -> ResidualAdapterConfig:
    return ResidualAdapterConfig(
        top_k=int(args.top_k),
        decay=float(args.decay),
        add_weight=float(args.add_weight),
        suppress_weight=float(args.suppress_weight),
        hit_weight=float(args.hit_weight),
    )


def event_tuples(events: Sequence[Mapping[str, Any]]) -> list[tuple[list[int], frozenset[int]]]:
    return [(event_ranking(event), frozenset(actual_numbers(event))) for event in events]


def resolve_config(args: Args, events: Sequence[Mapping[str, Any]]) -> tuple[ResidualAdapterConfig, dict[str, Any]]:
    base = adapter_config(args)
    if args.mode == MODE_STATIC:
        return base, {"mode": MODE_STATIC}
    fit = fit_residual_adapter(
        event_tuples(events),
        base_config=base,
        epochs=int(args.fit_epochs),
        learning_rate=float(args.fit_learning_rate),
        seed=int(args.fit_seed),
    )
    return fit.config, {
        "mode": MODE_LEARNED,
        "epochs": fit.epochs,
        "samples": fit.samples,
        "final_loss": round(fit.final_loss, 6),
        "learned_add_weight": round(fit.config.add_weight, 6),
        "learned_suppress_weight": round(fit.config.suppress_weight, 6),
        "learned_hit_weight": round(fit.config.hit_weight, 6),
    }


def prefix_hits(ranking: Sequence[int], actual: set[int], cuts: Sequence[int]) -> dict[str, int]:
    values = list(valid_full_ranking(ranking))
    return {str(int(cut)): len(set(values[: int(cut)]) & actual) for cut in cuts}


def summarize_hits(events: Sequence[Mapping[str, Any]], key: str, cuts: Sequence[int]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for cut in cuts:
        label = str(int(cut))
        values = [int(event[key][label]) for event in events]
        summary[label] = hit_summary(values)
    return summary


def hit_summary(values: Sequence[int]) -> dict[str, Any]:
    return {
        "avg": round(float(mean(values)), 6) if values else 0.0,
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "zero": sum(value == 0 for value in values),
        "min": min(values) if values else 0,
        "max": max(values) if values else 0,
    }


def top_numbers(scores: Mapping[int, float], *, reverse: bool = True, count: int = 20) -> list[int]:
    if reverse:
        return [number for number, _score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:count]]
    return [number for number, _score in sorted(scores.items(), key=lambda item: (item[1], item[0]))[:count]]


def current_base_ranking(cache_path: Path, candidate: str) -> list[int]:
    """当期基准全排名, 唯一来源是 Stage11b 写出的候选缓存。

    这里曾经在拿不到输入时返回自然序 ``1..80``, 上游打分器信息被静默丢弃。
    现在缺 candidate 直接失败。
    """
    cache = read_ranking_candidate_cache(cache_path)
    ranking = cache.current_by_name.get(candidate)
    if not ranking:
        available = sorted(cache.current_by_name)
        raise KeyError(
            f"candidate {candidate!r} has no current ranking in {cache_path}; available={available}"
        )
    return list(valid_full_ranking([int(number) for number in ranking]))


def replay(
    events: Sequence[Mapping[str, Any]],
    config: ResidualAdapterConfig,
    cuts: Sequence[int],
) -> tuple[list[dict[str, Any]], ResidualFeedbackState]:
    state = empty_residual_state()
    rows: list[dict[str, Any]] = []
    for item in events:
        base = event_ranking(item)
        actual = actual_numbers(item)
        corrected = residual_adapted_ranking(base, state, config)
        rows.append(
            {
                "period": period(item),
                "base_top20": list(base[:20]),
                "corrected_top20": list(corrected[:20]),
                "residual_add_top20": top_numbers(state.under_score, count=20),
                "false_positive_control_top20": top_numbers(state.over_score, count=20, reverse=False),
                "actual_numbers": sorted(actual),
                "base_prefix_hits": prefix_hits(base, actual, cuts),
                "corrected_prefix_hits": prefix_hits(corrected, actual, cuts),
            }
        )
        state = update_residual_state(base, actual, state, config)
    return rows, state


def residual_memory_payload(
    config: ResidualAdapterConfig,
    args: Args,
    replay_rows: Sequence[Mapping[str, Any]],
    *,
    state: ResidualFeedbackState,
    base_current: Sequence[int],
) -> dict[str, Any]:
    corrected_current = residual_adapted_ranking(base_current, state, config)
    historical = {
        str(row["period"]): [
            list(row["corrected_top20"]),
            list(row["residual_add_top20"]),
            list(row["false_positive_control_top20"]),
        ]
        for row in replay_rows
    }
    return {
        "stage": "stage34_lotterygpt_residual_feedback_memory",
        "source_names": list(SOURCE_NAMES),
        "historical_rankings_by_period": historical,
        "current_rankings": [
            list(corrected_current[:20]),
            top_numbers(state.under_score, count=20),
            top_numbers(state.over_score, count=20, reverse=False),
        ],
        "metadata": {
            "validation_report": str(args.validation_report),
            "candidate_cache": str(args.candidate_cache),
            "candidate": args.candidate,
            "base_current_top20": list(base_current[:20]),
            "top_k": config.top_k,
            "decay": config.decay,
            "add_weight": config.add_weight,
            "suppress_weight": config.suppress_weight,
            "hit_weight": config.hit_weight,
            "historical_period_count": len(historical),
            "leakage_guard": "Each corrected ranking is built from residual statistics updated only with previous events.",
        },
    }


def build_payload(args: Args) -> dict[str, Any]:
    report = read_json(args.validation_report)
    if not isinstance(report, Mapping):
        raise TypeError(f"validation report must be a mapping, got {type(report).__name__}")
    base_current = current_base_ranking(args.candidate_cache, args.candidate)
    events = parse_events(report, args.min_events)
    config, training = resolve_config(args, events)
    replay_rows, state = replay(events, config, args.prefix_cuts)
    memory = residual_memory_payload(config, args, replay_rows, state=state, base_current=base_current)
    return {
        "stage": "stage34_lotterygpt_residual_feedback",
        "inputs": {
            "validation_report": str(args.validation_report),
            "candidate_cache": str(args.candidate_cache),
            "candidate": args.candidate,
        },
        "config": config_payload(args, config),
        "training": training,
        "summary": {
            "event_count": len(replay_rows),
            "base_prefix_summary": summarize_hits(replay_rows, "base_prefix_hits", args.prefix_cuts),
            "corrected_prefix_summary": summarize_hits(replay_rows, "corrected_prefix_hits", args.prefix_cuts),
        },
        "residual_state": residual_state_payload(state),
        "replay_rows_tail": replay_rows[-20:],
        "experiment_memory": memory,
    }


def config_payload(args: Args, config: ResidualAdapterConfig) -> dict[str, Any]:
    return {
        "top_k": config.top_k,
        "prefix_cuts": list(args.prefix_cuts),
        "decay": config.decay,
        "add_weight": config.add_weight,
        "suppress_weight": config.suppress_weight,
        "hit_weight": config.hit_weight,
        "min_events": args.min_events,
        "mode": args.mode,
    }


def residual_state_payload(state: ResidualFeedbackState) -> dict[str, Any]:
    return {
        "underpredicted_top20": top_numbers(state.under_score, count=20),
        "false_positive_low_risk_top20": top_numbers(state.over_score, count=20, reverse=False),
        "historical_hit_top20": top_numbers(state.hit_score, count=20),
    }


def markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage34 LotteryGPT Residual Feedback", ""]
    lines.append(f"event_count: `{payload['summary']['event_count']}`")
    lines.append(f"mode: `{payload['config']['mode']}`")
    lines.extend(["", "## Prefix comparison", ""])
    lines.append("| prefix | base avg | corrected avg | base ge4 | corrected ge4 |")
    lines.append("|---:|---:|---:|---:|---:|")
    base = payload["summary"]["base_prefix_summary"]
    corrected = payload["summary"]["corrected_prefix_summary"]
    for key in payload["config"]["prefix_cuts"]:
        label = str(int(key))
        lines.append(f"| {label} | {base[label]['avg']} | {corrected[label]['avg']} | {base[label]['ge4']} | {corrected[label]['ge4']} |")
    lines.extend(["", "## Current residual memory rankings", ""])
    for name, ranking in zip(payload["experiment_memory"]["source_names"], payload["experiment_memory"]["current_rankings"]):
        lines.append(f"- `{name}`: {' '.join(f'{int(n):02d}' for n in ranking[:20])}")
    return "\n".join(lines).rstrip() + "\n"


def parse_cuts(raw: str) -> tuple[int, ...]:
    cuts = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not cuts:
        raise ValueError("at least one prefix cut is required")
    return cuts


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--prefix-cuts", default="5,8,12,20")
    parser.add_argument("--decay", type=float, default=0.98)
    parser.add_argument("--add-weight", type=float, default=0.03)
    parser.add_argument("--suppress-weight", type=float, default=0.0)
    parser.add_argument("--hit-weight", type=float, default=0.05)
    parser.add_argument("--min-events", type=int, default=40)
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default=MODE_STATIC)
    parser.add_argument("--fit-epochs", type=int, default=200)
    parser.add_argument("--fit-learning-rate", type=float, default=0.05)
    parser.add_argument("--fit-seed", type=int, default=0)
    ns = parser.parse_args(argv)
    validate_args(ns)
    return Args(
        validation_report=ns.validation_report,
        candidate_cache=ns.candidate_cache,
        candidate=str(ns.candidate),
        output_dir=ns.output_dir,
        top_k=int(ns.top_k),
        prefix_cuts=parse_cuts(ns.prefix_cuts),
        decay=float(ns.decay),
        add_weight=float(ns.add_weight),
        suppress_weight=float(ns.suppress_weight),
        hit_weight=float(ns.hit_weight),
        min_events=int(ns.min_events),
        mode=str(ns.mode),
        fit_epochs=int(ns.fit_epochs),
        fit_learning_rate=float(ns.fit_learning_rate),
        fit_seed=int(ns.fit_seed),
    )


def validate_args(ns: argparse.Namespace) -> None:
    if ns.top_k <= 0 or ns.top_k > 80:
        raise ValueError("--top-k must be in [1, 80]")
    if not 0.0 <= ns.decay < 1.0:
        raise ValueError("--decay must be in [0, 1)")
    if ns.min_events <= 0:
        raise ValueError("--min-events must be positive")
    if ns.mode not in SUPPORTED_MODES:
        raise ValueError(f"--mode must be one of {SUPPORTED_MODES}")
    if ns.fit_epochs <= 0:
        raise ValueError("--fit-epochs must be positive")
    if ns.fit_learning_rate <= 0:
        raise ValueError("--fit-learning-rate must be positive")


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "stage34_lotterygpt_residual_feedback_report.json", payload)
    write_json(args.output_dir / "stage34_lotterygpt_residual_memory.json", payload["experiment_memory"])
    (args.output_dir / "stage34_lotterygpt_residual_feedback_summary.md").write_text(markdown(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
