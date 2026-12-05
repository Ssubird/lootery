"""Residual candidate augmentation for LotteryGPT validation events.

Prior ablation found that residual feedback carries a small top-20
signal, but rewriting the whole ranking damages prefix5 / prefix8 / prefix12.
This producer keeps the base ranking's protected prefix intact and only lets the
residual feedback reorder the tail. We then sweep across the residual hyper
grid and report which ``(protected_depth, decay, add, suppress, hit)`` tuple
improves prefix20 without regressing the protected prefixes.

Outputs are named by responsibility: the sweep report, its Markdown summary,
and the residual-memory data consumed by policy-row generation.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.ranking_cache import read_ranking_candidate_cache  # noqa: E402
from co_data_mingpan.evaluation.residual_ranking import (  # noqa: E402
    ResidualAdapterConfig,
    ResidualFeedbackState,
    empty_residual_state,
    residual_adapted_ranking,
    update_residual_state,
    valid_full_ranking,
)
from co_data_mingpan.evaluation.residual_memory_reporting import markdown  # noqa: E402

DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "residual_memory_manual"
DEFAULT_CANDIDATE = "gpt_data"
SOURCE_NAMES = (
    "protected_augmented",
    "residual_tail_only",
    "underpredicted_pool",
)
DEFAULT_PREFIX_CUTS = (5, 8, 12, 20)
CANDIDATE_CUT_FLOOR = 12
SLOT_SIZE = 20
# Matches UpdateController.MEDIUM_REFIT_PERIODS: config is refit on the same
# cadence production already uses, and only ever on data that has settled.
DEFAULT_RESELECT_EVERY = 32
DEFAULT_WARMUP_EVENTS = 60


@dataclass(frozen=True)
class Args:
    validation_report: Path
    candidate_cache: Path
    candidate: str
    output_dir: Path
    objective: str
    protected_depths: tuple[int, ...]
    decays: tuple[float, ...]
    add_weights: tuple[float, ...]
    suppress_weights: tuple[float, ...]
    hit_weights: tuple[float, ...]
    top_k: int
    prefix_cuts: tuple[int, ...]
    min_events: int
    warmup_events: int
    reselect_every: int


@dataclass(frozen=True)
class SweepConfig:
    protected_depth: int
    decay: float
    add_weight: float
    suppress_weight: float
    hit_weight: float
    top_k: int

    def adapter(self) -> ResidualAdapterConfig:
        return ResidualAdapterConfig(
            top_k=self.top_k,
            decay=self.decay,
            add_weight=self.add_weight,
            suppress_weight=self.suppress_weight,
            hit_weight=self.hit_weight,
        )


@dataclass(frozen=True)
class SweepRow:
    config: SweepConfig
    base_prefix: dict[str, dict[str, float]]
    augmented_prefix: dict[str, dict[str, float]]
    delta: dict[str, dict[str, float]]
    augmented_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedEvent:
    period: str
    base: tuple[int, ...]
    actual: frozenset[int]
    base_hits: Mapping[str, int]


@dataclass(frozen=True)
class WalkForward:
    records: list[dict[str, Any]]
    selection_path: list[dict[str, Any]]
    configs_per_selection: int


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"required input does not exist: {path}")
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
            f"residual augmentation needs at least {min_events} validation events, got {len(result)}. "
            "Use --min-events to lower the bar or regenerate more validation examples."
        )
    return sorted(result, key=lambda item: int(period(item)))


def augmented_ranking(
    base: Sequence[int],
    state: ResidualFeedbackState,
    *,
    adapter: ResidualAdapterConfig,
    protected_depth: int,
) -> list[int]:
    full_base = list(valid_full_ranking(base))
    if protected_depth <= 0:
        return list(residual_adapted_ranking(base, state, adapter))
    if protected_depth >= len(full_base):
        return full_base
    protected = full_base[:protected_depth]
    protected_set = set(protected)
    tail_candidates = [number for number in residual_adapted_ranking(base, state, adapter) if number not in protected_set]
    return protected + tail_candidates


def protected_ranking(base: Sequence[int], residual: Sequence[int], protected_depth: int) -> list[int]:
    if protected_depth <= 0:
        return list(residual)
    if protected_depth >= len(base):
        return list(base)
    protected = list(base[:protected_depth])
    protected_set = set(protected)
    return protected + [number for number in residual if number not in protected_set]


def underpredicted_top_k(state: ResidualFeedbackState, k: int) -> list[int]:
    scores = state.under_score
    return [int(number) for number, _ in sorted(scores.items(), key=lambda item: (-float(item[1]), int(item[0])))[:int(k)]]


def prefix_hits(ranking: Sequence[int], actual: set[int], cuts: Sequence[int]) -> dict[str, int]:
    full = list(valid_full_ranking(ranking))
    return {str(int(cut)): len(set(full[: int(cut)]) & actual) for cut in cuts}


def hit_summary(values: Sequence[int]) -> dict[str, float | int]:
    if not values:
        return {"avg": 0.0, "ge3": 0, "ge4": 0, "ge5": 0, "zero": 0, "min": 0, "max": 0}
    return {
        "avg": round(float(mean(values)), 6),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "zero": sum(value == 0 for value in values),
        "min": int(min(values)),
        "max": int(max(values)),
    }


def summarize_prefix(rows: Sequence[Mapping[str, Any]], key: str, cuts: Sequence[int]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for cut in cuts:
        label = str(int(cut))
        values = [int(row[key][label]) for row in rows]
        summary[label] = hit_summary(values)
    return summary


def delta_summary(base: Mapping[str, Mapping[str, float | int]], aug: Mapping[str, Mapping[str, float | int]]) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for cut, base_row in base.items():
        aug_row = aug[cut]
        result[cut] = {
            "avg": round(float(aug_row["avg"]) - float(base_row["avg"]), 6),
            "ge3": int(aug_row["ge3"]) - int(base_row["ge3"]),
            "ge4": int(aug_row["ge4"]) - int(base_row["ge4"]),
            "ge5": int(aug_row["ge5"]) - int(base_row["ge5"]),
            "zero": int(aug_row["zero"]) - int(base_row["zero"]),
        }
    return result


def prepare_events(events: Sequence[Mapping[str, Any]], cuts: Sequence[int]) -> tuple[PreparedEvent, ...]:
    prepared = []
    for event in events:
        base = tuple(event_ranking(event))
        actual = frozenset(actual_numbers(event))
        prepared.append(PreparedEvent(period(event), base, actual, prefix_hits(base, set(actual), cuts)))
    return tuple(prepared)


def replay_single(
    events: Sequence[PreparedEvent],
    config: SweepConfig,
    cuts: Sequence[int],
    *,
    include_records: bool = False,
) -> SweepRow:
    state = empty_residual_state()
    adapter = config.adapter()
    base_rows: list[dict[str, Any]] = []
    aug_rows: list[dict[str, Any]] = []
    augmented_records: list[dict[str, Any]] = []
    for event in events:
        residual = residual_adapted_ranking(event.base, state, adapter)
        augmented = protected_ranking(event.base, residual, config.protected_depth)
        augmented_hits = prefix_hits(augmented, set(event.actual), cuts)
        base_rows.append({"prefix_hits": event.base_hits})
        aug_rows.append({"prefix_hits": augmented_hits})
        if include_records:
            augmented_records.append(
                {
                    "period": event.period,
                    "base_top20": list(event.base[:20]),
                    "augmented_top20": augmented[:20],
                    "residual_tail_only_top20": residual[:20],
                    "underpredicted_top20": underpredicted_top_k(state, k=20),
                    "actual_numbers": sorted(event.actual),
                    "base_prefix_hits": dict(event.base_hits),
                    "augmented_prefix_hits": augmented_hits,
                }
            )
        state = update_residual_state(event.base, event.actual, state, adapter)
    base_summary = summarize_prefix(base_rows, "prefix_hits", cuts)
    aug_summary = summarize_prefix(aug_rows, "prefix_hits", cuts)
    return SweepRow(
        config=config,
        base_prefix=base_summary,
        augmented_prefix=aug_summary,
        delta=delta_summary(base_summary, aug_summary),
        augmented_rows=augmented_records,
    )


def grid(args: Args) -> list[SweepConfig]:
    rows: list[SweepConfig] = []
    for depth, decay, add, suppress, hit in itertools.product(
        args.protected_depths,
        args.decays,
        args.add_weights,
        args.suppress_weights,
        args.hit_weights,
    ):
        rows.append(
            SweepConfig(
                protected_depth=int(depth),
                decay=float(decay),
                add_weight=float(add),
                suppress_weight=float(suppress),
                hit_weight=float(hit),
                top_k=int(args.top_k),
            )
        )
    return rows


def promotion_gate(row: SweepRow, *, protected_cuts: Sequence[int], candidate_cuts: Sequence[int]) -> dict[str, Any]:
    protected_ok = all(
        row.delta[str(int(cut))]["ge4"] >= 0 and row.delta[str(int(cut))]["ge5"] >= 0 and row.delta[str(int(cut))]["avg"] >= 0
        for cut in protected_cuts
    )
    candidate_strict = all(
        row.delta[str(int(cut))]["avg"] >= 0 and row.delta[str(int(cut))]["ge5"] >= 0
        for cut in candidate_cuts
    )
    candidate_better = any(
        row.delta[str(int(cut))]["avg"] > 0 or row.delta[str(int(cut))]["ge4"] > 0
        for cut in candidate_cuts
    )
    return {
        "passes": bool(protected_ok and candidate_strict and candidate_better),
        "protected_does_not_regress": protected_ok,
        "candidate_does_not_regress": candidate_strict,
        "candidate_improvement": candidate_better,
    }


def rank_key_prefix_avg(row: SweepRow, cuts: Sequence[int]) -> tuple[float, ...]:
    deltas = [row.delta[str(int(cut))] for cut in cuts]
    return tuple(float(d.get("avg", 0.0)) for d in deltas)


def rank_key_from_objective(
    row: SweepRow,
    cuts: Sequence[int],
    *,
    objective: str = "prefix_avg",
) -> tuple[float, ...]:
    if objective == "prefix_avg":
        return rank_key_prefix_avg(row, cuts)
    if objective == "block5_wilson_lb":
        raise NotImplementedError("computed by the external block-Wilson objective evaluator")
    raise ValueError(f"unknown residual objective: {objective}")


def config_payload(config: SweepConfig) -> dict[str, Any]:
    return {
        "protected_depth": config.protected_depth,
        "decay": config.decay,
        "add_weight": config.add_weight,
        "suppress_weight": config.suppress_weight,
        "hit_weight": config.hit_weight,
        "top_k": config.top_k,
    }


def row_payload(row: SweepRow, *, protected_cuts: Sequence[int], candidate_cuts: Sequence[int]) -> dict[str, Any]:
    return {
        "config": config_payload(row.config),
        "base_prefix": row.base_prefix,
        "augmented_prefix": row.augmented_prefix,
        "delta": row.delta,
        "gate": promotion_gate(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts),
    }


def memory_payload(
    winner: SweepRow,
    *,
    base_current: Sequence[int],
    args: Args,
    walk: WalkForward,
    events: Sequence[PreparedEvent],
) -> dict[str, Any]:
    """Assemble the artifact the serving path consumes.

    ``historical_rankings_by_period`` comes from the nested walk-forward, so each
    period's slots were produced by a config chosen without seeing that period.
    ``current_rankings`` targets a period later than every event here, so the
    whole-history winner is the legitimate choice for it.
    """
    current = current_slots(base_current, replay_state(events, winner.config), winner.config)
    historical = {
        record["period"]: [
            record["augmented_top20"],
            record["residual_tail_only_top20"],
            record["underpredicted_top20"],
        ]
        for record in walk.records
    }
    audit_actuals = {record["period"]: record["actual_numbers"] for record in walk.records}
    cache_sha = sha256_file(args.candidate_cache)
    return {
        "component": "residual_memory",
        "contaminated": False,
        "source_names": list(SOURCE_NAMES),
        "historical_rankings_by_period": historical,
        "audit_actual_numbers_by_period": audit_actuals,
        "current_rankings": current,
        "metadata": {
            "validation_report": str(args.validation_report),
            "candidate_cache": str(args.candidate_cache),
            "candidate_cache_sha256": cache_sha,
            "candidate": args.candidate,
            "base_ranking_source": f"ranking_candidate_cache:{cache_sha}:{args.candidate}",
            "contaminated": False,
            "base_current_top20": list(base_current[:SLOT_SIZE]),
            "current_config": config_payload(winner.config),
            "selection": {
                "mode": "nested_walk_forward",
                "warmup_events": args.warmup_events,
                "warmup_config": config_payload(warmup_config(args)),
                "reselect_every": args.reselect_every,
                "configs_per_selection": walk.configs_per_selection,
                "path": walk.selection_path,
            },
            "historical_period_count": len(historical),
            "leakage_guard": (
                "historical_rankings_by_period[P] = [protected_augmented_top20, "
                "residual_tail_only_top20, underpredicted_top20]. All three are derived "
                "from residual EMA state aggregated from periods strictly before P, under a "
                "hyperparameter config re-selected on a fixed cadence from earlier events "
                "only — no period is shaped by a config chosen with knowledge of its own "
                "outcome. Periods before metadata.selection.warmup_events run on "
                "warmup_config, which was declared, not selected. "
                "audit_actual_numbers_by_period stores the realised draw for offline "
                "evaluation and MUST NOT be fed into models predicting that period."
            ),
        },
    }


def current_slots(
    base_current: Sequence[int],
    state: ResidualFeedbackState,
    config: SweepConfig,
) -> list[list[int]]:
    adapter = config.adapter()
    augmented = augmented_ranking(
        base_current,
        state,
        adapter=adapter,
        protected_depth=config.protected_depth,
    )
    return [
        list(augmented[:SLOT_SIZE]),
        list(residual_adapted_ranking(base_current, state, adapter)[:SLOT_SIZE]),
        list(underpredicted_top_k(state, k=SLOT_SIZE)),
    ]


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"required input does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_base_ranking(cache_path: Path, candidate: str) -> list[int]:
    """当期基准全排名，唯一来源是 base-events producer 写出的候选缓存。

    这里曾经在拿不到输入时返回自然序 ``1..80``，而旧生产链
    从来没传过那个输入 —— 于是残差增强一直是在"号码大小顺序"上做微调, 上游打分器
    的全部信息在这一步被丢掉且无任何报错。现在缺 candidate 直接失败。
    """
    cache = read_ranking_candidate_cache(cache_path)
    ranking = cache.current_by_name.get(candidate)
    if not ranking:
        available = sorted(cache.current_by_name)
        raise KeyError(
            f"candidate {candidate!r} has no current ranking in {cache_path}; available={available}"
        )
    return list(valid_full_ranking([int(number) for number in ranking]))


def parse_floats(raw: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one value is required")
    return values


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one value is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--objective", choices=("prefix_avg", "block5_wilson_lb"), default="prefix_avg")
    parser.add_argument("--protected-depths", default="5,8,12")
    parser.add_argument("--decays", default="0.95,0.98,0.99")
    parser.add_argument("--add-weights", default="0.01,0.02,0.03,0.05,0.08")
    parser.add_argument("--suppress-weights", default="0.0,0.01,0.03")
    parser.add_argument("--hit-weights", default="0.0,0.03,0.05")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--prefix-cuts", default="5,8,12,20")
    parser.add_argument("--min-events", type=int, default=40)
    parser.add_argument(
        "--warmup-events",
        type=int,
        default=DEFAULT_WARMUP_EVENTS,
        help="periods run on the declared warmup config before the first blind selection",
    )
    parser.add_argument(
        "--reselect-every",
        type=int,
        default=DEFAULT_RESELECT_EVERY,
        help="re-select the residual config every N settled periods (production medium cadence)",
    )
    ns = parser.parse_args(argv)
    validate_args(ns)
    return Args(
        validation_report=ns.validation_report,
        candidate_cache=ns.candidate_cache,
        candidate=str(ns.candidate),
        output_dir=ns.output_dir,
        objective=str(ns.objective),
        protected_depths=parse_ints(ns.protected_depths),
        decays=parse_floats(ns.decays),
        add_weights=parse_floats(ns.add_weights),
        suppress_weights=parse_floats(ns.suppress_weights),
        hit_weights=parse_floats(ns.hit_weights),
        top_k=int(ns.top_k),
        prefix_cuts=parse_ints(ns.prefix_cuts),
        min_events=int(ns.min_events),
        warmup_events=int(ns.warmup_events),
        reselect_every=int(ns.reselect_every),
    )


def validate_args(ns: argparse.Namespace) -> None:
    if ns.top_k <= 0 or ns.top_k > 80:
        raise ValueError("--top-k must be in [1, 80]")
    if ns.min_events <= 0:
        raise ValueError("--min-events must be positive")
    if ns.warmup_events <= 0:
        raise ValueError("--warmup-events must be positive")
    if ns.reselect_every <= 0:
        raise ValueError("--reselect-every must be positive")


def select_config(
    events: Sequence[PreparedEvent],
    configs: Sequence[SweepConfig],
    args: Args,
) -> SweepConfig:
    """Pick the sweep winner using only the events handed in."""
    rows = [replay_single(events, config, args.prefix_cuts) for config in configs]
    return leaderboard_winner(rows, args).config


def leaderboard_winner(rows: Sequence[SweepRow], args: Args) -> SweepRow:
    candidate_cuts = tuple(cut for cut in args.prefix_cuts if cut >= CANDIDATE_CUT_FLOOR)
    protected_cuts = tuple(cut for cut in args.prefix_cuts if cut < CANDIDATE_CUT_FLOOR)
    ordered = sorted(
        rows,
        key=lambda row: (
            promotion_gate(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts)["passes"],
            *rank_key_from_objective(row, candidate_cuts, objective=args.objective),
        ),
        reverse=True,
    )
    return next(
        (
            row
            for row in ordered
            if promotion_gate(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts)["passes"]
        ),
        ordered[0],
    )


def replay_state(
    events: Sequence[PreparedEvent],
    config: SweepConfig,
) -> ResidualFeedbackState:
    adapter = config.adapter()
    state = empty_residual_state()
    for event in events:
        state = update_residual_state(event.base, event.actual, state, adapter)
    return state


def walk_forward_records(
    events: Sequence[PreparedEvent],
    args: Args,
) -> WalkForward:
    """Emit every period under a config selected only from strictly earlier events.

    Selecting one winner over the whole history and then replaying that winner
    across the same history makes every early period's ranking depend on results
    that had not happened yet. Here the config is re-selected on a fixed cadence
    and each re-selection sees only the prefix, so a period's slots are a pure
    function of its own past. Periods before the first selection run on the
    declared warmup config, which is recorded rather than presented as a winner.
    """
    configs = grid(args)
    active = warmup_config(args)
    state = empty_residual_state()
    records: list[dict[str, Any]] = []
    path: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        if is_selection_boundary(index, args):
            active = select_config(events[:index], configs, args)
            path.append(selection_entry(event.period, index, active))
            state = replay_state(events[:index], active)
        records.append(walk_forward_record(event, state, active, args.prefix_cuts))
        state = update_residual_state(event.base, event.actual, state, active.adapter())
    return WalkForward(records=records, selection_path=path, configs_per_selection=len(configs))


def walk_forward_record(
    event: PreparedEvent,
    state: ResidualFeedbackState,
    config: SweepConfig,
    cuts: Sequence[int],
) -> dict[str, Any]:
    adapter = config.adapter()
    augmented = augmented_ranking(
        event.base,
        state,
        adapter=adapter,
        protected_depth=config.protected_depth,
    )
    return {
        "period": event.period,
        "base_top20": list(event.base[:SLOT_SIZE]),
        "augmented_top20": augmented[:SLOT_SIZE],
        "residual_tail_only_top20": residual_adapted_ranking(event.base, state, adapter)[:SLOT_SIZE],
        "underpredicted_top20": underpredicted_top_k(state, k=SLOT_SIZE),
        "actual_numbers": sorted(event.actual),
        "base_prefix_hits": dict(event.base_hits),
        "augmented_prefix_hits": prefix_hits(augmented, set(event.actual), cuts),
        "config": config_payload(config),
    }


def is_selection_boundary(index: int, args: Args) -> bool:
    return index >= args.warmup_events and (index - args.warmup_events) % args.reselect_every == 0


def selection_entry(period_label: str, index: int, config: SweepConfig) -> dict[str, Any]:
    return {
        "effective_from_period": period_label,
        "selected_from_events": index,
        "config": config_payload(config),
    }


def warmup_config(args: Args) -> SweepConfig:
    defaults = ResidualAdapterConfig()
    return SweepConfig(
        protected_depth=args.protected_depths[0],
        decay=defaults.decay,
        add_weight=defaults.add_weight,
        suppress_weight=defaults.suppress_weight,
        hit_weight=defaults.hit_weight,
        top_k=args.top_k,
    )


def out_of_sample_summary(walk: WalkForward, args: Args) -> dict[str, Any]:
    """Honest forward performance: only periods whose config was chosen blind."""
    scored = walk.records[args.warmup_events:]
    if not scored:
        raise ValueError("walk-forward produced no post-warmup periods to score")
    base = summarize_prefix(scored, "base_prefix_hits", args.prefix_cuts)
    augmented = summarize_prefix(scored, "augmented_prefix_hits", args.prefix_cuts)
    return {
        "scored_periods": len(scored),
        "warmup_periods": args.warmup_events,
        "reselect_every": args.reselect_every,
        "selections": len(walk.selection_path),
        "configs_per_selection": walk.configs_per_selection,
        "base_prefix": base,
        "augmented_prefix": augmented,
        "delta": delta_summary(base, augmented),
    }


def build_payload(args: Args) -> dict[str, Any]:
    validation = read_json(args.validation_report)
    if not isinstance(validation, Mapping):
        raise TypeError(f"validation report must be a mapping, got {type(validation).__name__}")
    base_current = current_base_ranking(args.candidate_cache, args.candidate)
    events = parse_events(validation, args.min_events)
    prepared_events = prepare_events(events, args.prefix_cuts)
    sweep_configs = grid(args)
    candidate_cuts = tuple(cut for cut in args.prefix_cuts if cut >= CANDIDATE_CUT_FLOOR)
    protected_cuts = tuple(cut for cut in args.prefix_cuts if cut < CANDIDATE_CUT_FLOOR)
    print(
        f"[residual] nested walk-forward: {len(sweep_configs)} configs, "
        f"{len(events)} events, warmup {args.warmup_events}, reselect every {args.reselect_every}",
        file=sys.stderr,
    )
    walk = walk_forward_records(prepared_events, args)
    walk_forward = out_of_sample_summary(walk, args)
    # The whole-history sweep now serves one legitimate purpose: choosing the
    # config for current_rankings, whose target period is later than every event
    # here. Its deltas are in-sample max-of-N statistics, never forward evidence.
    sweep_rows = [replay_single(prepared_events, cfg, args.prefix_cuts) for cfg in sweep_configs]
    leaderboard = sorted(
        sweep_rows,
        key=lambda row: (
            promotion_gate(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts)["passes"],
            *rank_key_from_objective(row, candidate_cuts, objective=args.objective),
        ),
        reverse=True,
    )
    winner = replay_single(
        prepared_events,
        leaderboard_winner(sweep_rows, args).config,
        args.prefix_cuts,
        include_records=True,
    )
    gate_pass_count = sum(
        1
        for row in sweep_rows
        if promotion_gate(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts)["passes"]
    )
    return {
        "component": "residual_candidate_augmentation",
        "inputs": {
            "validation_report": str(args.validation_report),
            "candidate_cache": str(args.candidate_cache),
            "candidate": args.candidate,
        },
        "config": {
            "objective": args.objective,
            "protected_depths": list(args.protected_depths),
            "decays": list(args.decays),
            "add_weights": list(args.add_weights),
            "suppress_weights": list(args.suppress_weights),
            "hit_weights": list(args.hit_weights),
            "top_k": args.top_k,
            "prefix_cuts": list(args.prefix_cuts),
            "warmup_events": args.warmup_events,
            "reselect_every": args.reselect_every,
        },
        "summary": {
            "event_count": len(events),
            "sweep_size": len(sweep_configs),
            "gate_pass_count": gate_pass_count,
            "walk_forward": walk_forward,
            "selection_path": walk.selection_path,
            "in_sample_winner": row_payload(winner, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts),
            "in_sample_leaderboard": [
                row_payload(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts)
                for row in leaderboard[:20]
            ],
            "in_sample_caveat": (
                "in_sample_winner / in_sample_leaderboard are max-of-N statistics over the "
                "whole event history and are NOT forward evidence. They exist only to choose "
                "the config for current_rankings. Cite summary.walk_forward instead."
            ),
        },
        "experiment_memory": memory_payload(
            winner,
            base_current=base_current,
            args=args,
            walk=walk,
            events=prepared_events,
        ),
    }


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "residual_candidate_augmentation_report.json", payload)
    write_json(args.output_dir / "residual_memory.json", payload["experiment_memory"])
    (args.output_dir / "residual_candidate_augmentation_summary.md").write_text(markdown(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run(args)
    print(json.dumps(payload["summary"]["walk_forward"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
