"""Stage67 - paper-inspired episode/segment lift targets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
from co_data_mingpan.negative_pool_core.common import (
    BuyStrategy,
    Plan,
    bet_summary,
    complete_ranking,
    fushi,
    hit_summary,
    pool_hits,
    ticket_eval,
)
from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
POOL_SIZES = (20, 30, 40)
WINDOWS = (30, 60, 120, 240)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v101_stage67_episode_segment_lift_20260527"


@dataclass(frozen=True)
class Stage67Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class EpisodeSpec:
    name: str
    family: str
    window: int
    top_n: int


class EpisodeCache:
    def __init__(self, history_rows: Sequence[stage61.Draw], period_to_index: Mapping[str, int]) -> None:
        self.history_rows = tuple(history_rows)
        self.period_to_index = dict(period_to_index)
        self._scores: dict[tuple[int, str], dict[int, float]] = {}

    def history_index(self, period: str) -> int:
        if period not in self.period_to_index:
            raise ValueError(f"period missing from history: {period}")
        return self.period_to_index[period]

    def scores(self, *, index: int, row: stage61.Record, spec: EpisodeSpec) -> dict[int, float]:
        key = (int(index), spec.name)
        if key not in self._scores:
            self._scores[key] = _scores_for_spec(self.history_rows, end_index=index, previous=row.temporal.previous_draw, spec=spec)
        return self._scores[key]


def run(config: Stage67Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    cache = EpisodeCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    specs = _specs()
    plans = _plan_matrix(records, specs, cache)
    pool_layer = _pool_layer(records, plans)
    focus_plans = _focus_plans(pool_layer)
    payload = {
        "stage": "stage67_episode_segment_lift",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "frequent_episode_segment_lift_can_target_next_draw_candidates",
        "config": _config_payload(config, specs),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "signal_layer": _signal_layer(records, specs, cache),
        "pool_layer": pool_layer,
        "paper_prior_layer": _paper_prior_layer(records, plans),
        "buy_probe": _buy_probe(records, plans, focus_plans),
        "forward": _forward(config.live_forecast_path, history_rows, specs, cache, focus_plans),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _specs() -> tuple[EpisodeSpec, ...]:
    specs = []
    for window in WINDOWS:
        specs.append(EpisodeSpec(f"pair_lift_w{window}", "pair_lift", window, 16))
        specs.append(EpisodeSpec(f"pair_lift_local_w{window}", "pair_lift_local", window, 16))
        specs.append(EpisodeSpec(f"zone_episode_w{window}", "zone_episode", window, 16))
        specs.append(EpisodeSpec(f"delta_lift_w{window}", "delta_lift", window, 16))
    return tuple(specs)


def _config_payload(config: Stage67Config, specs: Sequence[EpisodeSpec]) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "integration": "after_top10_shadow_rank",
        "windows": list(WINDOWS),
        "specs": [spec.__dict__ for spec in specs],
    }


def _plan_matrix(
    records: Sequence[stage61.Record],
    specs: Sequence[EpisodeSpec],
    cache: EpisodeCache,
) -> dict[str, list[Plan]]:
    rows = {"baseline_positive": [_baseline_plan(row) for row in records]}
    for spec in specs:
        rows[f"{spec.name}_after10"] = [_episode_plan(row, spec, cache) for row in records]
        rows[f"{spec.name}_exclude_after10"] = [_exclude_plan(row, spec, cache) for row in records]
    return rows


def _baseline_plan(row: stage61.Record) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _episode_plan(row: stage61.Record, spec: EpisodeSpec, cache: EpisodeCache) -> Plan:
    candidates = _ranked_candidates(row, spec, cache)
    prefix = tuple(row.state.positive[:10])
    added = tuple(number for number in candidates if number not in set(prefix))
    tail = tuple(number for number in row.state.positive[10:] if number not in set(added))
    ranking = complete_ranking(prefix + added + tail)
    return Plan(spec.name, spec.family, ranking, ranking[:40], ())


def _exclude_plan(row: stage61.Record, spec: EpisodeSpec, cache: EpisodeCache) -> Plan:
    prefix = tuple(row.state.positive[:10])
    blocked = set(_ranked_candidates(row, spec, cache)) - set(prefix)
    tail = tuple(number for number in row.state.positive[10:] if number not in blocked)
    ranking = complete_ranking(prefix + tail)
    return Plan(spec.name, f"{spec.family}_exclude", ranking, ranking[:40], tuple(sorted(blocked)))


def _ranked_candidates(row: stage61.Record, spec: EpisodeSpec, cache: EpisodeCache) -> tuple[int, ...]:
    scores = cache.scores(index=cache.history_index(row.period), row=row, spec=spec)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number))
    return tuple(ranked[: spec.top_n])


def _scores_for_spec(
    history_rows: Sequence[stage61.Draw],
    *,
    end_index: int,
    previous: frozenset[int],
    spec: EpisodeSpec,
) -> dict[int, float]:
    if spec.family == "pair_lift":
        return _pair_lift_scores(history_rows, end_index=end_index, previous=previous, window=spec.window, local_band=None)
    if spec.family == "pair_lift_local":
        return _pair_lift_scores(history_rows, end_index=end_index, previous=previous, window=spec.window, local_band=12)
    if spec.family == "zone_episode":
        return _zone_episode_scores(history_rows, end_index=end_index, previous=previous, window=spec.window)
    if spec.family == "delta_lift":
        return _delta_lift_scores(history_rows, end_index=end_index, previous=previous, window=spec.window, max_delta=20)
    raise ValueError(f"unknown episode family: {spec.family}")


def _pair_lift_scores(
    history_rows: Sequence[stage61.Draw],
    *,
    end_index: int,
    previous: frozenset[int],
    window: int,
    local_band: int | None,
) -> dict[int, float]:
    start = max(1, end_index - window)
    pair_hits: dict[tuple[int, int], int] = {}
    pair_total = {number: 0 for number in stage61.NUMBER_UNIVERSE}
    base_hits = {number: 0 for number in stage61.NUMBER_UNIVERSE}
    periods = 0
    for index in range(start, end_index):
        prev_draw = history_rows[index - 1].numbers
        current = history_rows[index].numbers
        periods += 1
        for number in current:
            base_hits[number] += 1
        for source in prev_draw:
            pair_total[source] += 1
            for target in current:
                if local_band is not None and abs(target - source) > local_band:
                    continue
                key = (source, target)
                pair_hits[key] = pair_hits.get(key, 0) + 1
    return _pair_scores(previous, pair_hits, pair_total, base_hits, periods)


def _pair_scores(
    previous: frozenset[int],
    pair_hits: Mapping[tuple[int, int], int],
    pair_total: Mapping[int, int],
    base_hits: Mapping[int, int],
    periods: int,
) -> dict[int, float]:
    scores = {}
    for target in stage61.NUMBER_UNIVERSE:
        base_prob = _smoothed_prob(base_hits[target], periods, 0.25)
        score = 0.0
        for source in previous:
            conditional = _smoothed_prob(pair_hits.get((source, target), 0), pair_total[source], base_prob)
            score += math.log(max(conditional / max(base_prob, 1e-9), 1e-9))
        scores[target] = score
    return scores


def _zone_episode_scores(
    history_rows: Sequence[stage61.Draw],
    *,
    end_index: int,
    previous: frozenset[int],
    window: int,
) -> dict[int, float]:
    start = max(1, end_index - window)
    event_hits: dict[tuple[str, int], int] = {}
    event_total: dict[str, int] = {}
    base_hits = {number: 0 for number in stage61.NUMBER_UNIVERSE}
    periods = 0
    for index in range(start, end_index):
        events = _zone_events(history_rows[index - 1].numbers)
        current = history_rows[index].numbers
        periods += 1
        for number in current:
            base_hits[number] += 1
        for event in events:
            event_total[event] = event_total.get(event, 0) + 1
            for target in current:
                event_hits[(event, target)] = event_hits.get((event, target), 0) + 1
    scores = {}
    for target in stage61.NUMBER_UNIVERSE:
        base_prob = _smoothed_prob(base_hits[target], periods, 0.25)
        score = 0.0
        for event in _zone_events(previous):
            conditional = _smoothed_prob(event_hits.get((event, target), 0), event_total.get(event, 0), base_prob)
            score += math.log(max(conditional / max(base_prob, 1e-9), 1e-9))
        scores[target] = score
    return scores


def _delta_lift_scores(
    history_rows: Sequence[stage61.Draw],
    *,
    end_index: int,
    previous: frozenset[int],
    window: int,
    max_delta: int,
) -> dict[int, float]:
    start = max(1, end_index - window)
    hits: dict[int, int] = {}
    total: dict[int, int] = {}
    for index in range(start, end_index):
        prev_draw = history_rows[index - 1].numbers
        current = history_rows[index].numbers
        for source in prev_draw:
            for delta in range(-max_delta, max_delta + 1):
                target = source + delta
                if 1 <= target <= 80:
                    total[delta] = total.get(delta, 0) + 1
                    hits[delta] = hits.get(delta, 0) + int(target in current)
    lifts = {delta: _smoothed_prob(hits.get(delta, 0), total.get(delta, 0), 0.25) / 0.25 for delta in total}
    scores = {number: 0.0 for number in stage61.NUMBER_UNIVERSE}
    for source in previous:
        for delta, lift in lifts.items():
            target = source + delta
            if 1 <= target <= 80:
                scores[target] += math.log(max(lift, 1e-9))
    return scores


def _zone_events(numbers: frozenset[int]) -> tuple[str, ...]:
    events = []
    for zone in range(8):
        start = zone * 10 + 1
        count = sum(number in numbers for number in range(start, start + 10))
        bucket = "cold" if count <= 1 else "hot" if count >= 4 else "normal"
        events.append(f"z{zone}_{bucket}")
    return tuple(events)


def _smoothed_prob(hits: int, total: int, prior: float) -> float:
    return (float(hits) + 5.0 * float(prior)) / (float(total) + 5.0) if total else float(prior)


def _signal_layer(records: Sequence[stage61.Record], specs: Sequence[EpisodeSpec], cache: EpisodeCache) -> dict[str, Any]:
    rows = []
    for spec in specs:
        hits = [pool_hits(_ranked_candidates(row, spec, cache)[:10], row.actual) for row in records]
        rows.append({"name": spec.name, "family": spec.family, "hits": hit_summary(hits)})
    rows.sort(key=lambda row: (-float(row["hits"]["avg_hits"]), row["name"]))
    return {"top": rows, "split": _signal_split(records, specs, cache)}


def _signal_split(records: Sequence[stage61.Record], specs: Sequence[EpisodeSpec], cache: EpisodeCache) -> dict[str, Any]:
    split = int(len(records) * TRAIN_FRACTION)
    by_spec = {spec.name: [pool_hits(_ranked_candidates(row, spec, cache)[:10], row.actual) for row in records] for spec in specs}
    best = max(specs, key=lambda spec: stage61._mean(by_spec[spec.name][:split]))
    return {"selected": best.name, "train": hit_summary(by_spec[best.name][:split]), "test": hit_summary(by_spec[best.name][split:])}


def _pool_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    rows = {name: {str(size): [] for size in POOL_SIZES} for name in plans}
    for name, plan_rows in plans.items():
        for row, plan in zip(records, plan_rows):
            for size in POOL_SIZES:
                rows[name][str(size)].append(pool_hits(plan.ranking[:size], row.actual))
    return {"full": _full_pool(rows), "split_validation": _pool_split(rows), "delta_vs_baseline": _pool_deltas(rows)}


def _full_pool(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    return {name: {size: hit_summary(hits) for size, hits in values.items()} for name, values in rows.items()}


def _pool_split(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    split = int(len(next(iter(next(iter(rows.values())).values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split, "by_pool_size": {}}
    for size in tuple(str(value) for value in POOL_SIZES):
        best = max(rows, key=lambda name: stage61._mean(rows[name][size][:split]))
        selected = rows[best][size][split:]
        baseline = rows["baseline_positive"][size][split:]
        out["by_pool_size"][size] = {
            "selected": best,
            "test": hit_summary(selected),
            "baseline_test": hit_summary(baseline),
            "delta_vs_baseline": stage61._delta(selected, baseline),
        }
    return out


def _pool_deltas(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    return {
        name: {size: stage61._delta(hits, rows["baseline_positive"][size]) for size, hits in values.items()}
        for name, values in rows.items()
        if name != "baseline_positive"
    }


def _focus_plans(pool_layer: Mapping[str, Any]) -> tuple[str, ...]:
    names = {"baseline_positive"}
    for row in pool_layer["split_validation"]["by_pool_size"].values():
        names.add(str(row["selected"]))
    for row in _top_pool_deltas(pool_layer["delta_vs_baseline"])[:2]:
        names.add(row["name"])
    return tuple(sorted(names))


def _paper_prior_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    names = ("pair_lift_w240_after10", "pair_lift_w60_after10", "pair_lift_local_w240_after10")
    split = int(len(records) * TRAIN_FRACTION)
    baseline = plans["baseline_positive"]
    out = {}
    for name in names:
        if name not in plans:
            continue
        out[name] = {}
        for size in POOL_SIZES:
            selected_hits = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, plans[name])]
            baseline_hits = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
            out[name][str(size)] = {
                "test": hit_summary(selected_hits[split:]),
                "baseline_test": hit_summary(baseline_hits[split:]),
                "delta_vs_baseline": stage61._delta(selected_hits[split:], baseline_hits[split:]),
            }
    return out


def _buy_probe(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]], focus_plans: Sequence[str]) -> dict[str, Any]:
    strategies = (
        BuyStrategy("xuan5_fushi_top12", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:12], k=5)),
        BuyStrategy("xuan5_wheel12_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=4)),
    )
    rows = {}
    for plan_name in focus_plans:
        for strategy in strategies:
            key = f"{plan_name}::{strategy.name}"
            rows[key] = [ticket_eval(tickets=strategy.build(plan), actual=row.actual, play=strategy.play) for row, plan in zip(records, plans[plan_name])]
    split = int(len(records) * TRAIN_FRACTION)
    scored = [{"key": key, "test": bet_summary(values[split:])} for key, values in rows.items()]
    scored.sort(key=lambda row: (-float(row["test"]["roi"]), -float(row["test"]["avg_best_hits"]), row["key"]))
    return {"evaluated_plans": list(focus_plans), "top_test_roi": scored}


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    specs: Sequence[EpisodeSpec],
    cache: EpisodeCache,
    focus_plans: Sequence[str],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    index = len(history_rows)
    selected = _forward_specs(specs, focus_plans)
    return {
        "target_period": row.period,
        "episode_candidates": {spec.name: list(_ranked_forward(row, spec, cache, index)) for spec in selected},
    }


def _forward_record(live: Mapping[str, Any], history_rows: Sequence[stage61.Draw]) -> stage61.Record:
    top_k = tuple(live.get("top_k") or [])
    return stage61.Record(
        period=str(live.get("period")),
        actual=frozenset(),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61._forward_context(history_rows),
    )


def _forward_specs(specs: Sequence[EpisodeSpec], focus_plans: Sequence[str]) -> tuple[EpisodeSpec, ...]:
    names = {_spec_name_from_plan(name) for name in focus_plans if name != "baseline_positive"}
    selected = [spec for spec in specs if spec.name in names]
    return tuple(selected[:4] or specs[:4])


def _spec_name_from_plan(plan_name: str) -> str:
    return plan_name.replace("_exclude_after10", "").replace("_after10", "")


def _ranked_forward(row: stage61.Record, spec: EpisodeSpec, cache: EpisodeCache, index: int) -> tuple[int, ...]:
    scores = _scores_for_spec(cache.history_rows, end_index=index, previous=row.temporal.previous_draw, spec=spec)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number))
    return tuple(ranked[: spec.top_n])


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    selected = {}
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        if float(row["delta_vs_baseline"]["mean_diff"]) > 0:
            selected[size] = row["selected"]
    return {
        "production_allowed": False,
        "shadow_pool_candidates": selected,
        "recommendation": "pair_lift_is_promising_for_shadow_pool30_but_needs_rolling_gate",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage67_episode_segment_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage67_episode_segment_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage67 - Episode Segment Lift",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        "",
        "## Signal Split",
        "",
        f"- selected: `{payload['signal_layer']['split']['selected']}`",
        f"- test avg: `{payload['signal_layer']['split']['test']['avg_hits']:.3f}`",
        "",
        "## Pool Split",
        "",
        "| pool | selected | test avg | baseline avg | delta |",
        "|---|---|---:|---:|---:|",
    ]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        lines.append(f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | {row['baseline_test']['avg_hits']:.3f} | {delta:+.3f} |")
    lines.extend(["", "## Top Signals", ""])
    for row in payload["signal_layer"]["top"][:10]:
        lines.append(f"- `{row['name']}` avg `{row['hits']['avg_hits']:.3f}`, ge4 `{row['hits']['ge4']}`, max `{row['hits']['max']}`")
    lines.extend(["", "## Top Full Pool Deltas", ""])
    for row in _top_pool_deltas(payload["pool_layer"]["delta_vs_baseline"])[:10]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, left `{row['left_better']}`, right `{row['right_better']}`")
    lines.extend(["", "## Paper Prior Candidates", ""])
    for name, by_size in payload["paper_prior_layer"].items():
        for size, row in by_size.items():
            delta = float(row["delta_vs_baseline"]["mean_diff"])
            lines.append(f"- `{name}::pool{size}` test `{row['test']['avg_hits']:.3f}` vs `{row['baseline_test']['avg_hits']:.3f}`, delta `{delta:+.3f}`")
    lines.extend(["", "## Buy Probe", ""])
    for row in payload["buy_probe"]["top_test_roi"][:8]:
        test = row["test"]
        lines.append(f"- `{row['key']}` ROI `{test['roi']:.3f}`, avg `{test['avg_best_hits']:.3f}`, hit4+ `{test['hit4plus_count']}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    for name, values in payload["forward"]["episode_candidates"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    return "\n".join(lines) + "\n"


def _top_pool_deltas(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for name, by_size in rows.items():
        for size, delta in by_size.items():
            out.append({
                "name": name,
                "key": f"{name}::pool{size}",
                "delta": float(delta["mean_diff"]),
                "left_better": int(delta["left_better"]),
                "right_better": int(delta["right_better"]),
            })
    return sorted(out, key=lambda row: (-row["delta"], row["key"]))


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage67Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage67Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage67] pool split:")
    for size, row in result["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        print(f"  pool{size}: {row['selected']} delta={delta:+.3f}")
