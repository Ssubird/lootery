"""Native-only latest reference report."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Mapping, Sequence

from co_data_mingpan.config import AppConfig
from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.data.repositories import PredictDataRepository
from co_data_mingpan.fusion.metrics import ticket_metric
from co_data_mingpan.fusion.three_lines import data_scope, target_block
from co_data_mingpan.sources.native import mingpan_scores_for_target, ranked_numbers, residual_attention_scores


RECENT_WINDOWS = (12, 40, 100)
OFFSET_RADIUS = 2


def build_native_latest_report(config: AppConfig) -> dict[str, Any]:
    rows = PredictDataRepository(config.paths.predict_data).rows()
    history = [row for row in rows[:-1] if row.get("numbers")]
    target = rows[-1]
    actual = actual_map(history)
    mingpan_rank = ranked_numbers(mingpan_scores_for_target(target, history))
    frequency_ranked = frequency_rank(history)
    offset_ranked = offset_rank(history[-1])
    fusion_ranked = fused_rank((mingpan_rank, frequency_ranked, offset_ranked), (1.0, 0.8, 0.45))
    residual_ranked = residual_rank(fusion_ranked)
    lines = [
        ticket_payload("命盘线", "native_mingpan", mingpan_rank, walk_forward_mingpan(history), actual),
        frequency_line(history, frequency_ranked, actual),
        offset_line(history, offset_ranked, actual),
        ticket_payload("本地融合参考线", "native_mingpan_frequency_offset_fusion", fusion_ranked, walk_forward_fusion(history), actual),
        native_residual_line(residual_ranked, walk_forward_residual(history), actual),
    ]
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "native_latest_reference",
        "target": dict(target_block(config)),
        "data_scope": data_scope(config),
        "freshness_note": "Archive three-line and codex Stage2 reports were stale; this report excludes those current sources.",
        "lines": lines,
    }


def write_native_latest_report(config: AppConfig, report: Mapping[str, Any]) -> dict[str, str]:
    out_dir = config.paths.reports_dir / "daily_keno8"
    json_path = out_dir / "keno8_native_latest_reference.json"
    md_path = out_dir / "keno8_native_latest_reference.md"
    write_json(json_path, dict(report))
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}


def frequency_line(
    history: Sequence[Mapping[str, Any]],
    ranked: Sequence[int],
    actual: Mapping[str, frozenset[int]],
) -> dict[str, Any]:
    tickets = walk_forward_frequency(history)
    return ticket_payload("近期开奖频率线", "native_recent_frequency", ranked, tickets, actual)


def offset_line(
    history: Sequence[Mapping[str, Any]],
    ranked: Sequence[int],
    actual: Mapping[str, frozenset[int]],
) -> dict[str, Any]:
    tickets = walk_forward_offset(history)
    return ticket_payload("最近开奖±2偏移线", "native_last_draw_offset", ranked, tickets, actual)


def native_residual_line(
    ranked: Sequence[int],
    tickets: Mapping[str, Sequence[int]],
    actual: Mapping[str, frozenset[int]],
) -> dict[str, Any]:
    return {
        "label": "命盘残差±1/±2参考线",
        "source": "native_residual_reference",
        "pool12": list(ranked[:12]),
        "pool10": list(ranked[:10]),
        "pick5": list(ranked[:5]),
        "metric": recent_metric(tickets, actual, 40),
    }


def ticket_payload(
    label: str,
    source: str,
    ranked: Sequence[int],
    tickets: Mapping[str, Sequence[int]],
    actual: Mapping[str, frozenset[int]],
) -> dict[str, Any]:
    return {
        "label": label,
        "source": source,
        "pool12": list(ranked[:12]),
        "pool10": list(ranked[:10]),
        "pick5": list(ranked[:5]),
        "metric": recent_metric(tickets, actual, 40),
    }


def walk_forward_frequency(history: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, ...]]:
    tickets = {}
    for index in range(max(RECENT_WINDOWS), len(history)):
        rows = history[:index]
        target = history[index]
        tickets[str(target["period"])] = frequency_rank(rows)[:12]
    return tickets


def walk_forward_mingpan(history: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, ...]]:
    tickets = {}
    for index in range(1, len(history)):
        target = history[index]
        ranked = ranked_numbers(mingpan_scores_for_target(target, history[:index]))
        tickets[str(target["period"])] = ranked[:12]
    return tickets


def walk_forward_fusion(history: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, ...]]:
    tickets = {}
    for index in range(max(RECENT_WINDOWS), len(history)):
        target = history[index]
        mingpan = ranked_numbers(mingpan_scores_for_target(target, history[:index]))
        freq = frequency_rank(history[:index])
        offset = offset_rank(history[index - 1])
        tickets[str(target["period"])] = fused_rank((mingpan, freq, offset), (1.0, 0.8, 0.45))[:12]
    return tickets


def walk_forward_residual(history: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, ...]]:
    return {period: residual_rank(ranked)[:12] for period, ranked in walk_forward_fusion(history).items()}


def frequency_rank(history: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    scores = {number: 0.0 for number in all_numbers()}
    for index, row in enumerate(history):
        distance = len(history) - index
        for window in RECENT_WINDOWS:
            if distance <= window:
                for number in row["numbers"]:
                    scores[int(number)] += 1.0 / window
    return tuple(sorted(all_numbers(), key=lambda number: (-scores[number], number)))


def walk_forward_offset(history: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, ...]]:
    return {
        str(history[index]["period"]): offset_rank(history[index - 1])[:12]
        for index in range(1, len(history))
    }


def offset_rank(row: Mapping[str, Any]) -> tuple[int, ...]:
    scores = Counter()
    for number in row["numbers"]:
        for offset in range(-OFFSET_RADIUS, OFFSET_RADIUS + 1):
            candidate = int(number) + offset
            if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER:
                scores[candidate] += OFFSET_RADIUS + 1 - abs(offset)
    return tuple(sorted(all_numbers(), key=lambda number: (-scores[number], number)))


def fused_rank(ranks: Sequence[Sequence[int]], weights: Sequence[float]) -> tuple[int, ...]:
    scores = {number: 0.0 for number in all_numbers()}
    for ranked, weight in zip(ranks, weights):
        for index, number in enumerate(ranked, start=1):
            scores[int(number)] += weight * (KENO8_MAX_NUMBER - index + 1)
    return tuple(sorted(all_numbers(), key=lambda number: (-scores[number], number)))


def residual_rank(base_rank: Sequence[int]) -> tuple[int, ...]:
    scores = residual_attention_scores({number: float(KENO8_MAX_NUMBER - rank) for rank, number in enumerate(base_rank)})
    return ranked_numbers(scores)


def actual_map(history: Sequence[Mapping[str, Any]]) -> dict[str, frozenset[int]]:
    return {str(row["period"]): frozenset(int(number) for number in row["numbers"]) for row in history}


def recent_metric(
    tickets: Mapping[str, Sequence[int]],
    actual: Mapping[str, frozenset[int]],
    window: int,
) -> dict[str, Any]:
    periods = sorted(set(tickets) & set(actual), key=int)[-window:]
    return ticket_metric({period: tickets[period] for period in periods}, {period: actual[period] for period in periods})


def format_markdown(report: Mapping[str, Any]) -> str:
    target = report["target"]
    lines = [
        "# Keno8 Native Latest Reference",
        "",
        f"- target: {target.get('period')} / {target.get('date')}",
        f"- generated_at: {report['generated_at']}",
        f"- mode: {report['mode']}",
        f"- note: {report['freshness_note']}",
        "",
        "| line | pool12 | pool10 | pick5 | metric |",
        "|---|---|---|---|---:|",
    ]
    for row in report["lines"]:
        lines.append(
            f"| {row['label']} | {nums(row['pool12'])} | {nums(row['pool10'])} | {nums(row['pick5'])} | {metric(row['metric'])} |"
        )
    return "\n".join(lines).rstrip() + "\n"


def nums(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def metric(row: Mapping[str, Any]) -> str:
    return " ".join(f"{key}={row[key]}" for key in ("avg", "ge5", "ge4", "zero", "min", "max") if key in row)


def all_numbers() -> range:
    return range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)
