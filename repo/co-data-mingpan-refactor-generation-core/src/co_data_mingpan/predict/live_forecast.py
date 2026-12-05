"""Live-forecast module: forward prediction for the latest unsettled period.

把 daily prediction report 里的四线 pool12 转成“Top-10 候选 + 5 张主推”。
结果，对齐到 target.period（例如 2026131）。

为什么需要这个模块：
- 历史 verifier/portfolio 报告是 walk-forward OOS 产物，最后一期停在
  2026128（有 ground truth 才能训练 GBM verifier）。
- 用户在 dashboard 看到的应当是 target.period 的最新预测，不是 3 期前的回测。
- 上游派生产物重拟合成本较高，且对未开奖期天然缺标签。
- 折中方案：用透明启发式验证器，对当前未开奖期实时打分候选票。

与历史 verifier/portfolio 的关系：
- 历史报告 = “历史 240 期 OOS 验证”（验证用 / 历史诚信展示）
- live_forecast = "目标期 P 的实时预测"（dashboard 展示 / 用户决策依据）
- 两者并存，不互相替代。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.domain.selection import PRODUCTION_MAX_SHARED_NUMBERS

POOL12_SIZE = 12
TICKET_SIZE = 5
DEFAULT_MAX_MAIN = 5
DEFAULT_MAX_EXPLORATION = 2
DEFAULT_CROSS_BONUS = 0.5
CONSENSUS_THRESHOLD = 3
TOP_K_CANDIDATES = 10


@dataclass(frozen=True)
class LiveForecastConfig:
    daily_report_path: Path
    output_path: Path
    max_main_tickets: int = DEFAULT_MAX_MAIN
    max_exploration_tickets: int = DEFAULT_MAX_EXPLORATION
    max_shared_numbers: int = PRODUCTION_MAX_SHARED_NUMBERS
    cross_line_consensus_bonus: float = DEFAULT_CROSS_BONUS


@dataclass(frozen=True)
class Line:
    key: str
    label: str
    pool12: tuple[int, ...]
    pick5: tuple[int, ...]
    source_note: str


def build_live_forecast(config: LiveForecastConfig) -> dict[str, Any]:
    daily = json.loads(config.daily_report_path.read_text(encoding="utf-8"))
    target_period = str((daily.get("target") or {}).get("period") or "")
    if not target_period:
        raise ValueError("daily_prediction_report missing target.period")
    lines = collect_lines(daily)
    if len(lines) < 3:
        raise ValueError(f"need >=3 lines for live forecast, got {len(lines)}")
    candidates = generate_candidates(lines)
    scored = [
        {**candidate, **score_ticket(candidate["ticket"], lines, config.cross_line_consensus_bonus)}
        for candidate in candidates
    ]
    scored.sort(key=lambda row: row["score"], reverse=True)
    top_k = scored[:TOP_K_CANDIDATES]
    # 去重号门控要在完整候选集上搜索：前 10 名只覆盖十几个号码，凑不出发散组合。
    main = select_diverse_subset(scored, config.max_main_tickets, config.max_shared_numbers)
    remaining = [row for row in scored if not _is_in(row, main)]
    exploration = select_diverse_subset(remaining, config.max_exploration_tickets, config.max_shared_numbers)
    return {
        "schema_version": "1.0",
        "kind": "live_forecast",
        "period": target_period,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "lines_used": [{"key": line.key, "label": line.label} for line in lines],
        "candidate_pool_size": len(candidates),
        "top_k": _strip(top_k),
        "main": _strip(main),
        "exploration": _strip(exploration),
        "methodology": {
            "verifier": "heuristic_rank_weight_with_cross_line_bonus",
            "candidate_policies": sorted({row["source_layer"] for row in candidates}),
            "diversity_gate": f"两注共享号码 <= {config.max_shared_numbers}",
            "cross_line_consensus_bonus": config.cross_line_consensus_bonus,
            "consensus_threshold": CONSENSUS_THRESHOLD,
            "note": (
                "Heuristic verifier, NOT a trained GBM. Score = mean rank-weight across lines "
                "+ bonus for numbers appearing in >=3 lines pool12. Historical OOS reports remain "
                "the historical validation source."
            ),
        },
    }


def collect_lines(daily: Mapping[str, Any]) -> list[Line]:
    lines: list[Line] = []
    for entry in daily.get("three_lines") or []:
        lines.append(_make_line(entry, key=entry.get("key", "line"), label=entry.get("label", entry.get("key", "line")),
                                source_note=str(entry.get("source") or entry.get("method") or "three_line")))
    for entry in daily.get("experiment_lines") or []:
        if entry.get("source") != "residual_attention":
            continue
        ticket = entry.get("ticket") or {}
        lines.append(Line(
            key="residual",
            label="残差线",
            pool12=tuple(int(n) for n in (ticket.get("pool12") or [])[:POOL12_SIZE]),
            pick5=tuple(int(n) for n in (ticket.get("pick5") or [])[:TICKET_SIZE]),
            source_note=str(entry.get("source_note") or "residual_attention_ml"),
        ))
    return [line for line in lines if len(line.pool12) >= TICKET_SIZE and len(line.pick5) == TICKET_SIZE]


def _make_line(entry: Mapping[str, Any], *, key: str, label: str, source_note: str) -> Line:
    pool12 = tuple(int(n) for n in (entry.get("pool12") or [])[:POOL12_SIZE])
    pick5 = tuple(int(n) for n in (entry.get("pick5") or [])[:TICKET_SIZE])
    return Line(key=key, label=label, pool12=pool12, pick5=pick5, source_note=source_note)


def generate_candidates(lines: Sequence[Line]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()

    def add(ticket: Sequence[int], *, source_layer: str, rationale: str) -> None:
        sig = tuple(sorted(int(n) for n in ticket))
        if len(sig) != TICKET_SIZE or sig in seen:
            return
        seen.add(sig)
        candidates.append({"ticket": list(sig), "source_layer": source_layer, "rationale": rationale})

    consensus_counter = _consensus_counter(lines)
    sorted_consensus = sorted(consensus_counter.items(), key=lambda kv: (-kv[1], kv[0]))

    for line in lines:
        add(line.pick5, source_layer=f"{line.key}_raw_top5", rationale=f"{line.label} 原始 pick5")

    cross_top5 = [num for num, _ in sorted_consensus[:TICKET_SIZE]]
    if len(cross_top5) == TICKET_SIZE:
        add(cross_top5, source_layer="cross_consensus_top5", rationale="跨线共识 top5")

    pairs_anchor = _anchor_pair_ticket(lines, sorted_consensus)
    if pairs_anchor:
        add(pairs_anchor, source_layer="anchor_pair_plus_lines", rationale="跨线 top-pair + 各线高位补 3")

    for line in lines:
        base = list(line.pick5[:4])
        for num, _count in sorted_consensus:
            if num not in base:
                base.append(num)
                break
        add(base, source_layer=f"{line.key}_top4_consensus_fill1", rationale=f"{line.label} 前 4 + 跨线 consensus 补 1")

    for line in lines:
        base = list(line.pick5[:3])
        for num, _count in sorted_consensus:
            if num not in base and len(base) < TICKET_SIZE:
                base.append(num)
        add(base, source_layer=f"{line.key}_top3_consensus_fill2", rationale=f"{line.label} 前 3 + 跨线 consensus 补 2")

    return candidates


def _consensus_counter(lines: Sequence[Line]) -> dict[int, int]:
    counter: dict[int, int] = {}
    for line in lines:
        for num in line.pool12:
            counter[num] = counter.get(num, 0) + 1
    return counter


def _anchor_pair_ticket(lines: Sequence[Line], sorted_consensus: Sequence[tuple[int, int]]) -> list[int] | None:
    if len(sorted_consensus) < 2:
        return None
    anchor = [sorted_consensus[0][0], sorted_consensus[1][0]]
    fill: list[int] = []
    for line in lines:
        for num in line.pool12:
            if num not in anchor and num not in fill:
                fill.append(num)
                break
        if len(fill) >= TICKET_SIZE - 2:
            break
    if len(fill) < TICKET_SIZE - 2:
        return None
    return anchor + fill[: TICKET_SIZE - 2]


def score_ticket(ticket: Sequence[int], lines: Sequence[Line], cross_bonus: float) -> dict[str, Any]:
    base = 0.0
    appearances_per_num: list[int] = []
    for num in ticket:
        appearances = 0
        for line in lines:
            if num in line.pool12:
                rank = list(line.pool12).index(num)
                base += (POOL12_SIZE - rank) / POOL12_SIZE
                appearances += 1
        appearances_per_num.append(appearances)
        if appearances >= CONSENSUS_THRESHOLD:
            base += cross_bonus
    raw_max = TICKET_SIZE * (len(lines) + cross_bonus)
    score = base / raw_max if raw_max > 0 else 0.0
    consensus3plus = sum(1 for count in appearances_per_num if count >= CONSENSUS_THRESHOLD)
    cross_avg = sum(appearances_per_num) / len(appearances_per_num) if appearances_per_num else 0.0
    return {
        "score": round(score, 6),
        "consensus_3plus_count": consensus3plus,
        "cross_line_avg": round(cross_avg, 3),
    }


def select_diverse_subset(
    rows: Sequence[Mapping[str, Any]],
    max_size: int,
    max_shared: int,
) -> list[dict[str, Any]]:
    """按既有分数顺序收票，任意两注共享号码不超过 ``max_shared``。

    共享号码越少，"至少中一注"的概率越高（iid 下 P 在互不共号时取上界）。
    """
    selected: list[dict[str, Any]] = []
    for row in rows:
        if len(selected) >= max_size:
            break
        ticket = set(row["ticket"])
        if any(len(ticket & set(chosen["ticket"])) > max_shared for chosen in selected):
            continue
        selected.append(dict(row))
    return selected


def _is_in(row: Mapping[str, Any], collection: Sequence[Mapping[str, Any]]) -> bool:
    key = tuple(sorted(int(n) for n in row["ticket"]))
    return any(tuple(sorted(int(n) for n in entry["ticket"])) == key for entry in collection)


def _strip(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "ticket": list(row["ticket"]),
            "score": row["score"],
            "source_layer": row["source_layer"],
            "rationale": row.get("rationale", ""),
            "consensus_3plus_count": row.get("consensus_3plus_count", 0),
            "cross_line_avg": row.get("cross_line_avg", 0.0),
        }
        for row in rows
    ]


def write_live_forecast(payload: Mapping[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
