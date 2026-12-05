#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reporting helpers for mingpan lottery analysis."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


from collections import Counter
from typing import Any, Dict, List, Sequence

from mingpan_data_utils import ELEMENT_BY_TAIL, PARITY_DIVISOR, SIZE_SPLIT, TAIL_COUNT, zone
from mingpan_scoring import ScoreContext


def structure_summary(numbers: Sequence[int]) -> Dict[str, Dict[str, int]]:
    zones = Counter(zone(number) for number in numbers)
    parity = Counter("odd" if number % PARITY_DIVISOR else "even" for number in numbers)
    size = Counter("small" if number <= SIZE_SPLIT else "big" for number in numbers)
    elements = Counter(ELEMENT_BY_TAIL[number % TAIL_COUNT] for number in numbers)
    tails = Counter(str(number % TAIL_COUNT) for number in numbers)
    return {
        "zones": dict(sorted(zones.items())),
        "parity": dict(sorted(parity.items())),
        "size": dict(sorted(size.items())),
        "elements": dict(sorted(elements.items())),
        "tails": dict(sorted(tails.items())),
    }


def number_reasons(number: int, ctx: ScoreContext, roles: Dict[int, List[str]]) -> List[str]:
    reasons = [f"role={','.join(roles.get(number, ['ranked']))}"]
    if ctx.same_chart_freq[number]:
        reasons.append(f"same_chart={ctx.same_chart_freq[number]}")
    if ctx.same_mutagen_freq[number]:
        reasons.append(f"same_mutagen={ctx.same_mutagen_freq[number]}")
    if ctx.recent_freq[number]:
        reasons.append(f"recent30={ctx.recent_freq[number]}")
    if ctx.mid_freq[number]:
        reasons.append(f"mid60={ctx.mid_freq[number]}")
    if ctx.long_freq[number]:
        reasons.append(f"long200={ctx.long_freq[number]}")
    if number % TAIL_COUNT in ctx.primary_tails:
        reasons.append(f"primary_tail={number % TAIL_COUNT}")
    if number % TAIL_COUNT in ctx.drift_tails:
        reasons.append(f"drift_tail={number % TAIL_COUNT}")
    theory_score = ctx.theory_tail_scores[number % TAIL_COUNT]
    if theory_score > 0:
        reasons.append(f"theory_tail={number % TAIL_COUNT}:{theory_score:.3f}")
    meihua_score = ctx.meihua_tail_scores[number % TAIL_COUNT]
    if meihua_score > 0:
        reasons.append(f"meihua_tail={number % TAIL_COUNT}:{meihua_score:.3f}")
    reasons.append(f"omit={ctx.omissions[number]}")
    return reasons


def format_markdown(result: Dict[str, Any]) -> str:
    target = result["target"]
    tail = result["tail_analysis"]
    lines = [
        f"# {result['game']} 命盘预测分析",
        "",
        f"- 目标期: {target['period']} ({target.get('date')})",
        f"- 干支: {target.get('chineseDate')}",
        f"- 历史样本: {result['history_count']} 期",
        f"- 同盘样本: {result['same_chart_count']} 期",
        f"- 同四化样本: {result['same_mutagen_count']} 期",
        f"- 呼吸态: {result['breathing_state']}",
        f"- 主尾: {tail['primary_tails']} / 漂移尾: {tail['drift_tails']} ({tail['drift_ratio']})",
        f"- 理论标签: {result['theory_analysis']['tag_count']} 个",
        f"- 梅花标签: {result['meihua_analysis']['tag_count']} 个",
        "",
        f"核心胆号: {result['core_numbers']}",
        f"15码池: {result['pool15']}",
        f"备选池: {result['backup_pool']}",
    ]
    append_play_lines(lines, result)
    append_structure(lines, result)
    append_parameter_notes(lines)
    append_reasons(lines, result)
    return "\n".join(lines) + "\n"


def append_play_lines(lines: List[str], result: Dict[str, Any]) -> None:
    play = result["play_suggestions"]
    dantuo = play["dantuo"]
    lines.extend([
        f"5码: {play['pick5']['numbers']}",
        f"3胆5拖: 胆 {dantuo['dan']} / 拖 {dantuo['tuo']}",
        f"胆拖展开: {dantuo['tickets']}",
    ])


def append_structure(lines: List[str], result: Dict[str, Any]) -> None:
    lines.extend([
        "",
        "## 结构分布",
        f"- 分区: {result['structure']['zones']}",
        f"- 奇偶: {result['structure']['parity']}",
        f"- 大小: {result['structure']['size']}",
        f"- 五行: {result['structure']['elements']}",
        f"- 尾数: {result['structure']['tails']}",
        "",
    ])


def append_parameter_notes(lines: List[str]) -> None:
    lines.extend([
        "## 参数和计算方式",
        "",
        "| 参数/指标 | 含义 | 计算方式 |",
        "|---|---|---|",
        "| history_count | 可用历史样本 | 目标期之前已有开奖号的期数 |",
        "| same_chart_count | 同盘样本 | 日干支和时干支同时匹配目标盘的历史期数 |",
        "| same_mutagen_count | 同四化样本 | 历史日/时四化星与目标日/时四化星有交集的期数 |",
        "| recent30/mid60/long200 | 热度特征 | 最近30/60/200期内号码出现次数 |",
        "| omit | 遗漏 | 距离该号码最近一次出现的期数 |",
        "| primary_tail | 主尾 | 目标四化星在历史中对应尾数 lift 更高的尾数 |",
        "| drift_tail | 漂移尾 | 主尾之外保留20%-30%权重的补偿尾数 |",
        "| theory_tail | 理论尾 | 紫微斗数全盘规则标签计算出的尾数 lift |",
        "| meihua_tail | 梅花尾 | 梅花易数标签计算出的尾数 lift |",
        "| 3胆5拖 | 胆拖票 | 固定3个胆码，从5个拖码里任选2个，展开 C(5,2)=10 注 |",
        "| 收益 | 本报告不直接计算 | 收益在融合总报告按 payout - cost 与 payout / cost 计算 |",
        "",
        "## 号码理由",
    ])


def append_reasons(lines: List[str], result: Dict[str, Any]) -> None:
    for number, reasons in result["number_reasons"].items():
        lines.append(f"- {number}: {'; '.join(reasons)}")
    if result["actual_hits"]:
        lines.extend(["", f"实际命中: {result['actual_hits']}", f"核心命中: {result['core_hits']}"])
    if result.get("play_hits"):
        append_play_hits(lines, result["play_hits"])


def append_play_hits(lines: List[str], hits: Dict[str, Any]) -> None:
    lines.extend([
        f"5码命中: {hits['pick5_hit_count']} {hits['pick5_hits']}",
        f"胆拖胆命中: {hits['dantuo_dan_hits']}",
        f"胆拖拖命中: {hits['dantuo_tuo_hits']}",
        f"胆拖最佳展开命中: {hits['dantuo_best_ticket_hit_count']} {hits['dantuo_best_tickets']}",
    ])
