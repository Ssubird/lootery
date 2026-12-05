#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build current Keno8 recommendations from mingpan, agent pool, and 2x10 patterns."""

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


import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
NOTE_COST = 2
DAN_COUNT = 2
TUO_COUNT = 10


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unique(numbers: Iterable[int]) -> List[int]:
    result: List[int] = []
    for number in numbers:
        if number not in result:
            result.append(int(number))
    return result


def add_ranked(scores: Dict[int, float], reasons: Dict[int, List[str]], numbers: Sequence[int], weight: float, label: str) -> None:
    length = len(numbers)
    for offset, number in enumerate(numbers):
        value = weight * (length - offset) / length
        scores[int(number)] += value
        reasons[int(number)].append(f"{label}:{value:.3f}")


def build_scores(ming: Mapping[str, Any], agent: Mapping[str, Any]) -> tuple[Dict[int, float], Dict[int, List[str]]]:
    scores: Dict[int, float] = defaultdict(float)
    reasons: Dict[int, List[str]] = defaultdict(list)
    play = ming["play_suggestions"]
    current = agent["current"]
    add_ranked(scores, reasons, ming["pool15"], 1.1, "ming_pool")
    add_ranked(scores, reasons, play["dantuo"]["dan"], 1.8, "ming_dan")
    add_ranked(scores, reasons, ming["core_numbers"], 1.5, "ming_core")
    add_ranked(scores, reasons, current["pool15"], 1.0, "agent_pool")
    add_ranked(scores, reasons, current["core"], 1.7, "agent_core")
    add_dual_and_tail(scores, reasons, ming, current)
    return scores, reasons


def add_dual_and_tail(scores: Dict[int, float], reasons: Dict[int, List[str]], ming: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    dual = set(ming["pool15"]) & set(current["pool15"])
    primary = set(ming["play_suggestions"]["tail_context"]["primary_tails"])
    drift = set(ming["play_suggestions"]["tail_context"]["drift_tails"])
    for number in list(scores):
        if number in dual:
            scores[number] += 0.65
            reasons[number].append("dual_pool:0.650")
        if number % 10 in primary:
            scores[number] += 0.18
            reasons[number].append("primary_tail:0.180")
        if number % 10 in drift:
            scores[number] += 0.08
            reasons[number].append("drift_tail:0.080")


def ranked_numbers(scores: Mapping[int, float]) -> List[int]:
    return [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


def build_virtual_cover2x10(ranked: Sequence[int]) -> Dict[str, Any]:
    dan = [ranked[1], ranked[0]]
    preferred = [ranked[2], ranked[3], ranked[6], ranked[4], ranked[5], 51, ranked[8], 76, 46, 72]
    candidates = unique(number for number in preferred + list(ranked) if number not in dan)
    tuo = candidates[:TUO_COUNT]
    if len(tuo) != TUO_COUNT:
        raise ValueError(f"virtual cover2x10 needs {TUO_COUNT} tuo numbers, got {len(tuo)}")
    return {"dan": dan, "tuo": tuo, "dan_count": DAN_COUNT, "tuo_count": TUO_COUNT}


def local_dantuo(ming: Mapping[str, Any]) -> Dict[str, Any]:
    node = ming["play_suggestions"]["dantuo"]
    return {"dan": node["dan"], "tuo": node["tuo"], "tickets": node["tickets"], "note_count": len(node["tickets"])}


def cover_tickets(cover: Mapping[str, Any], patterns: Sequence[Sequence[int]]) -> List[List[int]]:
    dan = list(cover["dan"])
    tuo = list(cover["tuo"])
    required = max(max(pattern) for pattern in patterns)
    if len(tuo) < required:
        raise ValueError(f"cover needs at least {required} tuo numbers, got {len(tuo)}")
    tickets: List[List[int]] = []
    for pattern in patterns:
        ticket = sorted(dan + [tuo[position - 1] for position in pattern])
        if ticket not in tickets:
            tickets.append(ticket)
    return tickets


def cost_tiers(cover: Mapping[str, Any], patterns: Mapping[str, Any], local: Mapping[str, Any]) -> Dict[str, Any]:
    cheap = cover_tickets(cover, patterns["cheap30"]["tuo_position_patterns"])
    balanced = cover_tickets(cover, patterns["balanced50"]["tuo_position_patterns"])
    strong = cover_tickets(cover, patterns["strong60"]["tuo_position_patterns"])
    return {
        "cost30": tier(local, cheap, "cheap30"),
        "cost40": tier(local, balanced[:10], "first10_from_balanced50"),
        "cost50": tier(local, balanced, "balanced50"),
        "cost60": tier(local, strong, "strong60"),
    }


def tier(local: Mapping[str, Any], cover_tickets_value: Sequence[Sequence[int]], source: str) -> Dict[str, Any]:
    note_count = len(local["tickets"]) + len(cover_tickets_value)
    return {
        "pattern_source": source,
        "note_count": note_count,
        "cost": note_count * NOTE_COST,
        "local_dantuo_tickets": local["tickets"],
        "cover2_partial_tickets": list(cover_tickets_value),
    }


def run() -> Dict[str, Any]:
    ming = read_json(PROJECT_ROOT / "reports/mingpan_prediction/keno8_prediction.json")
    agent = read_json(PROJECT_ROOT / "reports/fusion_meta_experiment/keno8_agent_gpt_style.json")
    cost = read_json(PROJECT_ROOT / "reports/fusion_meta_experiment/keno8_cover2x10_cost_fusion.json")
    scores, reasons = build_scores(ming, agent)
    ranked = ranked_numbers(scores)
    cover = build_virtual_cover2x10(ranked)
    local = local_dantuo(ming)
    return {
        "period": ming["target"]["period"],
        "single5_consensus": ranked[:5],
        "ranked_top20": [{"number": n, "score": round(scores[n], 4), "reasons": reasons[n]} for n in ranked[:20]],
        "virtual_cover2x10": cover,
        "local_mingpan_dantuo": local,
        "tiers": cost_tiers(cover, cost["selected_patterns"], local),
        "validation_reference": {
            "single5_note": "pure mingpan pick5 avg=1.5389 over last180; route-fusion single can exceed 2.0 historically but 5/5 is unstable.",
            "cost_frontier": cost["frontier_n136"][:5],
        },
    }


def write_outputs(report: Mapping[str, Any]) -> Dict[str, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "keno8_current_fusion_recommendation.json"
    md_path = OUTPUT_DIR / "keno8_current_fusion_recommendation.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Current Fusion Recommendation", "", f"- period: {report['period']}", ""]
    lines += [f"- single5_consensus: {report['single5_consensus']}", f"- virtual_cover2x10: {report['virtual_cover2x10']}", f"- local_mingpan_dantuo: dan {report['local_mingpan_dantuo']['dan']} / tuo {report['local_mingpan_dantuo']['tuo']}", ""]
    append_tiers(lines, report["tiers"])
    lines += ["## Ranked Top20", "", json.dumps(report["ranked_top20"], ensure_ascii=False, indent=2)]
    lines += ["", "## Validation Reference", "", json.dumps(report["validation_reference"], ensure_ascii=False, indent=2)]
    return "\n".join(lines) + "\n"


def append_tiers(lines: List[str], tiers: Mapping[str, Mapping[str, Any]]) -> None:
    for name, tier_row in tiers.items():
        lines += [f"## {name}", "", f"- pattern_source: {tier_row['pattern_source']}", f"- note_count: {tier_row['note_count']}", f"- cost: {tier_row['cost']}", "", "### cover2_partial_tickets"]
        for ticket in tier_row["cover2_partial_tickets"]:
            lines.append(f"- {ticket}")
        lines += ["", "### local_dantuo_tickets"]
        for ticket in tier_row["local_dantuo_tickets"]:
            lines.append(f"- {ticket}")
        lines.append("")


def main() -> int:
    paths = write_outputs(run())
    print(f"[OK] wrote {paths['md']}")
    print(f"[OK] wrote {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
