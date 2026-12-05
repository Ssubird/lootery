#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Play-level picks and hit evaluation for mingpan predictions."""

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


from itertools import combinations
from typing import Any, Dict, List, Sequence, Set

from mingpan_data_utils import (
    DANTUO_DAN_SIZE,
    DANTUO_PAIR_SIZE,
    DANTUO_TUO_SIZE,
    PICK5_SIZE,
)


PICK5_HIT_THRESHOLDS = (2, 3)
DANTUO_HIT_THRESHOLDS = (3, 4, 5)
PICK5_POOL_RANK_SLOTS = (6, 7, 10, 11, 13)
DANTUO_DAN_POOL_RANK_SLOTS = (6, 7, 11)
DANTUO_TUO_POOL_RANK_SLOTS = (5, 10, 12, 13, 14)
POOL_RANK_BASE = 1


def build_play_suggestions(
    *,
    ranked: Sequence[int],
    pool: Sequence[int],
    primary_tails: Sequence[int],
    drift_tails: Sequence[int],
) -> Dict[str, Any]:
    ranked_pool = ranked_numbers_in_pool(ranked=ranked, pool=pool)
    return {
        "pick5": choose_pick5(ranked_pool=ranked_pool),
        "dantuo": choose_dantuo(ranked_pool=ranked_pool),
        "ranked_pool": ranked_pool,
        "tail_context": {
            "primary_tails": list(primary_tails),
            "drift_tails": list(drift_tails),
        },
    }


def ranked_numbers_in_pool(*, ranked: Sequence[int], pool: Sequence[int]) -> List[int]:
    pool_set = set(pool)
    return [number for number in ranked if number in pool_set]


def choose_pick5(*, ranked_pool: Sequence[int]) -> Dict[str, Any]:
    return {
        "method": "pool_rank_slots",
        "rank_slots": display_slots(PICK5_POOL_RANK_SLOTS),
        "numbers": numbers_by_slots(ranked_pool=ranked_pool, slots=PICK5_POOL_RANK_SLOTS),
    }


def choose_dantuo(*, ranked_pool: Sequence[int]) -> Dict[str, Any]:
    dan = numbers_by_slots(ranked_pool=ranked_pool, slots=DANTUO_DAN_POOL_RANK_SLOTS)
    tuo = numbers_by_slots(ranked_pool=ranked_pool, slots=DANTUO_TUO_POOL_RANK_SLOTS)
    ensure_dantuo_shape(dan=dan, tuo=tuo)
    return {
        "method": "pool_rank_slots",
        "dan_rank_slots": display_slots(DANTUO_DAN_POOL_RANK_SLOTS),
        "tuo_rank_slots": display_slots(DANTUO_TUO_POOL_RANK_SLOTS),
        "dan": sorted(dan),
        "tuo": sorted(tuo),
        "tickets": expand_dantuo(dan=dan, tuo=tuo),
    }


def display_slots(slots: Sequence[int]) -> List[int]:
    return [slot + POOL_RANK_BASE for slot in slots]


def numbers_by_slots(*, ranked_pool: Sequence[int], slots: Sequence[int]) -> List[int]:
    max_slot = max(slots)
    if len(ranked_pool) <= max_slot:
        raise ValueError(f"15码池内排名数量不足，无法读取第 {max_slot + POOL_RANK_BASE} 位")
    return [ranked_pool[slot] for slot in slots]


def ensure_dantuo_shape(*, dan: Sequence[int], tuo: Sequence[int]) -> None:
    if len(dan) != DANTUO_DAN_SIZE or len(tuo) != DANTUO_TUO_SIZE:
        raise ValueError("胆拖结构必须是3胆5拖")
    if set(dan) & set(tuo):
        raise ValueError("胆码和拖码不能重复")


def expand_dantuo(*, dan: Sequence[int], tuo: Sequence[int]) -> List[List[int]]:
    ensure_dantuo_shape(dan=dan, tuo=tuo)
    return [sorted([*dan, *pair]) for pair in combinations(tuo, DANTUO_PAIR_SIZE)]


def evaluate_play_hits(suggestions: Dict[str, Any], actual: Sequence[int]) -> Dict[str, Any]:
    actual_set = set(actual)
    pick5 = suggestions["pick5"]["numbers"]
    dantuo = suggestions["dantuo"]
    ticket_hits = ticket_hit_rows(tickets=dantuo["tickets"], actual=actual_set)
    best_hit = max(row["hit_count"] for row in ticket_hits)
    return {
        "pick5_hits": sorted(actual_set & set(pick5)),
        "pick5_hit_count": len(actual_set & set(pick5)),
        "dantuo_dan_hits": sorted(actual_set & set(dantuo["dan"])),
        "dantuo_tuo_hits": sorted(actual_set & set(dantuo["tuo"])),
        "dantuo_best_ticket_hit_count": best_hit,
        "dantuo_best_tickets": [row["numbers"] for row in ticket_hits if row["hit_count"] == best_hit],
    }


def ticket_hit_rows(*, tickets: Sequence[Sequence[int]], actual: Set[int]) -> List[Dict[str, Any]]:
    return [
        {
            "numbers": list(ticket),
            "hits": sorted(actual & set(ticket)),
            "hit_count": len(actual & set(ticket)),
        }
        for ticket in tickets
    ]
