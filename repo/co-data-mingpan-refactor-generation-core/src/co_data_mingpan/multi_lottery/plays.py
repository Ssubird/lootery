"""Per-lottery 玩法 (play-type) catalog + ticket builders.

Each lottery's play-types are genuinely different (改造计划 "每个都不一样")：

  ssq  双色球   单式 / 红区复式 / 蓝区复式 / 红区缩水(cover) / 红胆拖
  3d   福彩3D   直选单式 / 直选复式 / 组选六复式 / 组选六缩水(cover) / 直选和值
  7lc  七乐彩   单式 / 复式 / 缩水(cover) / 胆拖

Set-cover wheels reuse the universe-agnostic greedy_cover_tickets from stage57.

诚实约束: pool 选择是**声明式非预测**的（recency / 固定 / 随机），不是 GBM 预测。
回测里随机 null-gate 就是用来证明"这些结构本身不带 edge，只是方差红利"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from typing import Any, Callable, Sequence

from co_data_mingpan.multi_lottery import evaluation as ev
from co_data_mingpan.multi_lottery.specs import LotterySpec, get_spec
from co_data_mingpan.optimization.cover_design import greedy_cover_tickets


@lru_cache(maxsize=256)
def _cover_pattern(v: int, k: int, t: int) -> tuple[tuple[int, ...], ...]:
    """Cover-design as positional indices into a v-length pool.

    The wheel *structure* depends only on (v, k, t), never on the actual
    numbers, so we solve once per (v, k, t) and reuse via index mapping. This
    turns a per-period/per-replicate greedy solve into an O(tickets) lookup.
    """
    sentinel = tuple(range(v))  # 0..v-1 act as positions
    tickets = greedy_cover_tickets(sentinel, k=k, t=t)
    return tuple(tuple(idx for idx in tk) for tk in tickets)


def cover_tickets_on_pool(pool: Sequence[int], *, k: int, t: int) -> list[tuple[int, ...]]:
    """Apply the cached cover pattern to an actual pool of length v."""
    pool = list(pool)
    pattern = _cover_pattern(len(pool), k, t)
    return [tuple(sorted(pool[i] for i in idxs)) for idxs in pattern]


@dataclass(frozen=True)
class PlayConfig:
    """One concrete play configuration to backtest for a lottery."""

    lottery: str
    play: str            # human label, e.g. "红复式7+1"
    mode: str            # single|fushi|wheel_cover|dantuo|zhixuan|zu6
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.play}"


# === pool selection (DECLARED NON-PREDICTIVE) =========================


def recency_pool(history: Sequence[dict], spec: LotterySpec, *, zone: str, size: int, before_period: str) -> list[int]:
    """Pool = most-recently-drawn distinct numbers in `zone`, strictly before
    `before_period`. This is a transparent recency heuristic, NOT a prediction —
    the null-gate proves it carries no edge over random.
    """
    zone_obj = next(z for z in spec.zones if z.name == zone)
    cutoff = int(before_period)
    seen: list[int] = []
    seen_set: set[int] = set()
    for rec in sorted(history, key=lambda r: int(str(r["period"])), reverse=True):
        if int(str(rec["period"])) >= cutoff:
            continue
        for n in _zone_numbers(spec, rec, zone):
            if n not in seen_set:
                seen.append(n)
                seen_set.add(n)
        if len(seen) >= size:
            break
    # pad deterministically with low numbers if history was too short
    for n in range(zone_obj.low, zone_obj.high + 1):
        if len(seen) >= size:
            break
        if n not in seen_set:
            seen.append(n)
            seen_set.add(n)
    return seen[:size]


def _zone_numbers(spec: LotterySpec, rec: dict, zone: str) -> list[int]:
    """Extract a record's numbers for the requested zone (main / single special / dlt back)."""
    if zone == spec.main_zone.name:
        return [int(n) for n in rec.get("main") or []]
    if spec.special_zone is not None and zone == spec.special_zone.name:
        if rec.get("back") is not None:          # dlt: 后区是多号列表
            return [int(n) for n in rec["back"]]
        special = rec.get("special")             # ssq/7lc: 单 special
        return [int(special)] if special is not None else []
    return []


def positional_recency_pools(
    history: Sequence[dict],
    *,
    widths: Sequence[int],
    before_period: str,
) -> list[list[int]]:
    """Per-position recency candidate pools for 3D (digits 0-9), one list per position.

    Position i collects the most-recently-drawn digits seen at index i (strictly before
    before_period), padded with low digits to ``widths[i]``. Declared non-predictive —
    the null-gate proves it carries no edge. Returns [百, 十, 个] aligned to draw order.
    """
    cutoff = int(before_period)
    ordered = sorted(history, key=lambda r: int(str(r["period"])), reverse=True)
    pools: list[list[int]] = []
    for i, width in enumerate(widths):
        seen: list[int] = []
        seen_set: set[int] = set()
        for rec in ordered:
            if int(str(rec["period"])) >= cutoff:
                continue
            main = rec.get("main") or []
            if i < len(main) and int(main[i]) not in seen_set:
                seen.append(int(main[i]))
                seen_set.add(int(main[i]))
            if len(seen) >= width:
                break
        for d in range(10):  # pad deterministically with low digits
            if len(seen) >= width:
                break
            if d not in seen_set:
                seen.append(d)
                seen_set.add(d)
        pools.append(seen[:width])
    return pools


# === ssq play catalog =================================================


def ssq_plays() -> tuple[PlayConfig, ...]:
    L = "ssq"
    plays = [
        PlayConfig(L, "单式 6+1", "single", {"red_pool": 6, "blue_pool": 1}),
        PlayConfig(L, "红复式 7+1", "fushi", {"red_pool": 7, "blue_pool": 1}),
        PlayConfig(L, "红复式 8+1", "fushi", {"red_pool": 8, "blue_pool": 1}),
        PlayConfig(L, "红复式 9+1", "fushi", {"red_pool": 9, "blue_pool": 1}),
        PlayConfig(L, "蓝复式 6+3", "fushi", {"red_pool": 6, "blue_pool": 3}),
        PlayConfig(L, "全复式 7+2", "fushi", {"red_pool": 7, "blue_pool": 2}),
        PlayConfig(L, "红缩水 8保5", "wheel_cover", {"red_pool": 8, "guarantee": 5, "blue_pool": 1}),
        PlayConfig(L, "红缩水 10保5", "wheel_cover", {"red_pool": 10, "guarantee": 5, "blue_pool": 1}),
        PlayConfig(L, "红胆拖 2胆6拖", "dantuo", {"dan": 2, "tuo": 6, "blue_pool": 1}),
        PlayConfig(L, "红胆拖 3胆7拖", "dantuo", {"dan": 3, "tuo": 7, "blue_pool": 1}),
        # --- 搏大奖向(大复式/超级复式/胆拖搏一等)：注数与成本陡增，命中分布更可能
        #     触达高奖级，但 EV 仍是 -50% 庄家边，null-gate 证明池无 edge。
        PlayConfig(L, "红大复式 10+1", "fushi", {"red_pool": 10, "blue_pool": 1}),
        PlayConfig(L, "红大复式 12+1", "fushi", {"red_pool": 12, "blue_pool": 1}),
        PlayConfig(L, "超级复式 9+5", "fushi", {"red_pool": 9, "blue_pool": 5}),
        PlayConfig(L, "胆拖搏一等 1胆9拖", "dantuo", {"dan": 1, "tuo": 9, "blue_pool": 1}),
        PlayConfig(L, "红缩水 12保5", "wheel_cover", {"red_pool": 12, "guarantee": 5, "blue_pool": 1}),
    ]
    return tuple(plays)


# === 7lc play catalog =================================================


def sevenlc_plays() -> tuple[PlayConfig, ...]:
    L = "7lc"
    plays = [
        PlayConfig(L, "单式 7", "single", {"pool": 7}),
        PlayConfig(L, "复式 8选7", "fushi", {"pool": 8}),
        PlayConfig(L, "复式 9选7", "fushi", {"pool": 9}),
        PlayConfig(L, "复式 10选7", "fushi", {"pool": 10}),
        PlayConfig(L, "缩水 10保6", "wheel_cover", {"pool": 10, "guarantee": 6}),
        PlayConfig(L, "缩水 12保6", "wheel_cover", {"pool": 12, "guarantee": 6}),
        PlayConfig(L, "胆拖 2胆8拖", "dantuo", {"dan": 2, "tuo": 8}),
        PlayConfig(L, "胆拖 3胆9拖", "dantuo", {"dan": 3, "tuo": 9}),
    ]
    return tuple(plays)


# === 3d / pl3 play catalog (同构数字型) ===============================


def _digit3_plays(lottery: str) -> tuple[PlayConfig, ...]:
    L = lottery
    return (
        PlayConfig(L, "直选单式", "zhixuan", {"pool": 3}),
        PlayConfig(L, "直选复式(4码)", "zhixuan_fushi", {"pool": 4}),
        PlayConfig(L, "直选复式(5码)", "zhixuan_fushi", {"pool": 5}),
        PlayConfig(L, "位置复式(各3码)", "zhixuan_pos", {"pos_widths": [3, 3, 3]}),
        PlayConfig(L, "位置复式(各4码)", "zhixuan_pos", {"pos_widths": [4, 4, 4]}),
        PlayConfig(L, "位置复式(6×6×6)", "zhixuan_pos", {"pos_widths": [6, 6, 6]}),
        PlayConfig(L, "组选六(5码复式)", "zu6", {"pool": 5}),
        PlayConfig(L, "组选六(6码复式)", "zu6", {"pool": 6}),
        PlayConfig(L, "组选六(7码缩水)", "zu6_wheel", {"pool": 7, "guarantee": 3}),
    )


def threed_plays() -> tuple[PlayConfig, ...]:
    return _digit3_plays("3d")


def pl3_plays() -> tuple[PlayConfig, ...]:
    return _digit3_plays("pl3")


# === pl5 play catalog (5位数字，只有直选；位置复式) ====================


def pl5_plays() -> tuple[PlayConfig, ...]:
    L = "pl5"
    return (
        PlayConfig(L, "直选单式", "pl5_zhixuan", {"pos_widths": [1, 1, 1, 1, 1]}),
        PlayConfig(L, "位置复式(各2码)", "pl5_pos", {"pos_widths": [2, 2, 2, 2, 2]}),
        PlayConfig(L, "位置复式(各3码)", "pl5_pos", {"pos_widths": [3, 3, 3, 3, 3]}),
    )


# === dlt play catalog (双区，前区缩水/胆拖 + 后区复式) ==================


def dlt_plays() -> tuple[PlayConfig, ...]:
    L = "dlt"
    return (
        PlayConfig(L, "单式 5+2", "dlt", {"front_pool": 5, "back_pool": 2, "front_mode": "single"}),
        PlayConfig(L, "前区复式 6+2", "dlt", {"front_pool": 6, "back_pool": 2, "front_mode": "fushi"}),
        PlayConfig(L, "前区复式 7+2", "dlt", {"front_pool": 7, "back_pool": 2, "front_mode": "fushi"}),
        PlayConfig(L, "后区复式 5+3", "dlt", {"front_pool": 5, "back_pool": 3, "front_mode": "single"}),
        PlayConfig(L, "前区缩水 8保4 +2", "dlt", {"front_pool": 8, "back_pool": 2, "front_mode": "wheel", "guarantee": 4}),
        PlayConfig(L, "前区胆拖 2胆6拖 +2", "dlt", {"front_pool": 8, "back_pool": 2, "front_mode": "dantuo", "dan": 2, "tuo": 6}),
        # --- 搏大奖向(大复式/双区复式/胆拖搏一等)：触达一二等(浮动顶奖)的结构性机会
        #     更大，但注数与成本陡增，EV 仍是 -51% 庄家边，null-gate 证明池无 edge。
        PlayConfig(L, "前区大复式 8+2", "dlt", {"front_pool": 8, "back_pool": 2, "front_mode": "fushi"}),
        PlayConfig(L, "双区复式 7+3", "dlt", {"front_pool": 7, "back_pool": 3, "front_mode": "fushi"}),
        PlayConfig(L, "胆拖搏一等 1胆7拖 +2", "dlt", {"front_pool": 8, "back_pool": 2, "front_mode": "dantuo", "dan": 1, "tuo": 7}),
        PlayConfig(L, "前区缩水 9保4 +2", "dlt", {"front_pool": 9, "back_pool": 2, "front_mode": "wheel", "guarantee": 4}),
    )


# === 3d play catalog ==================================================


CATALOG: dict[str, Callable[[], tuple[PlayConfig, ...]]] = {
    "ssq": ssq_plays,
    "3d": threed_plays,
    "pl3": pl3_plays,
    "pl5": pl5_plays,
    "dlt": dlt_plays,
    "7lc": sevenlc_plays,
}


def plays_for(lottery: str) -> tuple[PlayConfig, ...]:
    builder = CATALOG.get(get_spec(lottery).key)
    if builder is None:
        raise ValueError(f"no play catalog for {lottery}")
    return builder()


# === positional helpers (3d/pl5 直选位置复式) =========================


def positional_tickets(pos_pools: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
    """Cartesian product of per-position candidates → ordered 3-digit tickets.

    Each ticket is (百, 十, 个). Note count = len(p0)*len(p1)*len(p2). Duplicates
    across positions are allowed (e.g. 5 in both 百 and 十) — 3D digits are positional.
    """
    if len(pos_pools) != 3:
        raise ValueError(f"3d positional needs 3 position pools, got {len(pos_pools)}")
    return [tuple(int(d) for d in combo) for combo in product(*[[int(x) for x in p] for p in pos_pools])]


def evaluate_positional_3d(
    pos_pools: Sequence[Sequence[int]],
    draw_main: Sequence[int],
    *,
    multiplier: int = 1,
) -> ev.TicketSetResult:
    """直选位置复式：每位独立一组候选，任一排列命中即中直选 1040。

    用户场景：百位{1,3,5,7,8,9} 十位{4,5,6,7,8,9} 个位{1,2,3,4,5,6} → 6×6×6=216 注。
    """
    return ev.evaluate_3d_zhixuan(positional_tickets(pos_pools), draw_main, multiplier=multiplier)
