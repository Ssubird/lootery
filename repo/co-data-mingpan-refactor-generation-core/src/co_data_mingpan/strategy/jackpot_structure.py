"""维度4 大奖命中结构决策器 —— Stage122 双色球 bundle 结构的可复算实现。

读 Stage122 ``structure_results.json`` (200k 路径 MC 实测,保守/乐观双轨,
years 10/30/50)给出 distinct/bundle/hybrid 三结构的 P(头奖)、P(>=百万) 等尾概率。

铁律(Stage122 已复算): 单期 P(头奖) = K / 17,721,088,与号码排布/冷热/bundle
完全无关。bundle 只改"红中蓝未中"这个最可能剧本的收益形状 —— 把它推过百万线,
不改命中概率。所有结构 E[net] 深负。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Sequence

SSQ_RED_COMBOS = comb(33, 6)  # 1,107,568
SSQ_BLUE_COUNT = 16
SSQ_TOTAL_OUTCOMES = SSQ_RED_COMBOS * SSQ_BLUE_COUNT  # 17,721,088 铁律分母
MILLION = 1_000_000.0
TRACK_CONSERVATIVE = "conservative"
TRACK_OPTIMISTIC = "optimistic"


@dataclass(frozen=True)
class StructureCell:
    """Stage122 单个 MC 结果格 (immutable)。"""

    years: int
    k: int
    structure: str
    g: int
    b: int
    track: str
    p_jackpot: float
    p_ge_1m: float
    e_net: float
    spend: float


def jackpot_denominator() -> int:
    """双色球总结果数 = C(33,6)*16,头奖概率铁律分母。"""
    return SSQ_TOTAL_OUTCOMES


def single_period_jackpot_prob(k: int) -> float:
    """K 注单期 P(头奖) = K / 17,721,088,与排布无关。"""
    if k < 1:
        raise ValueError("票数 K 必须 >= 1")
    return float(k) / SSQ_TOTAL_OUTCOMES


def load_structure_cells(structure_results_path: Path) -> tuple[StructureCell, ...]:
    """从 Stage122 structure_results.json 装载全部 MC 结果格。"""
    payload = json.loads(Path(structure_results_path).read_text(encoding="utf-8"))
    return tuple(
        StructureCell(
            years=int(c["years"]),
            k=int(c["K"]),
            structure=str(c["structure"]),
            g=int(c["g"]),
            b=int(c["b"]),
            track=str(c["track"]),
            p_jackpot=float(c["P_jackpot"]),
            p_ge_1m=float(c["P_event_ge_1M"]),
            e_net=float(c["E_net"]),
            spend=float(c["spend"]),
        )
        for c in payload["cells"]
    )


def best_structure_for_budget(
    cells: Sequence[StructureCell],
    *,
    k: int,
    years: int,
    track: str = TRACK_CONSERVATIVE,
) -> StructureCell | None:
    """给定每期票数 K + 年限 + 轨道,返回 P(>=百万) 最高的结构格。

    返回 None 表示该 (K, years, track) 组合不在 Stage122 网格内。
    """
    matched = [c for c in cells if c.k == k and c.years == years and c.track == track]
    if not matched:
        return None
    return max(matched, key=lambda c: c.p_ge_1m)


def million_uplift(
    cells: Sequence[StructureCell],
    *,
    k: int,
    years: int,
    track: str = TRACK_CONSERVATIVE,
) -> dict[str, float] | None:
    """bundle/hybrid 相对 distinct 把 P(>=百万) 推高几倍。"""
    matched = [c for c in cells if c.k == k and c.years == years and c.track == track]
    distinct = next((c for c in matched if c.structure == "distinct"), None)
    best = best_structure_for_budget(cells, k=k, years=years, track=track)
    if distinct is None or best is None or distinct.p_ge_1m <= 0:
        return None
    return {
        "best_structure": best.structure,
        "best_g": float(best.g),
        "best_b": float(best.b),
        "p_ge_1m_distinct": distinct.p_ge_1m,
        "p_ge_1m_best": best.p_ge_1m,
        "uplift_x": round(best.p_ge_1m / distinct.p_ge_1m, 3),
        "e_net": best.e_net,
    }
