"""Per-lottery specifications: universe, parsing layout, prize tables.

All numbers are immutable frozen data. Prize tables are cross-verified against
官方 + 百度百科 + 新浪 + 各市民政局 (2026-05-31, max-effort verification, see
docs/multi_lottery_rules.md). Floating top prizes (一/二等, 7lc 三等) are encoded
as 0.0 — the same conservative "ROI lower bound" convention roi.py uses for
kl8 xuan9/xuan10 jackpots. This never inflates ROI; it under-counts gross.

诚实约束: 这些表只用于在真实开奖上**回测确定性投注结构**的成本/返奖，绝不用于
预测号码。每个彩种返奖率 < 53% → 庄家边 > 47% → 整体期望负 ROI。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

BASE_STAKE = 2.0
FLOATING_PRIZE = 0.0  # 浮动奖（按注均分/封顶）保守记 0，即 ROI 下界


@dataclass(frozen=True)
class ZoneSpec:
    """One pick-zone of a lottery (e.g. ssq 红区 / 蓝区)."""

    name: str
    low: int
    high: int
    pick: int  # 单式一注在该区选几个

    @property
    def size(self) -> int:
        return self.high - self.low + 1


@dataclass(frozen=True)
class LotterySpec:
    """Full specification of one lottery's draw + payout structure.

    parse_main_slice: (start, end) column indices into whitespace-split row for
      the primary winning numbers. parse_special_index: column for the single
      special/blue number, or None.
    """

    key: str
    name: str
    source_url: str
    zones: tuple[ZoneSpec, ...]
    parse_main_slice: tuple[int, int]
    parse_special_index: int | None
    return_rate_note: str
    positional: bool = False  # True for 3D (顺序敏感数字), False for set-lotteries
    special_self_covered: bool = False  # 7lc: 特别号不独立投注，命中 iff 落在主选号内
    parse_back_slice: tuple[int, int] | None = None  # dlt: 后区多号 (parts[a:b])，与单 special 互斥

    @property
    def main_zone(self) -> ZoneSpec:
        return self.zones[0]

    @property
    def special_zone(self) -> ZoneSpec | None:
        return self.zones[1] if len(self.zones) > 1 else None


# --- 双色球 ssq: 红6/33 + 蓝1/16 ---------------------------------------
SSQ = LotterySpec(
    key="ssq",
    name="双色球",
    source_url="https://data.17500.cn/ssq_asc.txt",
    zones=(
        ZoneSpec("red", 1, 33, 6),
        ZoneSpec("blue", 1, 16, 1),
    ),
    parse_main_slice=(2, 8),  # parts[2:8] = 6 reds
    parse_special_index=8,    # parts[8] = blue
    return_rate_note="官方理论返奖率约50%（庄家边约-50%）；一/二等浮动本表记0",
)

# --- 福彩3D 3d: 3 位数字 0-9（有序） ----------------------------------
THREED = LotterySpec(
    key="3d",
    name="福彩3D",
    source_url="https://data.17500.cn/3d_asc.txt",
    zones=(ZoneSpec("digit", 0, 9, 3),),
    parse_main_slice=(2, 5),  # parts[2:5] = 3 digits
    parse_special_index=None,
    return_rate_note="官方返奖率约52%（庄家边约-48%）；直选/组选均为固定奖",
    positional=True,
)

# --- 七乐彩 7lc: 7基本/30 + 1特别 ------------------------------------
SEVENLC = LotterySpec(
    key="7lc",
    name="七乐彩",
    source_url="https://data.17500.cn/7lc_asc.txt",
    zones=(
        ZoneSpec("basic", 1, 30, 7),
        ZoneSpec("special", 1, 30, 1),
    ),
    parse_main_slice=(2, 9),  # parts[2:9] = 7 basic
    parse_special_index=9,    # parts[9] = special
    return_rate_note="官方理论返奖率约50%（庄家边约-50%）；一/二/三等浮动本表记0",
    special_self_covered=True,  # 特别号取自余下号码，命中 iff 落在你选的 7 号内
)

# --- 超级大乐透 dlt: 前5/35 + 后2/12 (体彩，双区，后区2号) ----------------
DLT = LotterySpec(
    key="dlt",
    name="超级大乐透",
    source_url="https://data.17500.cn/dlt_asc.txt",
    zones=(
        ZoneSpec("front", 1, 35, 5),
        ZoneSpec("back", 1, 12, 2),
    ),
    parse_main_slice=(2, 7),   # parts[2:7] = 5 front
    parse_special_index=None,  # 后区 2 号 → 用 parse_back_slice，不是单 special
    parse_back_slice=(7, 9),   # parts[7:9] = 2 back
    return_rate_note="体彩官方理论返奖率约49%（庄家边约-51%）；一/二等浮动本表记0。固定奖基于2019版9奖级（2026-01-31起新规改7奖级，历史数据属9奖级期）",
)

# --- 排列三 pl3: 3位0-9 (体彩，与福彩3D同构) ----------------------------
PL3 = LotterySpec(
    key="pl3",
    name="排列三",
    source_url="https://data.17500.cn/pl3_asc.txt",
    zones=(ZoneSpec("digit", 0, 9, 3),),
    parse_main_slice=(2, 5),
    parse_special_index=None,
    return_rate_note="体彩官方返奖率约52%（庄家边约-48%）；直选/组选均固定奖（与福彩3D同构 1040/346/173）",
    positional=True,
)

# --- 排列五 pl5: 5位0-9 (体彩，只有直选) --------------------------------
PL5 = LotterySpec(
    key="pl5",
    name="排列五",
    source_url="https://data.17500.cn/pl5_asc.txt",
    zones=(ZoneSpec("digit", 0, 9, 5),),
    parse_main_slice=(2, 7),   # parts[2:7] = 5 digits
    parse_special_index=None,
    return_rate_note="体彩官方返奖率约49%（庄家边约-51%）；只有直选玩法，固定奖10万元（顶奖触发风控可下调，本表记名义值）",
    positional=True,
)

SPECS: Mapping[str, LotterySpec] = {
    SSQ.key: SSQ, THREED.key: THREED, SEVENLC.key: SEVENLC,
    DLT.key: DLT, PL3.key: PL3, PL5.key: PL5,
}


def get_spec(key: str) -> LotterySpec:
    spec = SPECS.get(key.strip().lower())
    if spec is None:
        raise ValueError(f"unknown lottery: {key}. Supported: {sorted(SPECS)}")
    return spec


# === Prize tables (cross-verified 2026-05-31) =========================
#
# Each lottery exposes a prize_for_outcome(...) callable rather than a flat
# dict, because hit-structure differs fundamentally: ssq/7lc are two-zone
# (main_hits, special_hit); 3d is positional play-type dependent. Returning a
# callable keeps the engine universe-agnostic.

PrizeFn = Callable[..., float]


def ssq_prize(red_hits: int, blue_hit: bool) -> float:
    """双色球单注奖金（元，单注2元基准）。一/二等浮动记0。"""
    if red_hits == 6 and blue_hit:
        return FLOATING_PRIZE          # 一等奖 浮动
    if red_hits == 6:
        return FLOATING_PRIZE          # 二等奖 浮动
    if red_hits == 5 and blue_hit:
        return 3000.0                  # 三等奖
    if (red_hits == 5) or (red_hits == 4 and blue_hit):
        return 200.0                   # 四等奖
    if (red_hits == 4) or (red_hits == 3 and blue_hit):
        return 10.0                    # 五等奖
    if blue_hit:
        return 5.0                     # 六等奖（中蓝即中）
    return 0.0


def sevenlc_prize(basic_hits: int, special_hit: bool) -> float:
    """七乐彩单注奖金。一/二/三等浮动记0。"""
    if basic_hits == 7:
        return FLOATING_PRIZE          # 一等奖 浮动
    if basic_hits == 6 and special_hit:
        return FLOATING_PRIZE          # 二等奖 浮动
    if basic_hits == 6:
        return FLOATING_PRIZE          # 三等奖 浮动
    if basic_hits == 5 and special_hit:
        return 200.0                   # 四等奖
    if basic_hits == 5:
        return 50.0                    # 五等奖
    if basic_hits == 4 and special_hit:
        return 10.0                    # 六等奖
    if basic_hits == 4:
        return 5.0                     # 七等奖
    return 0.0


# 福彩3D 固定奖（直选/组选三/组选六）。组选三要求开奖号恰有一对相同；组选六要求三位全不同。
# 排列三(pl3)与之同构，复用同一张表。
THREED_PRIZES: Mapping[str, float] = {
    "zhixuan": 1040.0,   # 直选：位置全中
    "zu3": 346.0,        # 组选三：开奖号两位相同
    "zu6": 173.0,        # 组选六：开奖号三位不同
}

# 排列五(pl5)：只有直选，5 位全中且顺序一致 → 固定 10 万元（名义值；顶奖井喷触发风控可下调）。
PL5_ZHIXUAN_PRIZE = 100000.0


def dlt_prize(front_hits: int, back_hits: int) -> float:
    """超级大乐透单注奖金（2019版9奖级，元，单注2元基准）。一/二等浮动记0。"""
    if front_hits == 5 and back_hits == 2:
        return FLOATING_PRIZE           # 一等奖 浮动
    if front_hits == 5 and back_hits == 1:
        return FLOATING_PRIZE           # 二等奖 浮动
    if front_hits == 5 and back_hits == 0:
        return 10000.0                  # 三等奖
    if front_hits == 4 and back_hits == 2:
        return 3000.0                   # 四等奖
    if front_hits == 4 and back_hits == 1:
        return 300.0                    # 五等奖
    if front_hits == 3 and back_hits == 2:
        return 200.0                    # 六等奖
    if front_hits == 4 and back_hits == 0:
        return 100.0                    # 七等奖
    if (front_hits == 3 and back_hits == 1) or (front_hits == 2 and back_hits == 2):
        return 15.0                     # 八等奖
    if (
        (front_hits == 3 and back_hits == 0)
        or (front_hits == 1 and back_hits == 2)
        or (front_hits == 2 and back_hits == 1)
        or (front_hits == 0 and back_hits == 2)
    ):
        return 5.0                      # 九等奖
    return 0.0
