"""按用户手工玩法组装两张选5票，逐号标注来源与该来源的证伪状态。

这不是新的预测器。用户原本手工做的事——"从杀号/cold/融合线/残差各取一两个号，
拼成 5 个，再买一张 ±1 变体"——在这里被固化成可复现、逐号可追溯的产物。

必须清楚的三件事：

1. E[奖金] 恒为票价的 57.53%（选5 单注 EV ¥1.1507 / ¥2）。本模块**没有任何旋钮**
   能改变它，``shared_numbers`` 只改变收益分布的形状（见 SHARED_NUMBER_PROFILE）。
2. 各来源线的证伪状态由 ``run_guard`` 注册表直接读出，原样写进 evidence 字段。
   已证伪的线不会被悄悄剔掉，也不会被包装成有效——它带着标签一起出现在产物里。
3. ``rotation``（换一批）就是"每条线的取号位置整体后移 k 位"，**零预测含义**，
   不是 regime 检测。相邻 rotation 必然给出不同的一批号；rotation=0 取各线头部。
   stage129 实测：hit>=4 序列 lag-1 自相关 z=-0.043，真实数据切出的最好连续
   30/60/120 期不优于纯随机切片。"最近几期特别准"是连击错觉。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER, PICK5_SIZE
from co_data_mingpan.predict.lane_draw import (
    AnnotatedNumber,
    DrawSpec,
    LaneEvidence,
    SourceLane,
    draw_from_lanes,
    lane_evidence,
    validate_lanes,
)

ADJACENT_STEP = 1
DEFAULT_SHARED_NUMBERS = 3

#: 两张选5票共号数 -> 精确枚举出的收益形状，(至少中一注 hit>=4, 回本 >=4 元, 颗粒无收)。
#: E[奖金] 全部 = 2.3013 元 / ¥4。证据：reports/experiments/two_ticket_overlap_20260820/
SHARED_NUMBER_PROFILE: Mapping[int, tuple[float, float, float]] = {
    0: (0.025393, 0.030859, 0.813606),
    1: (0.025178, 0.035582, 0.820953),
    2: (0.024549, 0.040996, 0.831432),
    3: (0.023073, 0.047201, 0.844909),
    4: (0.020347, 0.057726, 0.864382),
    5: (0.012737, 0.096672, 0.903328),
}

#: 目标 -> 共号数。两个目标方向相反，这是本模块唯一真实的取舍。
OBJECTIVE_SHARED_NUMBERS: Mapping[str, int] = {
    "jackpot": 0,   # 最大化"至少中一注 hit>=4"（¥21 档）
    "balanced": 2,
    "payback": 4,   # 最大化"回本 >=4 元"（两张都中3 = ¥6）
}


@dataclass(frozen=True)
class AnnotatedTicket:
    label: str
    numbers: tuple[AnnotatedNumber, ...]

    @property
    def plain(self) -> tuple[int, ...]:
        return tuple(sorted(item.number for item in self.numbers))


@dataclass(frozen=True)
class PairRequest:
    period: str
    lanes: tuple[SourceLane, ...]
    blocked: tuple[int, ...] = ()
    rotation: int = 0
    shared_numbers: int = DEFAULT_SHARED_NUMBERS


@dataclass(frozen=True)
class AnnotatedPair:
    period: str
    rotation: int
    shared_numbers: int
    ticket_a: AnnotatedTicket
    ticket_b: AnnotatedTicket
    blocked: tuple[int, ...]
    evidence: tuple[LaneEvidence, ...]

    @property
    def profile(self) -> tuple[float, float, float]:
        return SHARED_NUMBER_PROFILE[self.shared_numbers]


def build_pair(request: PairRequest) -> AnnotatedPair:
    _validate(request)
    blocked = frozenset(request.blocked)
    picks = draw_from_lanes(
        request.lanes, DrawSpec(target=PICK5_SIZE, blocked=blocked, offset=request.rotation)
    )
    if len(picks) != PICK5_SIZE:
        raise ValueError(
            f"各线去重去杀号后只凑出 {len(picks)} 个号（需要 {PICK5_SIZE}）："
            f"{[item.number for item in picks]}；请加大某条线的 quota 或放宽杀号"
        )
    ticket_a = AnnotatedTicket(label="A 直出", numbers=picks)
    return AnnotatedPair(
        period=request.period,
        rotation=request.rotation,
        shared_numbers=request.shared_numbers,
        ticket_a=ticket_a,
        ticket_b=_shifted_ticket(ticket_a, request.shared_numbers, blocked),
        blocked=tuple(sorted(blocked)),
        evidence=lane_evidence(request.lanes),
    )


def _validate(request: PairRequest) -> None:
    if request.shared_numbers not in SHARED_NUMBER_PROFILE:
        raise ValueError(
            f"shared_numbers={request.shared_numbers} 超出 {sorted(SHARED_NUMBER_PROFILE)}"
        )
    if request.rotation < 0:
        raise ValueError(f"rotation 必须 >=0，收到 {request.rotation}")
    validate_lanes(request.lanes, PICK5_SIZE)


def _shifted_ticket(
    ticket: AnnotatedTicket, shared_numbers: int, blocked: frozenset[int]
) -> AnnotatedTicket:
    kept = ticket.numbers[:shared_numbers]
    # 保留 A 的全部号码：±1 不许撞回 A 的其它号，否则实际共号数会超出目标。
    unavailable = {item.number for item in ticket.numbers} | set(blocked)
    out = list(kept)
    for source in ticket.numbers[shared_numbers:]:
        moved = _shift_number(source.number, unavailable)
        out.append(
            AnnotatedNumber(
                number=moved,
                lane=source.lane,
                lane_rank=source.lane_rank,
                shifted_from=source.number,
            )
        )
        unavailable.add(moved)
    return AnnotatedTicket(label=f"B ±1 变体（共号 {shared_numbers}）", numbers=tuple(out))


def _shift_number(number: int, unavailable: set[int]) -> int:
    for candidate in (number + ADJACENT_STEP, number - ADJACENT_STEP):
        if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER and candidate not in unavailable:
            return candidate
    raise ValueError(f"号码 {number} 的 ±1 邻号都不可用（越界/被杀号/已占用），拒绝出票")
