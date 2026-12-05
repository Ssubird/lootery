"""M 码选5复式：逐码标注来源，赔付分布用超几何闭式精确算出。

用户的实战买法是"看推荐号码 + 自己加一两个 = 6 个码，打选5复式"。本模块把它固化。

三件必须写在最前面的事实（全部可闭式验证，不是估计）：

1. **哪 6 个码不影响赔付分布。** 赔付只取决于 |码集 ∩ 开奖号|，而它对任意 M 个不同号
   都是同一个超几何分布 H(80,20,M)。``arrangement`` 改的是"锚点±1 覆盖"，不是钱。
2. **E[奖金] 恒为成本的 57.53%**，与 M、与排布、与来源线全部无关。
3. **±1 邻号本身赔 0 元。** 想让"加1减1中了"真的赔钱，唯一办法是把 ±1 号本身
   放进码集——这就是 ``arrangement="anchor_pair"`` 做的事（锚点与其邻号成对入池）。
   ``arrangement="spread"`` 则让各码 ±1 邻域互不重叠，把"锚点或邻号中了"这个
   **事件覆盖面**做到最大（6 码覆盖 18 个号，99.74% 必然发生 → 因此不含任何信息）。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from co_data_mingpan.constants import (
    BASE_STAKE,
    KENO8_DRAW_SIZE,
    KENO8_MAX_NUMBER,
    KENO8_MIN_NUMBER,
    PICK5_SIZE,
    XUAN5_PRIZES,
)
from co_data_mingpan.predict.lane_draw import (
    AnnotatedNumber,
    DrawSpec,
    LaneEvidence,
    SourceLane,
    draw_from_lanes,
    halo,
    lane_evidence,
    validate_lanes,
)

ADJACENT_STEP = 1
DEFAULT_CODE_COUNT = 6

#: 单码的 ±1 邻域宽 3（a-1..a+1），两码邻域互不重叠要求 b >= a+3 -> 封锁半径 2。
SPREAD_SPACING = 2 * ADJACENT_STEP
#: 成对排布下一个锚点占 a-1..a+2 宽 4，两对互不重叠要求 b >= a+4 -> 封锁半径 3。
ANCHOR_SPACING = SPREAD_SPACING + ADJACENT_STEP

SPREAD = "spread"
ANCHOR_PAIR = "anchor_pair"
ARRANGEMENTS = (SPREAD, ANCHOR_PAIR)


@dataclass(frozen=True)
class WheelProfile:
    """M 码复式的精确赔付形状。全部由 H(80,20,M) 闭式算出，无模拟。"""

    code_count: int
    ticket_count: int
    cost: float
    win5: float
    win4: float
    win3: float
    expected_prize: float

    @property
    def roi(self) -> float:
        return self.expected_prize / self.cost - 1.0


@dataclass(frozen=True)
class WheelRequest:
    period: str
    lanes: tuple[SourceLane, ...]
    code_count: int = DEFAULT_CODE_COUNT
    blocked: tuple[int, ...] = ()
    rotation: int = 0
    arrangement: str = SPREAD


@dataclass(frozen=True)
class AnnotatedWheel:
    period: str
    rotation: int
    arrangement: str
    codes: tuple[AnnotatedNumber, ...]
    blocked: tuple[int, ...]
    evidence: tuple[LaneEvidence, ...]

    @property
    def plain(self) -> tuple[int, ...]:
        return tuple(sorted(item.number for item in self.codes))

    @property
    def tickets(self) -> tuple[tuple[int, ...], ...]:
        return tuple(combinations(self.plain, PICK5_SIZE))

    @property
    def profile(self) -> WheelProfile:
        return wheel_profile(len(self.codes))

    @property
    def anchor_coverage(self) -> tuple[int, ...]:
        """码集连同各码 ±1，落在 1..80 内的全部号码。邻号赔 0，此处只用于交代覆盖面。"""
        covered = halo(self.plain, ADJACENT_STEP)
        return tuple(
            sorted(n for n in covered if KENO8_MIN_NUMBER <= n <= KENO8_MAX_NUMBER)
        )

    @property
    def coverage_hit_rate(self) -> float:
        """至少一个"码或其 ±1 邻号"被开出的概率。"""
        return _at_least_one_drawn(len(self.anchor_coverage))


def wheel_profile(code_count: int) -> WheelProfile:
    """X ~ H(80,20,M)：至少一注中 k 个 <=> X >= k（复式含全部 C(M,5) 注）。"""
    _require_wheel_size(code_count)
    tickets = comb(code_count, PICK5_SIZE)
    tier = {k: _at_least_k_drawn(code_count, k) for k in XUAN5_PRIZES}
    return WheelProfile(
        code_count=code_count,
        ticket_count=tickets,
        cost=tickets * BASE_STAKE,
        win5=tier[5],
        win4=tier[4],
        win3=tier[3],
        expected_prize=_expected_prize(code_count),
    )


def build_wheel(request: WheelRequest) -> AnnotatedWheel:
    _validate(request)
    blocked = frozenset(request.blocked)
    codes = _draw_codes(request, blocked)
    if len({item.number for item in codes}) != request.code_count:
        raise ValueError(
            f"去重去杀号后只凑出 {len({i.number for i in codes})} 个码"
            f"（需要 {request.code_count}）；请加大某条线的 quota 或放宽杀号"
        )
    return AnnotatedWheel(
        period=request.period,
        rotation=request.rotation,
        arrangement=request.arrangement,
        codes=codes,
        blocked=tuple(sorted(blocked)),
        evidence=lane_evidence(request.lanes),
    )


def _draw_codes(
    request: WheelRequest, blocked: frozenset[int]
) -> tuple[AnnotatedNumber, ...]:
    if request.arrangement == SPREAD:
        return draw_from_lanes(
            request.lanes,
            DrawSpec(
                target=request.code_count,
                blocked=blocked,
                offset=request.rotation,
                spacing=SPREAD_SPACING,
            ),
        )
    anchors = draw_from_lanes(
        request.lanes,
        DrawSpec(
            target=request.code_count // 2,
            blocked=blocked,
            offset=request.rotation,
            spacing=ANCHOR_SPACING,
        ),
    )
    return _pair_with_neighbours(anchors, blocked)


def _pair_with_neighbours(
    anchors: tuple[AnnotatedNumber, ...], blocked: frozenset[int]
) -> tuple[AnnotatedNumber, ...]:
    """每个锚点带上一个 ±1 邻号一起进池，让"加1减1中了"变成真赔钱的事件。"""
    unavailable = {item.number for item in anchors} | set(blocked)
    out: list[AnnotatedNumber] = []
    for anchor in anchors:
        neighbour = _neighbour_of(anchor.number, unavailable)
        unavailable.add(neighbour)
        out.append(anchor)
        out.append(
            AnnotatedNumber(
                number=neighbour,
                lane=anchor.lane,
                lane_rank=anchor.lane_rank,
                shifted_from=anchor.number,
            )
        )
    return tuple(out)


def _neighbour_of(number: int, unavailable: set[int]) -> int:
    for candidate in (number + ADJACENT_STEP, number - ADJACENT_STEP):
        if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER and candidate not in unavailable:
            return candidate
    raise ValueError(f"锚点 {number} 的 ±1 邻号都不可用（越界/被杀号/已占用），拒绝出票")


def _validate(request: WheelRequest) -> None:
    _require_wheel_size(request.code_count)
    if request.arrangement not in ARRANGEMENTS:
        raise ValueError(
            f"arrangement={request.arrangement!r} 超出 {list(ARRANGEMENTS)}"
        )
    if request.arrangement == ANCHOR_PAIR and request.code_count % 2:
        raise ValueError(
            f"anchor_pair 每个锚点带一个邻号，码数必须是偶数，收到 {request.code_count}"
        )
    if request.rotation < 0:
        raise ValueError(f"rotation 必须 >=0，收到 {request.rotation}")
    needed = request.code_count // 2 if request.arrangement == ANCHOR_PAIR else request.code_count
    validate_lanes(request.lanes, needed)


def _require_wheel_size(code_count: int) -> None:
    if code_count < PICK5_SIZE:
        raise ValueError(f"复式码数必须 >= {PICK5_SIZE}，收到 {code_count}")
    if code_count > KENO8_MAX_NUMBER:
        raise ValueError(f"复式码数不能超过 {KENO8_MAX_NUMBER}，收到 {code_count}")


def _hypergeometric(code_count: int, drawn: int) -> float:
    """M 个码里恰有 ``drawn`` 个落在当期 20 个开奖号中的概率。"""
    if drawn > min(code_count, KENO8_DRAW_SIZE):
        return 0.0
    return (
        comb(KENO8_DRAW_SIZE, drawn)
        * comb(KENO8_MAX_NUMBER - KENO8_DRAW_SIZE, code_count - drawn)
        / comb(KENO8_MAX_NUMBER, code_count)
    )


def _at_least_k_drawn(code_count: int, k: int) -> float:
    return sum(_hypergeometric(code_count, x) for x in range(k, code_count + 1))


def _at_least_one_drawn(pool_size: int) -> float:
    remaining = KENO8_MAX_NUMBER - pool_size
    if remaining < KENO8_DRAW_SIZE:
        return 1.0
    return 1.0 - comb(remaining, KENO8_DRAW_SIZE) / comb(KENO8_MAX_NUMBER, KENO8_DRAW_SIZE)


def _expected_prize(code_count: int) -> float:
    total = 0.0
    for drawn in range(code_count + 1):
        probability = _hypergeometric(code_count, drawn)
        if not probability:
            continue
        total += probability * sum(
            comb(drawn, hits) * comb(code_count - drawn, PICK5_SIZE - hits) * prize
            for hits, prize in XUAN5_PRIZES.items()
            if hits <= drawn and PICK5_SIZE - hits <= code_count - drawn
        )
    return total
