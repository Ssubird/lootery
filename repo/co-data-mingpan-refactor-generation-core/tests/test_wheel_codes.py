"""wheel_codes：赔付闭式正确性、排布不改钱只改覆盖、来源标注、失败暴露。"""

from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from co_data_mingpan.constants import BASE_STAKE, PICK5_SIZE, XUAN5_PRIZES
from co_data_mingpan.predict.lane_draw import SourceLane
from co_data_mingpan.predict.wheel_codes import (
    ANCHOR_PAIR,
    SPREAD,
    SPREAD_SPACING,
    WheelRequest,
    build_wheel,
    wheel_profile,
)

PERIOD = "2026222"
SINGLE_TICKET_EV = sum(
    comb(20, hits) * comb(60, PICK5_SIZE - hits) / comb(80, PICK5_SIZE) * prize
    for hits, prize in XUAN5_PRIZES.items()
)


def lane(name: str, ranked: tuple[int, ...], quota: int) -> SourceLane:
    return SourceLane(name=name, label=name, ranked=ranked, quota=quota, window=len(ranked))


def three_lanes(quota: int = 2) -> tuple[SourceLane, ...]:
    return (
        lane("cold50", tuple(range(1, 80, 10)), quota),
        lane("fusion_line", tuple(range(4, 80, 10)), quota),
        lane("residual_attention_reference", tuple(range(7, 80, 10)), quota),
    )


def inland_lanes() -> tuple[SourceLane, ...]:
    """覆盖面精确计数用：三线都不贴 1/80 边界，否则 ±1 邻域会被截断。"""
    return (
        lane("cold50", tuple(range(13, 76, 10)), 2),
        lane("fusion_line", tuple(range(16, 76, 10)), 2),
        lane("residual_attention_reference", tuple(range(19, 76, 10)), 2),
    )


def request(**overrides: object) -> WheelRequest:
    payload: dict[str, object] = {"period": PERIOD, "lanes": three_lanes()}
    payload.update(overrides)
    return WheelRequest(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("codes", [5, 6, 7, 8, 9])
def test_expected_prize_equals_ticket_count_times_single_ticket_ev(codes: int) -> None:
    """复式没有任何"组合加成"：期望奖金就是注数乘以单注期望，一分不多。"""
    profile = wheel_profile(codes)
    assert profile.ticket_count == comb(codes, PICK5_SIZE)
    assert profile.expected_prize == pytest.approx(profile.ticket_count * SINGLE_TICKET_EV)
    assert profile.cost == profile.ticket_count * BASE_STAKE


@pytest.mark.parametrize("codes", [5, 6, 7, 8, 12])
def test_roi_is_the_same_constant_for_every_wheel_size(codes: int) -> None:
    assert wheel_profile(codes).roi == pytest.approx(SINGLE_TICKET_EV / BASE_STAKE - 1.0)


def test_tier_probabilities_match_brute_force_enumeration() -> None:
    """闭式 P(X>=k) 与"逐 X 枚举各注命中数"独立对账。"""
    codes = 6
    profile = wheel_profile(codes)
    brute = {3: 0.0, 4: 0.0, 5: 0.0}
    for drawn in range(codes + 1):
        probability = (
            comb(20, drawn) * comb(60, codes - drawn) / comb(80, codes)
            if drawn <= 20
            else 0.0
        )
        best = max(
            (hits for hits in range(PICK5_SIZE + 1) if hits <= drawn and PICK5_SIZE - hits <= codes - drawn),
            default=0,
        )
        for tier in brute:
            if best >= tier:
                brute[tier] += probability
    assert profile.win3 == pytest.approx(brute[3])
    assert profile.win4 == pytest.approx(brute[4])
    assert profile.win5 == pytest.approx(brute[5])


def test_arrangement_changes_coverage_but_never_the_money() -> None:
    """本模块最重要的一条：换排布改的是覆盖面，赔付分布一模一样。"""
    spread = build_wheel(request(arrangement=SPREAD, code_count=6))
    paired = build_wheel(request(arrangement=ANCHOR_PAIR, code_count=6))
    assert spread.plain != paired.plain
    assert spread.profile == paired.profile
    assert len(spread.anchor_coverage) > len(paired.anchor_coverage)


def test_spread_keeps_neighbourhoods_disjoint() -> None:
    wheel = build_wheel(request(lanes=inland_lanes(), arrangement=SPREAD, code_count=6))
    plain = wheel.plain
    assert all(b - a > SPREAD_SPACING for a, b in zip(plain, plain[1:])), plain
    # 邻域互不重叠 => 覆盖面正好 3 倍码数（边界号除外，夹具不贴边）
    assert len(wheel.anchor_coverage) == 3 * len(plain)


def test_anchor_pair_puts_every_neighbour_into_the_paying_pool() -> None:
    """用户要的"加1减1也要中"：邻号必须自己在码集里，否则赔 0。"""
    wheel = build_wheel(request(lanes=inland_lanes(), arrangement=ANCHOR_PAIR, code_count=6))
    shifted = [item for item in wheel.codes if item.shifted_from is not None]
    assert len(shifted) == 3
    for item in shifted:
        assert abs(item.number - item.shifted_from) == 1
        assert item.number in wheel.plain
    assert len(wheel.anchor_coverage) == 2 * len(wheel.plain)


def test_coverage_hit_rate_is_high_enough_to_be_uninformative() -> None:
    """6 码分散覆盖 18 个号，"锚点或邻号中了"几乎每期必然发生 —— 所以它不含信息。"""
    wheel = build_wheel(request(arrangement=SPREAD, code_count=6))
    assert wheel.coverage_hit_rate > 0.99


def test_tickets_are_every_five_subset_exactly_once() -> None:
    wheel = build_wheel(request(lanes=three_lanes(quota=3), code_count=7))
    tickets = wheel.tickets
    assert len(tickets) == comb(7, PICK5_SIZE) == 21
    assert len(set(tickets)) == len(tickets)
    assert set(tickets) == set(combinations(wheel.plain, PICK5_SIZE))


def test_blocked_numbers_absent_from_every_code() -> None:
    blocked = (1, 4, 7, 11, 14, 17)
    wheel = build_wheel(request(blocked=blocked))
    assert set(wheel.plain).isdisjoint(blocked)
    assert wheel.blocked == tuple(sorted(blocked))


def test_every_code_traces_back_to_its_lane_rank() -> None:
    lanes = {item.name: item for item in three_lanes()}
    wheel = build_wheel(request(arrangement=SPREAD))
    for item in wheel.codes:
        assert lanes[item.lane].ranked[item.lane_rank - 1] == item.number


def test_falsified_lane_is_labelled_not_silently_dropped() -> None:
    wheel = build_wheel(request())
    verdicts = {item.lane: item.verdict for item in wheel.evidence}
    assert verdicts["cold50"] == "已证伪"
    assert verdicts["fusion_line"] == "未证伪但无 edge"


def test_rotation_is_deterministic_and_every_step_changes_the_codes() -> None:
    batches = [build_wheel(request(rotation=r)).plain for r in range(4)]
    assert build_wheel(request(rotation=0)).plain == batches[0]
    for previous, current in zip(batches, batches[1:]):
        assert previous != current


def test_unknown_lane_refuses_to_produce_unlabelled_wheel() -> None:
    lanes = (*three_lanes(), lane("made_up_line", tuple(range(60, 81)), 1))
    with pytest.raises(KeyError, match="made_up_line"):
        build_wheel(request(lanes=lanes))


def test_odd_code_count_rejected_for_anchor_pair() -> None:
    with pytest.raises(ValueError, match="必须是偶数"):
        build_wheel(request(arrangement=ANCHOR_PAIR, code_count=7))


def test_wheel_smaller_than_a_single_ticket_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"必须 >= 5"):
        build_wheel(request(code_count=4))


def test_unknown_arrangement_and_negative_rotation_are_rejected() -> None:
    with pytest.raises(ValueError, match="arrangement"):
        build_wheel(request(arrangement="lucky"))
    with pytest.raises(ValueError, match="rotation"):
        build_wheel(request(rotation=-1))


def test_quota_shortfall_raises_instead_of_padding() -> None:
    with pytest.raises(ValueError, match="quota 合计"):
        build_wheel(request(lanes=(lane("cold50", tuple(range(1, 80, 10)), 2),), code_count=6))


def test_spacing_exhausted_lane_raises() -> None:
    lanes = (
        lane("cold50", (10, 11, 12), 2),
        lane("fusion_line", tuple(range(4, 80, 10)), 2),
        lane("residual_attention_reference", tuple(range(7, 80, 10)), 2),
    )
    with pytest.raises(ValueError, match="只剩"):
        build_wheel(request(lanes=lanes, arrangement=SPREAD))


def test_anchor_with_no_free_neighbour_raises() -> None:
    lanes = (lane("cold50", (40,), 1), lane("fusion_line", (50, 60), 2))
    with pytest.raises(ValueError, match=r"±1 邻号都不可用"):
        build_wheel(request(lanes=lanes, arrangement=ANCHOR_PAIR, code_count=6, blocked=(39, 41)))
