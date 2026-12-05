"""annotated_pair：共号数精确性、杀号排除、来源标注、证据标签、失败暴露。"""

from __future__ import annotations

import pytest

from co_data_mingpan.predict.annotated_pair import (
    OBJECTIVE_SHARED_NUMBERS,
    SHARED_NUMBER_PROFILE,
    PairRequest,
    SourceLane,
    build_pair,
)

PERIOD = "2026222"


def lane(name: str, ranked: tuple[int, ...], quota: int) -> SourceLane:
    return SourceLane(name=name, label=name, ranked=ranked, quota=quota, window=len(ranked))


def three_lanes() -> tuple[SourceLane, ...]:
    """真实来源线的号码是散的；夹具三线错开 3、线内步长 10，避免 ±1 互撞的人造死锁。"""
    return (
        lane("cold50", tuple(range(1, 80, 10)), 2),
        lane("fusion_line", tuple(range(4, 80, 10)), 2),
        lane("residual_attention_reference", tuple(range(7, 80, 10)), 2),
    )


def request(**overrides: object) -> PairRequest:
    payload: dict[str, object] = {"period": PERIOD, "lanes": three_lanes()}
    payload.update(overrides)
    return PairRequest(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("shared", sorted(SHARED_NUMBER_PROFILE))
def test_shared_number_count_is_exact(shared: int) -> None:
    pair = build_pair(request(shared_numbers=shared))
    overlap = set(pair.ticket_a.plain) & set(pair.ticket_b.plain)
    assert len(overlap) == shared
    assert len(pair.ticket_a.plain) == 5
    assert len(pair.ticket_b.plain) == 5


@pytest.mark.parametrize("objective", sorted(OBJECTIVE_SHARED_NUMBERS))
def test_objective_presets_track_profile_direction(objective: str) -> None:
    pair = build_pair(request(shared_numbers=OBJECTIVE_SHARED_NUMBERS[objective]))
    win4, payback, _ = pair.profile
    assert win4 == SHARED_NUMBER_PROFILE[pair.shared_numbers][0]
    assert payback == SHARED_NUMBER_PROFILE[pair.shared_numbers][1]


def test_jackpot_maximises_win4_and_payback_maximises_payback() -> None:
    win4 = {s: SHARED_NUMBER_PROFILE[s][0] for s in SHARED_NUMBER_PROFILE}
    payback = {s: SHARED_NUMBER_PROFILE[s][1] for s in SHARED_NUMBER_PROFILE}
    assert max(win4, key=win4.__getitem__) == OBJECTIVE_SHARED_NUMBERS["jackpot"]
    # payback 的全局最优是退化的共号 5（等于同一张买两倍），预设只到 4。
    assert OBJECTIVE_SHARED_NUMBERS["payback"] == 4
    assert payback[4] > payback[2] > payback[0]


def test_blocked_numbers_absent_from_both_tickets() -> None:
    blocked = (1, 4, 7, 11, 14, 17)
    pair = build_pair(request(blocked=blocked, shared_numbers=0))
    picked = set(pair.ticket_a.plain) | set(pair.ticket_b.plain)
    assert picked.isdisjoint(blocked)
    assert pair.blocked == tuple(sorted(blocked))


def test_every_number_traces_back_to_its_lane_rank() -> None:
    lanes = {item.name: item for item in three_lanes()}
    pair = build_pair(request(shared_numbers=0))
    for item in pair.ticket_a.numbers:
        assert lanes[item.lane].ranked[item.lane_rank - 1] == item.number
        assert item.shifted_from is None
    for item in pair.ticket_b.numbers:
        # B 的每个号要么原样保留，要么是 A 某个号的 ±1。
        assert item.shifted_from is None or abs(item.number - item.shifted_from) == 1


def test_rotation_is_deterministic_and_every_step_changes_the_batch() -> None:
    batches = [build_pair(request(rotation=r)).ticket_a.plain for r in range(8)]
    assert build_pair(request(rotation=0)).ticket_a.plain == batches[0]
    assert batches[0] == (1, 4, 7, 11, 14), batches[0]  # rotation=0 取各线头部
    for previous, current in zip(batches, batches[1:]):
        assert previous != current
    # 窗口 8 个号，转满一圈回到原点：轮换是纯位置步进，不是随机数。
    assert build_pair(request(rotation=8)).ticket_a.plain == batches[0]


def test_falsified_lane_is_labelled_not_silently_dropped() -> None:
    pair = build_pair(request())
    verdicts = {item.lane: item.verdict for item in pair.evidence}
    assert verdicts["cold50"] == "已证伪"
    assert verdicts["fusion_line"] == "未证伪但无 edge"
    assert len(pair.evidence) == len(three_lanes())


def test_unknown_lane_refuses_to_produce_unlabelled_ticket() -> None:
    lanes = (*three_lanes(), lane("made_up_line", tuple(range(64, 81)), 1))
    with pytest.raises(KeyError, match="made_up_line"):
        build_pair(request(lanes=lanes))


def test_quota_shortfall_raises_instead_of_padding() -> None:
    with pytest.raises(ValueError, match="quota 合计"):
        build_pair(request(lanes=(lane("cold50", tuple(range(1, 80, 10)), 2),)))


def test_lane_exhausted_by_kill_gate_raises() -> None:
    lanes = (
        lane("cold50", (1, 11, 21), 2),
        lane("fusion_line", tuple(range(4, 80, 10)), 2),
        lane("residual_attention_reference", tuple(range(7, 80, 10)), 2),
    )
    with pytest.raises(ValueError, match="只剩"):
        build_pair(request(lanes=lanes, blocked=(1, 11)))


def test_shift_with_no_available_neighbour_raises() -> None:
    lanes = (lane("cold50", (40,), 1), lane("fusion_line", (39, 41, 50, 60), 4))
    with pytest.raises(ValueError, match=r"±1 邻号都不可用"):
        build_pair(request(lanes=lanes, shared_numbers=0))


def test_invalid_shared_and_rotation_are_rejected() -> None:
    with pytest.raises(ValueError, match="shared_numbers"):
        build_pair(request(shared_numbers=6))
    with pytest.raises(ValueError, match="rotation"):
        build_pair(request(rotation=-1))
