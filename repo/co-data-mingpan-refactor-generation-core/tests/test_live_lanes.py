"""live_lanes：配额分配、自选号优先、杀号线插位、冷号排序。"""

from __future__ import annotations

import json

import pytest

from co_data_mingpan.predict.live_lanes import (
    COLD_LANE,
    KILL_LANE,
    MODEL_LANES,
    USER_LANE,
    LiveLanes,
    cold_ranking,
    lane_quotas,
)
from co_data_mingpan.predict.lane_draw import SourceLane


def test_quotas_split_evenly_and_remainder_goes_to_earlier_lanes() -> None:
    assert lane_quotas(6, 0) == {COLD_LANE: 2, MODEL_LANES[0]: 2, MODEL_LANES[1]: 2}
    assert lane_quotas(5, 0) == {COLD_LANE: 2, MODEL_LANES[0]: 2, MODEL_LANES[1]: 1}
    assert lane_quotas(4, 0) == {COLD_LANE: 2, MODEL_LANES[0]: 1, MODEL_LANES[1]: 1}


def test_user_picks_reduce_what_the_model_lanes_must_supply() -> None:
    assert sum(lane_quotas(6, 2).values()) == 4
    assert sum(lane_quotas(5, 1).values()) == 4
    # 自选号占满时三条线一个号都不出
    assert sum(lane_quotas(3, 3).values()) == 0


def test_user_picking_more_than_the_ticket_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="已超过"):
        lane_quotas(5, 6)


def test_cold_ranking_is_ascending_by_recent_count(tmp_path) -> None:
    rows = [{"numbers": [1, 2, 3]}, {"numbers": [1, 2, 4]}, {"numbers": [1, 5, 6]}]
    history = tmp_path / "h.json"
    history.write_text(json.dumps(rows), encoding="utf-8")
    ranked = cold_ranking(history, window=3)
    assert len(ranked) == 80
    assert set(ranked) == set(range(1, 81))
    # 从未出现的号排最前（并列按号码升序），出现 3 次的 1 号排最后
    assert ranked[0] == 7
    assert ranked[-1] == 1
    assert ranked.index(2) > ranked.index(3)


def test_cold_ranking_only_reads_the_requested_window(tmp_path) -> None:
    rows = [{"numbers": [1]}] * 2 + [{"numbers": [2]}] * 50
    history = tmp_path / "h.json"
    history.write_text(json.dumps(rows), encoding="utf-8")
    ranked = cold_ranking(history, window=2)
    assert ranked.index(2) < ranked.index(1)  # 窗口外的 2 号仍是 0 次


def test_labels_fall_back_to_the_lane_name() -> None:
    lanes = (
        SourceLane(name=COLD_LANE, label="x", ranked=(1,), quota=1, window=1),
        SourceLane(name="unnamed_lane", label="x", ranked=(2,), quota=1, window=1),
    )
    labels = LiveLanes(period="2026222", lanes=lanes, blocked=()).labels
    assert labels[COLD_LANE].startswith("冷号线")
    assert labels["unnamed_lane"] == "unnamed_lane"


def test_kill_and_user_lane_names_are_distinct_registry_keys() -> None:
    from co_data_mingpan.predict.lane_draw import UNREGISTERED_LANE_NOTES

    assert USER_LANE in UNREGISTERED_LANE_NOTES
    assert KILL_LANE in UNREGISTERED_LANE_NOTES
