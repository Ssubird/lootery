"""Purchase menu honesty, the fushi ladder, and the two purchase plans.

The failure this guards against: recommending 选九/选十 on a 57.4 %/57.5 % headline RTP
whose top tier arrives 0.004 / 0.0007 times per 1000 periods. The realisable return is
46.5 % / 29.5 %, which is what the menu must now say.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from co_data_mingpan.reports.daily import (
    PURCHASE_PLAN_PLAY,
    PURCHASE_PLAN_TICKETS,
    fushi_ladder,
    purchase_menu_block,
    purchase_plan_block,
)


def _entry(menu: dict, needle: str) -> dict:
    return next(entry for entry in menu["entries"] if needle in entry["label"])


def test_every_entry_exposes_realisable_return() -> None:
    for entry in purchase_menu_block(12.0)["entries"]:
        assert "realizable_rtp" in entry
        assert "expected_top_tier_per_1000" in entry
        assert 0.0 <= entry["realizable_rtp"] <= 1.0


def test_back_loaded_plays_are_flagged_as_such() -> None:
    """选九 and 选十 keep most of their headline RTP in an unreachable top tier."""
    menu = purchase_menu_block(12.0)
    for needle in ("选9", "选10"):
        entry = _entry(menu, needle)
        assert entry["rtp"] > 0.57
        assert entry["realizable_rtp"] < 0.5
        assert entry["expected_top_tier_per_1000"] < 0.01


def test_xuan5_keeps_its_headline_rtp_because_the_top_tier_is_reachable() -> None:
    entry = _entry(purchase_menu_block(12.0), "选5")
    assert entry["realizable_rtp"] == pytest.approx(entry["rtp"], abs=1e-6)
    assert entry["expected_top_tier_per_1000"] >= 1.0


def test_the_current_fushi_is_partly_back_loaded_too() -> None:
    entry = _entry(purchase_menu_block(12.0), "当前")
    assert entry["realizable_rtp"] < entry["rtp"]
    assert entry["expected_top_tier_per_1000"] < 1.0


def test_fushi_ladder_grows_cost_faster_than_probability() -> None:
    """Widening a 复式 buys absolute chance but loses per-yuan efficiency."""
    ladder = fushi_ladder(10)
    assert [row["covered"] for row in ladder] == [6, 7, 8, 9, 10]
    assert ladder[0]["tickets"] == 6
    assert ladder[0]["stake"] == 12.0
    efficiencies = [row["p_top_tier_per_yuan"] for row in ladder]
    assert efficiencies == sorted(efficiencies, reverse=True)
    probabilities = [row["p_ge_top_tier"] for row in ladder]
    assert probabilities == sorted(probabilities)


def _sources():
    base = tuple(range(1, 81))
    current = [SimpleNamespace(
        name="fusion_line", period="2026285", ranked_numbers=base,
        actual_numbers=frozenset(), surface=None,
        top=lambda size, _r=base: _r[:size],
    )]
    historical = [
        SimpleNamespace(
            name="fusion_line", period=str(2026000 + index), ranked_numbers=base,
            actual_numbers=frozenset({1}), top=lambda size, _r=base: _r[:size],
        )
        for index in range(200)
    ]
    return SimpleNamespace(current=current, historical=historical)


def test_purchase_plan_offers_both_shapes() -> None:
    plan = purchase_plan_block(SimpleNamespace(), _sources())
    assert plan["mode"] == "both"
    current = plan["current"]
    alternative = plan["alternative"]
    assert current["label"].endswith("复式")
    assert len(current["tickets"]) == 6  # C(6,5)
    assert len(alternative["tickets"]) == PURCHASE_PLAN_TICKETS
    assert all(len(ticket) == PURCHASE_PLAN_PLAY for ticket in alternative["tickets"])


def test_the_ladder_rides_along_with_the_plan() -> None:
    plan = purchase_plan_block(SimpleNamespace(), _sources())
    assert [row["covered"] for row in plan["ladder"]][0] == 6


def test_the_cost_note_states_the_two_shapes_cost_the_same() -> None:
    plan = purchase_plan_block(SimpleNamespace(), _sources())
    assert "12" in plan["cost_note"]
    assert "6 注" in plan["cost_note"]


def test_recommended_tickets_are_disjoint() -> None:
    plan = purchase_plan_block(SimpleNamespace(), _sources())
    flat = [number for ticket in plan["alternative"]["tickets"] for number in ticket]
    assert len(flat) == len(set(flat)) == PURCHASE_PLAN_TICKETS * PURCHASE_PLAN_PLAY


def test_purchase_plan_prefers_the_independent_shape() -> None:
    plan = purchase_plan_block(SimpleNamespace(), _sources())
    assert plan["alternative"]["realizable_rtp"] > plan["current"]["realizable_rtp"]
    assert plan["alternative"]["p_any_prize"] > plan["current"]["p_any_prize"]


def test_purchase_plan_degrades_without_a_fusion_line() -> None:
    plan = purchase_plan_block(SimpleNamespace(), SimpleNamespace(current=[], historical=[]))
    assert plan["mode"] == "abstain"
    assert plan["reason"]
