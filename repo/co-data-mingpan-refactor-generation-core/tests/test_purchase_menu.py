"""The purchase menu must be exact, complete, and honest about the trade-off."""

from __future__ import annotations

import pytest

from co_data_mingpan.reports.daily import PURCHASE_BUDGET, purchase_menu_block


def test_menu_covers_every_reachable_play_type() -> None:
    menu = purchase_menu_block(12.0)
    plays = {entry["play"] for entry in menu["entries"] if "当前" not in entry["label"]}
    # 6 tickets x play <= 80 numbers, so play 1..10 all fit
    assert plays == set(range(1, 11))


def test_menu_includes_the_current_structure_for_comparison() -> None:
    menu = purchase_menu_block(12.0)
    assert any("当前" in entry["label"] for entry in menu["entries"])


def test_menu_is_sorted_by_win_frequency() -> None:
    menu = purchase_menu_block(12.0)
    values = [entry["p_any_prize"] for entry in menu["entries"]]
    assert values == sorted(values, reverse=True)


def test_every_structure_returns_about_the_published_payout_ratio() -> None:
    menu = purchase_menu_block(12.0)
    for entry in menu["entries"]:
        assert 0.55 <= entry["rtp"] <= 0.59, (entry["label"], entry["rtp"])


def test_the_current_structure_is_the_least_frequent_winner() -> None:
    """选五复式 concentrates payouts; that is why its win frequency is the lowest."""
    menu = purchase_menu_block(12.0)
    current = next(entry for entry in menu["entries"] if "当前" in entry["label"])
    others = [entry for entry in menu["entries"] if "当前" not in entry["label"]]
    assert current["p_any_prize"] == min(entry["p_any_prize"] for entry in others + [current])
    assert current["max_payout"] == 6000


def test_budget_scales_the_ticket_count() -> None:
    assert purchase_menu_block(12.0)["tickets"] == 6
    assert purchase_menu_block(20.0)["tickets"] == 10
    assert purchase_menu_block(2.0)["tickets"] == 1


def test_tiny_budget_degrades_gracefully() -> None:
    menu = purchase_menu_block(0.0)
    assert menu["tickets"] == 0
    assert menu["entries"] == []


def test_default_budget_is_a_whole_number_of_tickets() -> None:
    assert PURCHASE_BUDGET % 2 == 0
