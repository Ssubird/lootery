"""守号 tracking: the odds are memoryless, the crowding multiplier is not.

The tests pin the two claims the feature rests on: holding one ticket has the same odds
as buying N distinct ones, and the only admissible reason to abandon a hold is that the
combination became crowded -- never that it "hasn't come out".
"""

from __future__ import annotations

import math

import pytest

from co_data_mingpan.multi_lottery import ssq_crowding, ssq_hold

TOTAL_OUTCOMES = ssq_hold.TOTAL_OUTCOMES


def _row(period: str, reds, blue: int, *, prize1: float = 5_000_000.0, prize2: float = 200_000.0) -> dict:
    return {
        "period": period,
        "date": "2026-01-01",
        "reds": list(reds),
        "blue": blue,
        "sales": 300_000_000,
        "pool": 0,
        "tiers": [
            {"count": 1, "prize": prize1},
            {"count": 1, "prize": prize2},
            {"count": 1, "prize": 3000},
            {"count": 1, "prize": 200},
            {"count": 1, "prize": 10},
            {"count": 1, "prize": 5},
        ],
    }


def test_total_outcomes_is_the_published_probability() -> None:
    assert TOTAL_OUTCOMES == 17_721_088


def test_payout_tiers_match_the_rule_table() -> None:
    held = [1, 2, 3, 4, 5, 6]
    five_reds = [1, 2, 3, 4, 5, 32]      # 5 of the held reds
    four_reds = [1, 2, 3, 4, 32, 33]     # 4 of the held reds
    three_reds = [1, 2, 3, 32, 33, 31]   # 3 of the held reds
    none = [20, 21, 22, 23, 24, 25]      # 0 of the held reds

    # 6 reds + blue -> 一等奖 (pari-mutuel, from the record)
    assert ssq_hold.payout_for(held, 9, _row("p", held, 9)) == 5_000_000
    # 6 reds, wrong blue -> 二等奖 (pari-mutuel, from the record)
    assert ssq_hold.payout_for(held, 8, _row("p", held, 9)) == 200_000
    # 5 reds + blue -> 三等奖 3000
    assert ssq_hold.payout_for(held, 1, _row("p", five_reds, 1)) == 3000
    # 5 reds, wrong blue -> 四等奖 200
    assert ssq_hold.payout_for(held, 2, _row("p", five_reds, 1)) == 200
    # 4 reds + blue -> 四等奖 200
    assert ssq_hold.payout_for(held, 1, _row("p", four_reds, 1)) == 200
    # 4 reds, wrong blue -> 五等奖 10
    assert ssq_hold.payout_for(held, 2, _row("p", four_reds, 1)) == 10
    # 3 reds + blue -> 五等奖 10
    assert ssq_hold.payout_for(held, 1, _row("p", three_reds, 1)) == 10
    # 3 reds, wrong blue -> nothing
    assert ssq_hold.payout_for(held, 2, _row("p", three_reds, 1)) == 0
    # blue only -> 六等奖 5
    assert ssq_hold.payout_for(held, 1, _row("p", none, 1)) == 5
    # nothing at all -> 0
    assert ssq_hold.payout_for(held, 2, _row("p", none, 1)) == 0


def test_hold_round_trips_through_dict() -> None:
    hold = ssq_hold.HoldTicket(
        reds=(9, 21, 24, 29, 31, 33), blue=1, start_period="2026122",
        start_date="2026-10-25", red_crowd=0.5, blue_crowd=0.8, reason="test",
    )
    restored = ssq_hold.HoldTicket.from_dict(hold.as_dict())
    assert restored.reds == hold.reds
    assert restored.blue == hold.blue
    assert restored.red_crowd == pytest.approx(0.5)


def test_evaluate_counts_only_periods_after_the_start() -> None:
    held = [1, 2, 3, 4, 5, 6]
    rows = [
        _row("2026001", [10, 11, 12, 13, 14, 15], 2),
        _row("2026002", held, 1),          # jackpot, counted
        _row("2026003", [10, 11, 12, 13, 14, 15], 1),  # blue only, counted
    ]
    hold = ssq_hold.HoldTicket(reds=held, blue=1, start_period="2026001", start_date="", red_crowd=1.0, blue_crowd=1.0)
    evaluation = ssq_hold.evaluate_hold(hold, rows)
    assert evaluation["periods_held"] == 2
    assert evaluation["stake"] == 4.0
    assert evaluation["paid"] == 5_000_000 + 5
    assert evaluation["win_periods"] == 2
    assert evaluation["best_payout"] == 5_000_000


def test_evaluate_reports_jackpot_odds_and_twenty_year_chance() -> None:
    hold = ssq_hold.HoldTicket(reds=(1, 2, 3, 4, 5, 6), blue=1, start_period="2025000", start_date="", red_crowd=1.0, blue_crowd=1.0)
    evaluation = ssq_hold.evaluate_hold(hold, [_row("2026001", [10, 11, 12, 13, 14, 15], 2)])
    assert evaluation["jackpot_odds"] == TOTAL_OUTCOMES
    expected = 1 - (1 - 1 / TOTAL_OUTCOMES) ** 3000
    assert evaluation["twenty_year_chance"] == pytest.approx(expected)
    assert evaluation["twenty_year_chance"] < 0.001


def test_holding_one_ticket_matches_buying_distinct_ones() -> None:
    """守号 is not a better bet -- the two differ by O((Np)^2)."""
    p = 1.0 / TOTAL_OUTCOMES
    for periods in (100, 1000, 3000, 20000):
        hold = 1.0 - (1.0 - p) ** periods
        distinct = periods * p
        assert abs(hold - distinct) < 1e-5
        assert hold == pytest.approx(distinct, rel=1e-3)


def test_advise_keeps_a_cold_ticket() -> None:
    model = ssq_crowding.CrowdingModel(
        intercept=math.log(0.5),
        coefficients=(0.0,) * len(ssq_crowding.FEATURES),
        feature_mean=(0.0,) * len(ssq_crowding.FEATURES),
        feature_sd=(1.0,) * len(ssq_crowding.FEATURES),
        blue_ratio={1: 0.8},
    )
    hold = ssq_hold.HoldTicket(reds=(9, 21, 24, 29, 31, 33), blue=1, start_period="2026001", start_date="", red_crowd=0.5, blue_crowd=0.8)
    advice = ssq_hold.advise(hold, model, {"periods_held": 900})
    assert advice["action"] == "keep"
    assert "继续守" in advice["text"]


def test_advise_switches_only_when_the_ticket_became_crowded() -> None:
    model = ssq_crowding.CrowdingModel(
        intercept=math.log(1.6),
        coefficients=(0.0,) * len(ssq_crowding.FEATURES),
        feature_mean=(0.0,) * len(ssq_crowding.FEATURES),
        feature_sd=(1.0,) * len(ssq_crowding.FEATURES),
        blue_ratio={1: 0.8},
    )
    hold = ssq_hold.HoldTicket(reds=(1, 2, 3, 4, 5, 6), blue=1, start_period="2026001", start_date="", red_crowd=0.5, blue_crowd=0.8)
    advice = ssq_hold.advise(hold, model, {"periods_held": 900})
    assert advice["action"] == "switch"
    assert "唯一正当理由" in advice["text"]


def _synthetic_rows(n: int = 500) -> list[dict]:
    rows = []
    for index in range(n):
        rows.append(_row(str(2020000 + index), [10, 11, 12, 13, 14, 15], 2))
    return rows


def _flat_model() -> ssq_crowding.CrowdingModel:
    return ssq_crowding.CrowdingModel(
        intercept=0.0,
        coefficients=(0.0,) * len(ssq_crowding.FEATURES),
        feature_mean=(0.0,) * len(ssq_crowding.FEATURES),
        feature_sd=(1.0,) * len(ssq_crowding.FEATURES),
        blue_ratio={1: 0.8, 9: 1.5},
    )


def test_create_hold_anchors_to_the_latest_period() -> None:
    rows = _synthetic_rows(30)
    hold = ssq_hold.create_hold(rows, _flat_model())
    assert hold.start_period == rows[-1]["period"]
    assert len(hold.reds) == 6
    assert hold.reason


def test_create_hold_needs_history() -> None:
    with pytest.raises(ValueError):
        ssq_hold.create_hold([], _flat_model())


def test_ensure_hold_creates_once_then_reuses(tmp_path) -> None:
    rows = _synthetic_rows(30)
    path = tmp_path / "hold.json"
    first, created = ssq_hold.ensure_hold(rows, _flat_model(), path)
    assert created is True and path.exists()
    second, created_again = ssq_hold.ensure_hold(rows, _flat_model(), path)
    assert created_again is False
    assert second.reds == first.reds
    assert second.start_period == first.start_period


def test_hold_stays_the_same_as_periods_accumulate(tmp_path) -> None:
    """守号 persists across refreshes: new draws must not silently change the ticket."""
    rows = _synthetic_rows(40)
    path = tmp_path / "hold.json"
    hold, _ = ssq_hold.ensure_hold(rows, _flat_model(), path)
    grown = rows + [_row(str(2021000 + index), [1, 2, 3, 4, 5, 6], 9) for index in range(10)]
    again, created = ssq_hold.ensure_hold(grown, _flat_model(), path)
    assert created is False
    assert again.reds == hold.reds and again.blue == hold.blue


def _crowded_model(intercept: float) -> ssq_crowding.CrowdingModel:
    return ssq_crowding.CrowdingModel(
        intercept=intercept,
        coefficients=(0.0,) * len(ssq_crowding.FEATURES),
        feature_mean=(0.0,) * len(ssq_crowding.FEATURES),
        feature_sd=(1.0,) * len(ssq_crowding.FEATURES),
        blue_ratio={1: 0.8, 9: 1.5},
    )


def test_switching_is_allowed_and_archives_the_old_ticket() -> None:
    """守号 is not a vow: switching is a normal operation, not a failure."""
    rows = _synthetic_rows(40)
    hold = ssq_hold.HoldTicket(
        reds=(9, 21, 24, 29, 31, 33), blue=1, start_period="2020000",
        start_date="", red_crowd=0.5, blue_crowd=0.8,
    )
    replacement = ssq_hold.switch_hold(hold, rows, _flat_model(), reason="旧号变拥挤")
    assert replacement.history, "the dropped ticket must be archived"
    archived = replacement.history[-1]
    assert archived["reds"] == list(hold.reds)
    assert archived["reason"] == "旧号变拥挤"
    assert "换号" in replacement.reason


def test_switching_requires_a_reason() -> None:
    rows = _synthetic_rows(40)
    hold = ssq_hold.HoldTicket(
        reds=(9, 21, 24, 29, 31, 33), blue=1, start_period="2020000",
        start_date="", red_crowd=0.5, blue_crowd=0.8,
    )
    with pytest.raises(ValueError):
        ssq_hold.switch_hold(hold, rows, _flat_model(), reason="  ")


def test_auto_switch_keeps_a_cold_ticket() -> None:
    rows = _synthetic_rows(40)
    hold = ssq_hold.HoldTicket(
        reds=(9, 21, 24, 29, 31, 33), blue=1, start_period="2020000",
        start_date="", red_crowd=0.5, blue_crowd=0.8,
    )
    same, advice, switched = ssq_hold.auto_switch(hold, rows, _crowded_model(math.log(0.5)))
    assert switched is False
    assert same is hold
    assert advice["action"] == "keep"


def test_auto_switch_swaps_a_ticket_that_became_crowded() -> None:
    rows = _synthetic_rows(40)
    hold = ssq_hold.HoldTicket(
        reds=(1, 2, 3, 4, 5, 6), blue=1, start_period="2020000",
        start_date="", red_crowd=0.5, blue_crowd=0.8,
    )
    replacement, advice, switched = ssq_hold.auto_switch(hold, rows, _crowded_model(math.log(1.6)))
    assert switched is True
    assert advice["action"] == "switch"
    assert replacement.reds != hold.reds
    assert replacement.history and "拥挤度" in replacement.history[-1]["reason"]


def test_a_long_absence_never_triggers_a_switch() -> None:
    """The draw is memoryless: waiting time must not appear anywhere in the decision."""
    rows = [_row(str(2026000 + index), [20, 21, 22, 23, 24, 25], 9) for index in range(900)]
    hold = ssq_hold.HoldTicket(
        reds=(9, 21, 24, 29, 31, 33), blue=1, start_period="2025000",
        start_date="", red_crowd=0.5, blue_crowd=0.8,
    )
    _, advice, switched = ssq_hold.auto_switch(hold, rows, _crowded_model(math.log(0.5)))
    assert switched is False
    assert "没中" not in advice["text"]
