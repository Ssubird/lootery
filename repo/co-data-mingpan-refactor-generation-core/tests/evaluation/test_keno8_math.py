"""Tests for the authoritative Keno8 null model.

These tests exist to stop three specific regressions from coming back:

* the 选九中九 = 0 prize error (understates 选九 RTP by 10.86pp),
* local payout constants that disagree with the official table,
* comparing a K-ticket portfolio against a single ticket's probability.
"""

from __future__ import annotations

import math

import pytest

from co_data_mingpan.evaluation.keno8_math import (
    BASE_STAKE,
    OFFICIAL_PRIZES,
    PLAY_SIZES,
    PUBLISHED_PAYOUT_RATIO,
    at_least_one_probability,
    audit_payload,
    break_even_per_number_probability,
    draws_needed_for_shift,
    expected_best_hits,
    expected_hits,
    hit_probabilities,
    hits_variance,
    minimum_detectable_shift,
    portfolio_null,
    prize_for_hits,
    return_to_player,
    return_to_player_lower_bound,
    tilted_hit_probabilities,
    validate_prize_table,
)


def test_prize_table_reproduces_published_payout_ratio() -> None:
    payload = validate_prize_table()
    assert payload["validated"] is True
    for pick in PLAY_SIZES:
        rtp = return_to_player(pick)
        assert abs(rtp - PUBLISHED_PAYOUT_RATIO) < 0.03, (pick, rtp)


def test_xuan9_top_tier_is_fixed_not_floating() -> None:
    """选九中九 is a fixed 300k tier; only 选十中十 floats.

    Zeroing it (the historical ``roi.py`` table) drops 选九 RTP by ~10.9pp, which
    makes 选九 look like the worst play type when it is actually average.
    """
    assert prize_for_hits(9, 9) == 300_000.0
    assert return_to_player(9) == pytest.approx(0.574, abs=0.005)
    historical = {**OFFICIAL_PRIZES[9], 9: 0.0}
    assert return_to_player(9, prizes=historical) == pytest.approx(0.4654, abs=1e-3)
    # 选十中十 genuinely is floating, so zeroing it *is* the conservative bound.
    assert return_to_player_lower_bound(10) == pytest.approx(0.2947, abs=1e-3)


def test_xuan5_official_tiers() -> None:
    assert (prize_for_hits(5, 3), prize_for_hits(5, 4), prize_for_hits(5, 5)) == (3.0, 21.0, 1000.0)


def test_hit_law_is_a_distribution_with_correct_moments() -> None:
    for pick in PLAY_SIZES:
        pmf = hit_probabilities(pick)
        assert sum(pmf) == pytest.approx(1.0, abs=1e-12)
        assert sum(h * p for h, p in enumerate(pmf)) == pytest.approx(expected_hits(pick), abs=1e-9)
        assert sum((h - expected_hits(pick)) ** 2 * p for h, p in enumerate(pmf)) == pytest.approx(
            hits_variance(pick), abs=1e-9
        )


def test_tilted_law_degenerates_to_the_null() -> None:
    for pick in PLAY_SIZES:
        assert tilted_hit_probabilities(pick, 1.0) == pytest.approx(hit_probabilities(pick), abs=1e-12)


def test_single_ticket_hit4_probability_is_1_27_percent() -> None:
    single = portfolio_null(4, 5, 1).single_ticket_probability
    assert single == pytest.approx(0.012737, abs=1e-5)


def test_five_tickets_already_give_6_2_percent() -> None:
    """The number the docs celebrated as a 4.9x edge is the 5-ticket null."""
    null5 = portfolio_null(4, 5, 5).any_ticket_probability
    null10 = portfolio_null(4, 5, 10).any_ticket_probability
    assert null5 == pytest.approx(0.0621, abs=5e-4)
    assert null10 == pytest.approx(0.1203, abs=1e-3)


def test_observed_6_25_percent_is_not_an_edge_over_five_tickets() -> None:
    null5 = portfolio_null(4, 5, 5)
    assert 0.9 < null5.lift(0.0625) < 1.1
    assert abs(null5.z_score(0.0625, 240)) < 2.0
    # ... but it looks enormous against a single ticket, which is the error.
    assert portfolio_null(4, 5, 1).lift(0.0625) > 4.5


def test_expected_best_hits_grows_with_portfolio_size() -> None:
    assert expected_best_hits(5, 1) == pytest.approx(1.25, abs=1e-9)
    values = [expected_best_hits(5, k) for k in (1, 2, 5, 10, 20)]
    assert values == sorted(values)
    assert values[-1] > 2.0


def test_at_least_one_matches_portfolio_null() -> None:
    for k in (1, 3, 10):
        assert at_least_one_probability(4, 5, k) == pytest.approx(
            portfolio_null(4, 5, k).any_ticket_probability, abs=1e-12
        )


def test_break_even_edge_is_of_the_documented_size() -> None:
    q = break_even_per_number_probability(5)
    assert q is not None
    assert q == pytest.approx(0.2834, abs=2e-3)
    # a 500万-capped 选十 top tier is the cheapest play type to break even
    assert break_even_per_number_probability(10) < break_even_per_number_probability(5)


def test_minimum_detectable_shift_matches_the_2102_draw_budget() -> None:
    shift = minimum_detectable_shift(2102)
    assert shift == pytest.approx(0.054, abs=5e-3)
    assert minimum_detectable_shift(2102 * 8) < shift


def test_draws_needed_is_monotone_in_effect_size() -> None:
    small = draws_needed_for_shift(0.017)
    large = draws_needed_for_shift(0.05)
    assert small > large > 0
    assert draws_needed_for_shift(0.0) == 0


def test_required_break_even_edge_exceeds_what_2102_draws_can_resolve() -> None:
    """This is the core honest bound.

    选五 breaks even at ~+3.3pp of per-number probability, but 2102 draws can only
    resolve ~+5.4pp. An edge big enough to matter is smaller than the resolution
    of the entire dataset, so a "discovered" edge of that size cannot be real.
    """
    required = break_even_per_number_probability(5) - 0.25
    mde = minimum_detectable_shift(2102)
    assert required < mde


def test_audit_payload_is_self_consistent() -> None:
    payload = audit_payload()
    assert payload["pool_size"] == 80
    assert payload["base_stake"] == BASE_STAKE
    plays = payload["plays"]
    assert set(plays) == set(PLAY_SIZES)
    for pick in PLAY_SIZES:
        entry = plays[pick]
        assert entry["rtp_lower_bound"] <= entry["rtp"] + 1e-9
        assert 0.0 < entry["p_hit_top"] < 1.0


def test_prize_table_has_no_accidental_duplicate_tiers() -> None:
    for pick, table in OFFICIAL_PRIZES.items():
        assert max(table) <= pick
        assert all(value > 0 for value in table.values())
        assert math.comb(80, pick) > 0
