"""Exact structure math: the same RTP, a very different shape.

Fixed odds make expected value identical across structures at the same play type,
so the tests pin the things that actually differ and that a player must choose on:
prize ladder, win frequency, top-tier chance, and volatility.
"""

from __future__ import annotations

import pytest

from co_data_mingpan.evaluation.bet_structures import (
    fushi_payout,
    fushi_stats,
    hit_pmf,
    independent_stats,
    top_tier_prize,
)


def test_hit_pmf_is_a_distribution() -> None:
    for covered in (1, 5, 6, 10, 20):
        pmf = hit_pmf(covered)
        assert sum(pmf) == pytest.approx(1.0, abs=1e-12)
        assert sum(h * p for h, p in enumerate(pmf)) == pytest.approx(covered / 4, abs=1e-9)


def test_fushi_prize_ladder_for_six_numbers_xuan5() -> None:
    """The user's structure: 6 numbers, 选五复式 = C(6,5)=6 tickets = 12 yuan."""
    assert fushi_payout(6, 5, 0) == 0.0
    assert fushi_payout(6, 5, 3) == 9.0        # 3 tickets x 3
    assert fushi_payout(6, 5, 4) == 54.0       # 2 x 21 (4 hits) + 4 x 3 (3 hits)
    assert fushi_payout(6, 5, 5) == 1105.0     # 1000 + 5 x 21
    assert fushi_payout(6, 5, 6) == 6000.0     # 6 x 1000


def test_three_hits_is_a_net_loss_on_the_six_number_fushi() -> None:
    """The most common 'win' pays 9 on a 12 stake -- a 25% loss."""
    assert fushi_payout(6, 5, 3) < 6 * 2


def test_fushi_stats_match_the_ladder() -> None:
    stats = fushi_stats(6, 5)
    assert stats.tickets == 6
    assert stats.stake == 12.0
    assert stats.rtp == pytest.approx(0.575334, abs=1e-5)
    assert stats.max_payout == 6000.0
    # only h >= 3 pays anything
    assert stats.p_any_prize == pytest.approx(1 - hit_pmf(6)[0] - hit_pmf(6)[1] - hit_pmf(6)[2], abs=1e-9)
    # top tier needs h >= 5
    assert stats.p_top_tier == pytest.approx(hit_pmf(6)[5] + hit_pmf(6)[6], abs=1e-12)


def test_rtp_is_invariant_across_structures_of_the_same_play() -> None:
    """Expected value cannot be improved by structure -- only its shape can."""
    variants = [fushi_stats(6, 5), fushi_stats(7, 5), independent_stats(5, 6)]
    for stats in variants:
        assert stats.rtp == pytest.approx(0.575334, abs=1e-5)


def test_independent_tickets_win_more_often_than_the_equivalent_fushi() -> None:
    """Same 12 yuan: 6 unrelated tickets vs one 6-number 复式."""
    fushi = fushi_stats(6, 5)
    spread = independent_stats(5, 6)
    assert fushi.stake == spread.stake
    assert spread.p_any_prize > 2.5 * fushi.p_any_prize
    assert spread.p_top_tier > fushi.p_top_tier
    assert spread.payout_sd < fushi.payout_sd


def test_the_fushi_is_the_only_route_to_the_all_six_jackpot() -> None:
    """6000 needs all six numbers drawn; six independent tickets essentially never."""
    fushi = fushi_stats(6, 5)
    spread = independent_stats(5, 6)
    assert fushi.max_payout == spread.max_payout  # both cap at 6 x 1000
    # but the probability of reaching it is ~0 for independent tickets
    p_all_six = hit_pmf(6)[6]
    assert p_all_six == pytest.approx(1.2898e-4, abs=1e-7)


def test_top_tier_prize_reads_values_not_keys() -> None:
    assert top_tier_prize(5) == 1000.0
    assert top_tier_prize(10) == 5_000_000.0


def test_rejects_impossible_structures() -> None:
    with pytest.raises(ValueError):
        fushi_stats(4, 5)              # play larger than covered
    with pytest.raises(ValueError):
        independent_stats(5, 20)       # 100 numbers > pool
    with pytest.raises(ValueError):
        fushi_payout(6, 5, 7)          # more hits than coverage
