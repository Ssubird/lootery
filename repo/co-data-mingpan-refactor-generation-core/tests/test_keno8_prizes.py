"""The Keno8 prize-side export: layout, realised RTP, and the floating-tier cap.

The parser is the fragile part -- a single wrong column offset silently misattributes
every prize in the file -- so the layout is pinned by a synthetic round-trip.
"""

from __future__ import annotations

import pytest

from co_data_mingpan.multi_lottery import keno8_prizes as kp


def _line(
    *,
    period: str = "2026001",
    numbers: list[int] | None = None,
    sales: str = "100000000.00",
    pool: str = "50000000.00",
    jackpot_count: int = 0,
    jackpot_prize: float = 0.0,
    commas: bool = True,
) -> str:
    numbers = numbers or list(range(1, 21))
    fields = [period, "2026-01-01", *[f"{n:02d}" for n in numbers]]
    fields.append(f"{float(sales):,.2f}" if commas else sales)
    fields.append(f"{float(pool):,.2f}" if commas else pool)
    for play in kp.PLAY_ORDER:
        for index in range(kp.TIER_COUNTS[play]):
            if play == 10 and index == 0:
                fields.extend([str(jackpot_count), str(jackpot_prize)])
            else:
                fields.extend(["0", "0.0"])
    return " ".join(fields)


def test_synthetic_line_has_the_expected_column_count() -> None:
    assert len(_line().split()) == kp.COLUMNS


def test_parse_reads_every_field() -> None:
    rows, skipped = kp.parse_text(_line(commas=False))
    assert skipped == 0
    assert len(rows) == 1
    row = rows[0]
    assert row["period"] == "2026001"
    assert row["numbers"] == list(range(1, 21))
    assert row["sales"] == pytest.approx(100_000_000.0)
    assert row["pool"] == pytest.approx(50_000_000.0)
    assert len(row["tiers"]["10"]) == 7
    assert len(row["tiers"]["1"]) == 1


def test_thousands_separators_are_not_field_separators() -> None:
    """Replacing commas with spaces silently splits numbers and drops the row."""
    rows, skipped = kp.parse_text(_line(commas=True))
    assert skipped == 0 and len(rows) == 1
    assert rows[0]["sales"] == pytest.approx(100_000_000.0)


def test_short_lines_are_skipped_not_fatal() -> None:
    rows, skipped = kp.parse_text("not a data line\n" + _line(commas=False))
    assert skipped == 1 and len(rows) == 1


def test_a_malformed_draw_raises() -> None:
    with pytest.raises(ValueError):
        kp.parse_text(_line(numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 81], commas=False))


def test_published_table_covers_every_tier_the_parser_expects() -> None:
    table = kp.published_table()
    for play in kp.PLAY_ORDER:
        for hits in kp.HIT_LABELS[play]:
            assert (play, hits) in table, (play, hits)
    assert table[(1, 1)] == 4.6
    assert table[(10, 10)] == kp.CAP


def _row(sales: float, jackpot_count: int, jackpot_prize: float) -> dict:
    tiers = {str(play): [{"count": 0, "prize": 0.0} for _ in range(kp.TIER_COUNTS[play])] for play in kp.PLAY_ORDER}
    tiers["10"][0] = {"count": jackpot_count, "prize": jackpot_prize}
    tiers["5"][0] = {"count": 1000, "prize": 1000.0}
    return {"period": "2026001", "sales": sales, "tiers": tiers}


def test_actual_rtp_sums_every_tier() -> None:
    rows = [_row(1_000_000.0, 0, 0.0), _row(1_000_000.0, 1, 5_000_000.0)]
    stats = kp.actual_rtp(rows)
    assert stats["sales"] == pytest.approx(2_000_000.0)
    # 1000 winners x 1000 each per row, plus one 5,000,000 jackpot
    assert stats["paid"] == pytest.approx(2_000_000.0 + 5_000_000.0)
    assert stats["rtp"] == pytest.approx(stats["paid"] / stats["sales"])


def test_actual_rtp_rejects_empty_rows() -> None:
    with pytest.raises(ValueError):
        kp.actual_rtp([])


def test_floating_tier_reports_the_cap_binding() -> None:
    rows = [_row(1_000_000.0, 1, kp.CAP), _row(1_000_000.0, 3, kp.CAP), _row(1_000_000.0, 20, 500_000.0)]
    summary = kp.floating_tier_summary(rows)
    assert summary["winner_periods"] == 3
    assert summary["cap_binding_share"] == pytest.approx(2 / 3)
    assert summary["mean_prize_single"] == pytest.approx(kp.CAP)
    assert summary["crowd_penalty"] > 0


def test_floating_tier_handles_no_winners() -> None:
    assert kp.floating_tier_summary([_row(1_000_000.0, 0, 0.0)])["periods"] == 0


def test_ceiling_is_the_floating_rtp_times_the_worst_penalty() -> None:
    # sales must be large enough that the synthetic RTP is realistic
    rows = [_row(100_000_000.0, 1, kp.CAP), _row(100_000_000.0, 20, 1_000_000.0)]
    ceiling = kp.antipopularity_ceiling(rows)
    assert ceiling["ceiling"] == pytest.approx(ceiling["floating_rtp"] * ceiling["crowd_penalty"])
    assert 0.0 <= ceiling["ceiling"] < 1.0


def test_ceiling_is_small_next_to_the_share_affected() -> None:
    """The whole point: a capped floating tier cannot carry a large edge."""
    rows = [_row(100_000_000.0, 1, kp.CAP), _row(100_000_000.0, 20, 1_000_000.0)]
    ceiling = kp.antipopularity_ceiling(rows)
    assert ceiling["floating_share_of_paid"] < 1.0
    assert ceiling["ceiling"] <= ceiling["floating_rtp"]
