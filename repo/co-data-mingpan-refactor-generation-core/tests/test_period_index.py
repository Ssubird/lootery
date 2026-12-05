from __future__ import annotations

import pytest

from co_data_mingpan.data.periods import PeriodIndex


def test_period_index_uses_sequence_not_numeric_distance() -> None:
    periods = PeriodIndex.from_periods(("2026350", "2027001", "2027003"))
    assert periods.distance("2026350", "2027003") == 2
    assert periods.next("2026350") == "2027001"


def test_period_index_rejects_unknown_period() -> None:
    with pytest.raises(KeyError):
        PeriodIndex.from_periods(("1", "2")).distance("1", "3")
