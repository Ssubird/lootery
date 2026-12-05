"""The wide pool rides alongside pool12 without breaking any existing consumer."""

from __future__ import annotations

from co_data_mingpan.fusion.three_lines import (
    LineResult,
    NARROW_POOL_WIDTH,
    WIDE_POOL_WIDTH,
)
from co_data_mingpan.reports.daily import line_payload


def _line(pool12=tuple(range(1, 13)), pool=tuple(range(1, 17))) -> LineResult:
    return LineResult(
        key="fusion",
        label="融合线",
        pool12=pool12,
        metric={"avg": 3.0, "n": 40},
        method="test",
        pool=pool,
        wide_metric={"avg": 4.0, "n": 40},
    )


def test_widths_are_ordered() -> None:
    assert NARROW_POOL_WIDTH == 12
    assert WIDE_POOL_WIDTH == 16
    assert WIDE_POOL_WIDTH > NARROW_POOL_WIDTH


def test_payload_keeps_pool12_for_existing_consumers() -> None:
    payload = line_payload(_line())
    assert len(payload["pool12"]) == NARROW_POOL_WIDTH
    assert payload["pick5"] == list(range(1, 6))
    assert payload["validation"] == {"avg": 3.0, "n": 40}


def test_payload_adds_the_wide_pool_and_its_metric() -> None:
    payload = line_payload(_line())
    assert len(payload["pool"]) == WIDE_POOL_WIDTH
    assert payload["pool_width"] == WIDE_POOL_WIDTH
    assert payload["wide_validation"] == {"avg": 4.0, "n": 40}


def test_wide_pool_extends_rather_than_replaces_the_narrow_one() -> None:
    payload = line_payload(_line())
    assert payload["pool"][:NARROW_POOL_WIDTH] == payload["pool12"]


def test_payload_falls_back_to_pool12_when_no_wide_pool_is_set() -> None:
    line = LineResult(
        key="data",
        label="数据线",
        pool12=tuple(range(1, 13)),
        metric={},
        method="test",
    )
    payload = line_payload(line)
    assert payload["pool"] == payload["pool12"]
    assert payload["pool_width"] == NARROW_POOL_WIDTH
