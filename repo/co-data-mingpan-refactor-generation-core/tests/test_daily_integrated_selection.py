"""The daily report must carry an integrated pick5 with its evidence, and never crash."""

from __future__ import annotations

from types import SimpleNamespace

from co_data_mingpan.prediction import meta_selector
from co_data_mingpan.reports.daily import (
    INTEGRATED_PICK,
    INTEGRATED_SOURCE_NAMES,
    INTEGRATED_WEIGHTS,
    integrated_selection_block,
)


def _source(name: str, period: str, ranking: tuple[int, ...], actual: tuple[int, ...]):
    return SimpleNamespace(
        name=name,
        period=period,
        ranked_numbers=ranking,
        actual_numbers=frozenset(actual),
        top=lambda size, _r=ranking: _r[:size],
    )


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        paths=SimpleNamespace(raw_history="unused"),
        three_lines=SimpleNamespace(mode="native"),
    )


def _sources(at_null: bool = True):
    """Three primary lines plus settled history for each."""
    base = tuple(range(1, 81))
    current = [
        _source("mingpan_line", "2026285", base, ()),
        _source("data_line", "2026285", tuple(reversed(base)), ()),
        _source("fusion_line", "2026285", (41, 9, 27, 11, 52) + base[:0] + base[52:], ()),
    ]
    historical = []
    for index in range(200):
        # Settled rows engineered to sit exactly on the null for mingpan_line:
        # top-5 is 1..5, so 2 hits a quarter of the time and 1 hit otherwise -> 1.25.
        actual = (1, 2) if index % 4 == 0 else (1,)
        for name in INTEGRATED_SOURCE_NAMES:
            historical.append(
                _source(name, str(2026000 + index), (base if name == "mingpan_line" else tuple(reversed(base))), actual)
            )
    return SimpleNamespace(current=current, historical=historical)


def test_integrated_block_produces_five_numbers_and_evidence() -> None:
    block = integrated_selection_block(_config(), _sources())
    assert block["mode"] in meta_selector.MODES
    assert len(block["numbers"]) == INTEGRATED_PICK
    assert block["pick"] == INTEGRATED_PICK
    assert block["period"] == "2026285"
    assert block["sources"]
    assert "threshold" in block["evidence"]
    assert block["reason"]


def test_integrated_block_uses_three_primary_lines() -> None:
    block = integrated_selection_block(_config(), _sources())
    assert set(block["sources"]) <= set(INTEGRATED_SOURCE_NAMES)
    assert set(INTEGRATED_WEIGHTS) == set(INTEGRATED_SOURCE_NAMES)


def test_integrated_block_degrades_without_sources() -> None:
    block = integrated_selection_block(_config(), SimpleNamespace(current=[], historical=[]))
    assert block["mode"] == "abstain"
    assert block["numbers"] == []
    assert block["reason"]


def test_integrated_block_survives_a_broken_source_set() -> None:
    broken = SimpleNamespace(current=None, historical=None)
    block = integrated_selection_block(_config(), broken)
    assert block["mode"] == "abstain"
    assert "unavailable" in block["reason"]
