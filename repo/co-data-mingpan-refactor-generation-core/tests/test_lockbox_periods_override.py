"""Lockbox size is operator-controllable, but a thin one needs an explicit opt-in.

``trained_through`` is "the period before the last N periods", so every period taken
out of the lockbox advances the research development boundary by one. Advancing the
boundary to cover a base version's cutoff is therefore possible by shrinking the
lockbox — and that is exactly why it must be guarded: at 3 periods the "lockbox"
cannot support any verdict, it only moves a number.
"""

from __future__ import annotations

import pytest

from co_data_mingpan.anchor_pipeline.root_anchor_services import (
    LOCKBOX_ENV,
    MIN_MEANINGFUL_LOCKBOX,
    THIN_LOCKBOX_ENV,
    lockbox_periods,
)


def test_default_lockbox_is_used_when_env_absent(monkeypatch) -> None:
    monkeypatch.delenv(LOCKBOX_ENV, raising=False)
    assert lockbox_periods() == 120


def test_env_override_advances_the_boundary(monkeypatch) -> None:
    monkeypatch.setenv(LOCKBOX_ENV, "60")
    monkeypatch.delenv(THIN_LOCKBOX_ENV, raising=False)
    assert lockbox_periods() == 60


def test_thin_lockbox_is_refused_without_opt_in(monkeypatch) -> None:
    monkeypatch.setenv(LOCKBOX_ENV, "3")
    monkeypatch.delenv(THIN_LOCKBOX_ENV, raising=False)
    with pytest.raises(ValueError, match="below the meaningful minimum"):
        lockbox_periods()


def test_thin_lockbox_is_allowed_with_explicit_opt_in(monkeypatch) -> None:
    monkeypatch.setenv(LOCKBOX_ENV, "3")
    monkeypatch.setenv(THIN_LOCKBOX_ENV, "1")
    assert lockbox_periods() == 3


def test_opt_in_flag_alone_does_not_change_the_default(monkeypatch) -> None:
    monkeypatch.delenv(LOCKBOX_ENV, raising=False)
    monkeypatch.setenv(THIN_LOCKBOX_ENV, "1")
    assert lockbox_periods() == 120


def test_non_integer_and_negative_values_are_rejected(monkeypatch) -> None:
    monkeypatch.setenv(LOCKBOX_ENV, "lots")
    with pytest.raises(ValueError, match="must be an integer"):
        lockbox_periods()
    monkeypatch.setenv(LOCKBOX_ENV, "-5")
    with pytest.raises(ValueError, match="must be >= 0"):
        lockbox_periods()


def test_minimum_is_high_enough_to_be_meaningful() -> None:
    assert MIN_MEANINGFUL_LOCKBOX >= 20
