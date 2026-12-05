"""The base-version leak guard must block without becoming unexplainable."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from co_data_mingpan.anchor_pipeline.root_anchor_services import development_versions


@dataclass(frozen=True)
class _Version:
    stamp: str
    cutoff: str


def test_versions_within_the_boundary_are_eligible() -> None:
    versions = [_Version("a", "2026100"), _Version("b", "2026161")]
    assert [v.stamp for v in development_versions(versions, "2026161")] == ["a", "b"]


def test_versions_after_the_boundary_are_excluded() -> None:
    versions = [_Version("a", "2026100"), _Version("b", "2026280")]
    assert [v.stamp for v in development_versions(versions, "2026161")] == ["a"]


def test_blocked_error_names_cutoffs_and_both_remedies() -> None:
    """A version trained past the boundary has seen the lockbox: never relax it."""
    versions = [_Version("only", "2026280")]
    with pytest.raises(ValueError) as excinfo:
        development_versions(versions, "2026161")
    message = str(excinfo.value)
    assert "2026161" in message
    assert "2026280" in message
    assert "leak guard" in message
    assert "rebuild a base version" in message
    assert "advance the research development boundary" in message


def test_blocked_error_is_readable_without_versions() -> None:
    with pytest.raises(ValueError, match="available cutoffs: none"):
        development_versions([], "2026161")
