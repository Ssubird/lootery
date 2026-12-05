from __future__ import annotations

import pytest

from webapp.services.base_model_freshness import _is_stale


@pytest.mark.parametrize(
    ("severity", "expected"),
    (
        ("fresh", False),
        ("slightly_stale", False),
        ("stale", True),
        ("unknown", True),
    ),
)
def test_only_blocking_freshness_severities_mark_model_stale(
    severity: str,
    expected: bool,
) -> None:
    assert _is_stale({"severity": severity}, age_seconds=0) is expected
