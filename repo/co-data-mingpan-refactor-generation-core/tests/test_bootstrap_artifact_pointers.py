from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.bootstrap_artifact_pointers import _artifact_trained_through


@pytest.mark.parametrize(
    ("component", "payload"),
    [
        ("policy_rows", [{"period": "2026206"}, {"period": "2026212"}]),
        (
            "residual_memory",
            {"historical_rankings_by_period": {"2026206": [], "2026212": []}},
        ),
        (
            "base_events",
            {"recent_examples": [{"period": "2026206"}, {"period": "2026212"}]},
        ),
    ],
)
def test_bootstrap_derives_cutoff_from_artifact_content(
    tmp_path: Path,
    component: str,
    payload: object,
) -> None:
    artifact = tmp_path / f"{component}.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")

    assert _artifact_trained_through(component, artifact) == "2026212"


def test_bootstrap_rejects_artifact_without_periods(tmp_path: Path) -> None:
    artifact = tmp_path / "policy_rows.json"
    artifact.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot derive trained_through"):
        _artifact_trained_through("policy_rows", artifact)
