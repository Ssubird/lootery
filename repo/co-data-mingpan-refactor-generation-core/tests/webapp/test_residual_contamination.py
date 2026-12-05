from __future__ import annotations

import json

import pytest

from webapp.services import residual_contamination


def test_build_reports_contamination_counts(tmp_path) -> None:
    path = tmp_path / "audit.json"
    path.write_text(
        json.dumps(
            {
                "audit_date": "2026-08-07",
                "contamination_reason": "natural_order_fallback",
                "contaminated_v55b_directories": ["memory-a", "memory-b"],
                "contaminated_v57b_directories": ["downstream-a"],
                "all_references_across_reports": {
                    "memory-a": ["one.json", "two.json"],
                    "downstream-a": ["three.json"],
                },
            }
        ),
        encoding="utf-8",
    )

    view = residual_contamination.build(path)

    assert view["contaminated_memory_count"] == 2
    assert view["contaminated_downstream_count"] == 1
    assert view["referencing_artifact_count"] == 3


def test_build_rejects_malformed_audit(tmp_path) -> None:
    path = tmp_path / "audit.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(TypeError):
        residual_contamination.build(path)
