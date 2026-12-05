from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.anchor_pipeline.base_model_versions import (
    load_versions,
    select_version_for_lag,
)


def test_responsibility_named_derivative_version_is_loadable(tmp_path: Path) -> None:
    experiments = tmp_path / "experiments"
    policy_dir = experiments / "policy_rows_20260811"
    base_dir = experiments / "base_events_20260811"
    residual_dir = experiments / "residual_memory_20260811"
    for directory in (policy_dir, base_dir, residual_dir):
        directory.mkdir(parents=True)

    report = {
        "candidate_diagnostics": {
            "residual_memory_audit": {
                "first_period": "2026001",
                "last_period": "2026218",
            }
        }
    }
    (policy_dir / "policy_rows_report.json").write_text(json.dumps(report), encoding="utf-8")
    (policy_dir / "policy_rows.json").write_text("[]", encoding="utf-8")
    (base_dir / "gpt_data_validation_report.json").write_text("{}", encoding="utf-8")
    (residual_dir / "residual_memory.json").write_text("{}", encoding="utf-8")

    versions = load_versions(experiments)
    selected = select_version_for_lag("2026220", versions, 1)

    assert len(versions) == 1
    assert selected is not None
    assert selected.stamp == "policy_rows_20260811"
    assert selected.cutoff == "2026218"
    assert selected.policy_rows_path == policy_dir / "policy_rows.json"
