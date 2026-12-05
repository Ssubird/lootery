from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from co_data_mingpan.evaluation.refresh_audit import _decision_ticket, compare, snapshot


ROOT = Path(__file__).resolve().parents[1]


def load_refresh_module():
    path = ROOT / "scripts" / "run_analysis_one_click_refresh.py"
    spec = importlib.util.spec_from_file_location("analysis_refresh_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_analysis_refresh_modes_are_explicitly_separated() -> None:
    module = load_refresh_module()

    # Production modes are anchored on full_refresh; the 双色球 step is an optional
    # companion that must never abort the Keno8 production chain.
    for production in (
        module.PRODUCTION_REFRESH_STEPS,
        module.PRODUCTION_REFRESH_WITH_MODEL_STEPS,
    ):
        names = [step.name for step in production]
        assert names[0] == "full_refresh"
        assert production[0].required is True
        for step in production[1:]:
            assert step.required is False
            assert step.failure_policy == "record-and-continue"

    # The two production modes differ only by --retrain-model: same chain, and the
    # model is frozen unless the flag is present.
    assert "--retrain-model" not in module.PRODUCTION_REFRESH_STEPS[0].extra_args
    assert "--retrain-model" in module.PRODUCTION_REFRESH_WITH_MODEL_STEPS[0].extra_args
    assert [step.name for step in module.SHADOW_REFRESH_STEPS] == [
        "surface_non_inferiority",
        "source_anchor_pipeline",
        "focused_anchor_model",
        "shadow_evidence",
        "anchor_compression_shadow",
        "deep_anchor_residual_shadow",
        "adaptive_anchor_system_shadow",
    ]
    assert [step.name for step in module.RESEARCH_REFRESH_STEPS] == [
        "randomness_aware_source_audit",
        "adaptive_anchor_portfolio",
        "adaptive_anchor_validation",
    ]
    assert set(module.REFRESH_MODES) == {
        "production_refresh",
        "production_refresh_with_model",
        "shadow_refresh",
        "research_refresh",
    }


def test_research_refresh_requires_visible_audit_but_records_optional_models() -> None:
    module = load_refresh_module()

    assert all(not step.required for step in module.SHADOW_REFRESH_STEPS)
    assert all(step.failure_policy == "record-and-continue" for step in module.SHADOW_REFRESH_STEPS)
    assert module.RESEARCH_REFRESH_STEPS[0].required
    assert module.RESEARCH_REFRESH_STEPS[0].failure_policy == "abort"
    assert all(not step.required for step in module.RESEARCH_REFRESH_STEPS[1:])
    assert all(step.failure_policy == "record-and-continue" for step in module.RESEARCH_REFRESH_STEPS[1:])
    assert next(
        step for step in module.SHADOW_REFRESH_STEPS
        if step.name == "deep_anchor_residual_shadow"
    ).dependency_extra == "deep"


def test_required_status_ignores_explicit_shadow_failure() -> None:
    module = load_refresh_module()
    results = [
        {"name": "stage193", "required": True, "ok": True},
        {"name": "deep_shadow", "required": False, "ok": False},
    ]

    assert module._required_steps_ok(results)


def test_only_production_refresh_publishes_stable_pointer() -> None:
    module = load_refresh_module()

    assert module._should_publish_stable_pointer("production_refresh")
    assert not module._should_publish_stable_pointer("shadow_refresh")
    assert not module._should_publish_stable_pointer("research_refresh")


def test_shadow_publication_requires_successful_shadow_evidence() -> None:
    module = load_refresh_module()

    assert module._shadow_evidence_succeeded(
        "shadow_refresh",
        [{"name": "shadow_evidence", "ok": True}],
    )
    assert not module._shadow_evidence_succeeded(
        "production_refresh",
        [{"name": "shadow_evidence", "ok": True}],
    )


def test_shadow_fingerprint_does_not_require_outputs_created_by_same_run() -> None:
    from co_data_mingpan.evaluation import refresh_fingerprint

    paths = {path.as_posix() for path in refresh_fingerprint.SHADOW_DATA_FINGERPRINT_PATHS}

    assert not any("source_anchor_pipeline/source_anchor_pipeline.json" in path for path in paths)
    assert not any("focused_anchor_model/focused_anchor_model.json" in path for path in paths)


def test_analysis_refresh_reuses_fresh_derivatives() -> None:
    module = load_refresh_module()
    full_refresh = module.PRODUCTION_REFRESH_STEPS[0]
    assert full_refresh.extra_args == ("--reuse-fresh-derivatives",)


def test_refresh_audit_identifies_deterministic_same_number_recompute() -> None:
    before = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "history": {"sha256": "history-a"},
        "predict_data": {"sha256": "predict-a"},
        "decision_ticket": [3, 8, 12, 13, 14],
        "artifacts": {"live_gbm_forecast": {"sha256": "old", "exists": True, "target_period": "2026228"}},
    }
    after = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "history": {"sha256": "history-a"},
        "predict_data": {"sha256": "predict-a"},
        "decision_ticket": [3, 8, 12, 13, 14],
        "artifacts": {"live_gbm_forecast": {"sha256": "new", "exists": True, "target_period": "2026228"}},
    }

    result = compare(before, after)

    assert result["state"] == "recomputed_same_numbers"
    assert result["artifact_changed"] is True
    assert result["number_changed"] is False


def test_refresh_audit_rejects_changed_input_with_old_artifact() -> None:
    before = {
        "target_period": "2026227",
        "expected_target_period": "2026227",
        "history": {"sha256": "history-a"},
        "predict_data": {"sha256": "predict-a"},
        "decision_ticket": [3, 8, 13, 14, 61],
        "artifacts": {"live_gbm_forecast": {"sha256": "old", "exists": True, "target_period": "2026227"}},
    }
    after = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "history": {"sha256": "history-b"},
        "predict_data": {"sha256": "predict-b"},
        "decision_ticket": [3, 8, 13, 14, 61],
        "artifacts": {"live_gbm_forecast": {"sha256": "old", "exists": True, "target_period": "2026228"}},
    }

    result = compare(before, after)

    assert result["state"] == "stale"
    assert result["reason"]


def test_refresh_audit_reads_real_main_ticket_shapes() -> None:
    assert _decision_ticket({"main": {"ticket": [3, 8, 12, 13, 14]}}) == [3, 8, 12, 13, 14]
    assert _decision_ticket({"portfolio": {"main": [{"ticket": [3, 8, 12, 13, 14]}]}}) == [3, 8, 12, 13, 14]


def test_refresh_audit_marks_stale_predict_data_without_new_artifact() -> None:
    before = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "history": {"sha256": "history-a"},
        "predict_data": {"sha256": "predict-a"},
        "decision_ticket": [3, 8, 12, 13, 14],
        "artifacts": {"live_gbm_forecast": {"sha256": "same", "exists": True, "target_period": "2026228"}},
    }
    after = {**before, "predict_data": {"sha256": "predict-b"}}

    result = compare(before, after)

    assert result["state"] == "stale"
    assert result["input_changed"] is True
    assert result["artifact_changed"] is False


def test_refresh_audit_tracks_current_kill_archive() -> None:
    before = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "history": {"sha256": "history-a"},
        "predict_data": {"sha256": "predict-a"},
        "decision_ticket": [3, 8, 12, 13, 14],
        "artifacts": {
            "live_gbm_forecast": {"sha256": "same", "exists": True, "target_period": "2026228"},
            "kill_source": {"sha256": "kill-a", "exists": True, "target_period": "2026228"},
        },
    }
    after = {**before, "artifacts": {**before["artifacts"], "kill_source": {
        "sha256": "kill-b", "exists": True, "target_period": "2026228",
    }}}

    result = compare(before, after)

    assert result["state"] == "recomputed_same_numbers"
    assert result["changed_artifacts"] == ["kill_source"]


def test_refresh_audit_rejects_missing_artifact_target() -> None:
    before = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "artifacts": {"live_gbm_forecast": {"sha256": "old", "exists": True, "target_period": "2026228"}},
    }
    after = {
        "target_period": "2026228",
        "expected_target_period": "2026228",
        "artifacts": {"live_gbm_forecast": {"sha256": "new", "exists": True, "target_period": ""}},
    }

    assert compare(before, after)["state"] == "stale"


def test_refresh_snapshot_reads_the_current_pending_target_and_ticket() -> None:
    import pytest

    current = snapshot(ROOT)
    if not current["decision_ticket"]:
        pytest.skip("Local live_gbm decision ticket not materialized")

    assert current["target_period"] == current["expected_target_period"]
    assert current["decision_ticket"]
    assert current["predict_data"]["sha256"]
    assert current["artifacts"]["kill_source"]["target_period"] == current["target_period"]
    assert all(
        artifact["target_period"] == current["target_period"]
        for artifact in current["artifacts"].values()
        if artifact["exists"]
    )


def test_summary_validation_rejects_invalid_json(tmp_path: Path) -> None:
    module = load_refresh_module()
    summary = tmp_path / "summary.json"
    summary.write_text("not-json", encoding="utf-8")

    valid, error = module._validate_summary(summary)

    assert not valid
    assert error.startswith("summary_invalid_json:")


def test_summary_validation_rejects_target_mismatch(tmp_path: Path) -> None:
    module = load_refresh_module()
    summary = tmp_path / "summary.json"
    summary.write_text('{"data_scope":{"current_target_period":"2027001"}}', encoding="utf-8")

    valid, error = module._validate_summary(summary, expected_target="2027002", require_target=True)

    assert not valid
    assert error == "summary_target_mismatch:expected=2027002,actual=2027001"


def test_shadow_evidence_generation_identity_is_path_independent(tmp_path: Path) -> None:
    module = load_refresh_module()
    payload = {"current": {"period": "2027002"}, "summary": {"n": 12}}
    generation_ids = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        json_path = directory / "shadow_evidence_report.json"
        md_path = directory / "shadow_evidence_report.md"
        json_path.write_text(json.dumps(payload, sort_keys=name == "first"), encoding="utf-8")
        md_path.write_text("# shadow evidence\n", encoding="utf-8")
        generation_ids.append(
            module._shadow_evidence_generation_id(
                {
                    "shadow_evidence_report.json": json_path,
                    "shadow_evidence_report.md": md_path,
                }
            )
        )

    assert generation_ids[0] == generation_ids[1]


def test_shadow_evidence_archive_uses_independent_generation_marker(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = load_refresh_module()
    output = tmp_path / "run"
    source = output / "_shadow_evidence"
    source.mkdir(parents=True)
    (source / "shadow_evidence_report.json").write_text(
        json.dumps({"current": {"period": "2027002"}}),
        encoding="utf-8",
    )
    (source / "shadow_evidence_report.md").write_text(
        "# shadow evidence\n",
        encoding="utf-8",
    )
    archive_root = tmp_path / "archive"
    fixed = tmp_path / "stable-shadow"
    monkeypatch.setattr(module, "ARCHIVE_ROOT", archive_root)
    monkeypatch.setattr(module, "SHADOW_EVIDENCE_FIXED_DIR", fixed)

    module._publish_shadow_outputs(output, {"target_period": "2027002"})

    archive_shadow = archive_root / "2027002" / "shadow_evidence"
    assert (archive_shadow / "generation.json").is_file()
    assert (fixed / "generation.json").is_file()
    assert not (archive_root / "2027002" / "generation.json").exists()
