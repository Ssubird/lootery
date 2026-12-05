"""One-click refresh must not move the model underneath the forecast.

The verifier used to be refit inside every forecast run, so no two periods were
scored by the same model, forward evidence could never accumulate, and "refresh
today's numbers" silently meant "retrain". These tests pin the split: fitting
happens only in the retrain command, serving only loads, and a bundle that no
longer matches the code is refused rather than quietly replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.predict import verifier_model
from co_data_mingpan.predict.verifier_model import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    VerifierModel,
    assert_applies,
    load,
    save,
)

FEATURES = ("zone_score", "span_score")
FINGERPRINT = "a" * 64


class FakeClassifier:
    """Stands in for the fitted estimator; only needs to survive a round trip."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FakeClassifier) and other.tag == self.tag


def model(**overrides: object) -> VerifierModel:
    values: dict[str, object] = {
        "classifier": FakeClassifier("fitted"),
        "feature_index": FEATURES,
        "rules_fingerprint": FINGERPRINT,
        "trained_through": "2026219",
        "training_periods": ("2025331", "2026219"),
        "training_pairs": 74771,
        "trained_at": "2026-08-19T15:44:06+00:00",
        "classifier_seed": 42,
    }
    values.update(overrides)
    return VerifierModel(**values)


def test_round_trip_preserves_the_classifier_and_its_identity(tmp_path: Path) -> None:
    save(model(), tmp_path)

    restored = load(tmp_path)

    assert restored.classifier == FakeClassifier("fitted")
    assert restored.feature_index == FEATURES
    assert restored.rules_fingerprint == FINGERPRINT
    assert restored.trained_through == "2026219"
    assert restored.training_pairs == 74771


def test_saved_metadata_records_what_the_model_was_fitted_under(tmp_path: Path) -> None:
    save(model(), tmp_path)

    payload = json.loads((tmp_path / METADATA_FILENAME).read_text(encoding="utf-8"))

    assert payload["feature_index"] == list(FEATURES)
    assert payload["rules_fingerprint"] == FINGERPRINT
    assert payload["trained_through"] == "2026219"
    assert (tmp_path / MODEL_FILENAME).is_file()


def test_missing_bundle_names_the_retrain_command_instead_of_fitting(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run_verifier_retrain"):
        load(tmp_path)


def test_a_feature_index_change_refuses_the_saved_model() -> None:
    with pytest.raises(ValueError, match="run_verifier_retrain"):
        assert_applies(model(), (*FEATURES, "tail_score"), FINGERPRINT)


def test_a_rules_change_refuses_the_saved_model() -> None:
    with pytest.raises(ValueError, match="run_verifier_retrain"):
        assert_applies(model(), FEATURES, "b" * 64)


def test_an_unchanged_contract_is_accepted() -> None:
    assert assert_applies(model(), FEATURES, FINGERPRINT) is None


def test_schema_drift_is_refused(tmp_path: Path) -> None:
    save(model(), tmp_path)
    payload = json.loads((tmp_path / METADATA_FILENAME).read_text(encoding="utf-8"))
    payload["schema_version"] = "0.9"
    (tmp_path / METADATA_FILENAME).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="schema"):
        load(tmp_path)


def test_forecast_module_never_fits_outside_the_retrain_entry_point() -> None:
    """`fit` may appear only in train(); run() must load."""
    source = Path(verifier_model.__file__).with_name("live_gbm_forecast.py")
    body = source.read_text(encoding="utf-8")
    run_body = body[body.index("def run("):body.index("def _load_runtime(")]

    assert "classifier.fit" not in run_body
    assert "verifier_model.load" in run_body
