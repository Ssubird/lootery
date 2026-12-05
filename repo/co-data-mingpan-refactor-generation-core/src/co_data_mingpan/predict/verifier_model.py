"""Persisted ticket-verifier model: train once, serve many periods.

The verifier used to be refit from scratch inside every forecast run, so no two
periods were scored by the same model and nothing could accumulate comparable
forward evidence. Here the fitted classifier is written to disk together with
the identity of the code and data it was fitted under, and serving loads it.

Nothing falls back: a missing bundle, a feature-index change or a rules change
raises and names the command to run, because silently refitting is exactly the
behaviour that made the old evidence meaningless.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib

MODEL_FILENAME = "verifier_gbm.joblib"
METADATA_FILENAME = "verifier_gbm.json"
SCHEMA_VERSION = "1.0"
RETRAIN_COMMAND = "python scripts/run_verifier_retrain.py"


@dataclass(frozen=True)
class VerifierModel:
    """A fitted classifier plus everything needed to decide if it still applies."""

    classifier: Any
    feature_index: tuple[str, ...]
    rules_fingerprint: str
    trained_through: str
    training_periods: tuple[str, str]
    training_pairs: int
    trained_at: str
    classifier_seed: int

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "feature_index": list(self.feature_index),
            "rules_fingerprint": self.rules_fingerprint,
            "trained_through": self.trained_through,
            "training_periods": list(self.training_periods),
            "training_pairs": self.training_pairs,
            "trained_at": self.trained_at,
            "classifier_seed": self.classifier_seed,
        }


def save(model: VerifierModel, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.classifier, directory / MODEL_FILENAME)
    (directory / METADATA_FILENAME).write_text(
        json.dumps(model.metadata(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return directory / MODEL_FILENAME


def load(directory: Path) -> VerifierModel:
    model_path = directory / MODEL_FILENAME
    metadata_path = directory / METADATA_FILENAME
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"no persisted verifier model in {directory}. The forecast does not train "
            f"one on the fly — run `{RETRAIN_COMMAND}` first."
        )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"verifier model schema {payload.get('schema_version')!r} != {SCHEMA_VERSION!r}; "
            f"run `{RETRAIN_COMMAND}`"
        )
    return VerifierModel(
        classifier=joblib.load(model_path),
        feature_index=tuple(payload["feature_index"]),
        rules_fingerprint=str(payload["rules_fingerprint"]),
        trained_through=str(payload["trained_through"]),
        training_periods=tuple(payload["training_periods"]),
        training_pairs=int(payload["training_pairs"]),
        trained_at=str(payload["trained_at"]),
        classifier_seed=int(payload["classifier_seed"]),
    )


def assert_applies(
    model: VerifierModel,
    feature_index: Sequence[str],
    rules_fingerprint: str,
) -> None:
    """Refuse to score with a model fitted under a different contract."""
    if tuple(feature_index) != model.feature_index:
        raise ValueError(
            f"persisted verifier model was fitted on {len(model.feature_index)} features "
            f"and the code now builds {len(feature_index)}; run `{RETRAIN_COMMAND}`"
        )
    if rules_fingerprint != model.rules_fingerprint:
        raise ValueError(
            f"persisted verifier model was fitted under rules {model.rules_fingerprint[:12]} "
            f"and the code is now {rules_fingerprint[:12]}; run `{RETRAIN_COMMAND}`"
        )


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
