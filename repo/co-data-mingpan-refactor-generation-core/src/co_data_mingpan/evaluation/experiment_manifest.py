"""Immutable experiment evidence manifests."""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.evaluation.evidence_gate import EvidenceRecord
from co_data_mingpan.evaluation.lockbox_gateway import GatedHistory


HASH_CHUNK_BYTES = 1024 * 1024
DEPENDENCY_PACKAGES = ("numpy", "scipy", "scikit-learn")
ARTIFACT_VALIDITY_ENDPOINT = "artifact-validity"
ARTIFACT_VALIDITY_DECISION = "not-an-evidence-claim"


@dataclass(frozen=True)
class ExperimentManifest:
    schema_version: int
    artifact_id: str
    target_period: str
    trained_through: str
    producer_id: str
    experiment_id: str
    hypothesis: str
    candidate_family: str
    candidate_count: int
    code_sha: str
    data_snapshot_sha: str
    config_sha: str
    dependency_fingerprint: str
    dependency_versions: Mapping[str, str]
    development_periods: tuple[str, ...]
    holdout_periods: tuple[str, ...]
    lockbox_periods: tuple[str, ...]
    primary_endpoint: str
    null_model: str
    selection_rule: str
    decision: str
    decision_reason: str
    generated_at: str
    parent_experiment_id: str | None = None
    upstream_artifact_hashes: Mapping[str, str] | None = None

    def payload(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dependency_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }
    for package in DEPENDENCY_PACKAGES:
        versions[package] = metadata.version(package)
    project_version = metadata.version("co-data-mingpan")
    versions["co-data-mingpan"] = project_version
    versions["python_executable"] = Path(sys.executable).name
    return versions


def dependency_fingerprint(versions: Mapping[str, str]) -> str:
    canonical = json.dumps(dict(versions), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_immutable_manifest(path: Path, manifest: ExperimentManifest) -> None:
    payload = manifest.payload()
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"immutable manifest already exists with different content: {path}")
        return
    path.write_text(serialized, encoding="utf-8")


def _science_fields(
    values: dict[str, Any],
    evidence: EvidenceRecord | None,
    gated_history: GatedHistory | None,
) -> None:
    if evidence is not None:
        values["null_model"] = evidence.null_id
        values["candidate_count"] = int(evidence.candidate_count)
        values["development_periods"] = tuple(evidence.development_periods)
        values["holdout_periods"] = tuple(evidence.holdout_periods)
        values["lockbox_periods"] = tuple(evidence.holdout_periods)
    if gated_history is not None:
        values["development_periods"] = tuple(gated_history.periods("development"))
        locked = tuple(sorted(gated_history.registry.locked_periods, key=int))
        values["holdout_periods"] = locked
        values["lockbox_periods"] = locked
    candidate_count = values.get("candidate_count")
    if not isinstance(candidate_count, int) or candidate_count < 1:
        raise ValueError("candidate_count is required and must be >= 1")


def _enforce_artifact_validity_contract(values: dict[str, Any]) -> None:
    if values.get("primary_endpoint") != ARTIFACT_VALIDITY_ENDPOINT:
        return
    if values.get("decision") != ARTIFACT_VALIDITY_DECISION:
        raise ValueError(
            f'primary_endpoint="{ARTIFACT_VALIDITY_ENDPOINT}" is only allowed on pure '
            f'artifact-validation manifests; decision must be "{ARTIFACT_VALIDITY_DECISION}" '
            f'(got {values.get("decision")!r})'
        )


def new_manifest(
    experiment_id: str,
    *,
    evidence: EvidenceRecord | None = None,
    gated_history: GatedHistory | None = None,
    **values: Any,
) -> ExperimentManifest:
    required: dict[str, Any] = {
        "schema_version": 1,
        "artifact_id": experiment_id,
        "target_period": "unknown",
        "trained_through": "unknown",
        "producer_id": "co_data_mingpan.analysis_refresh",
        "hypothesis": "production-refresh evidence",
        "candidate_family": "production-mainline",
        "candidate_count": 1,
        "code_sha": "unknown",
        "data_snapshot_sha": "unknown",
        "config_sha": "unknown",
        "development_periods": (),
        "holdout_periods": (),
        "lockbox_periods": (),
        "primary_endpoint": ARTIFACT_VALIDITY_ENDPOINT,
        "null_model": "not-applicable",
        "selection_rule": "frozen-production-dag",
        "decision": ARTIFACT_VALIDITY_DECISION,
        "decision_reason": "refresh artifact",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    required.update(values)
    versions = required.get("dependency_versions") or dependency_versions()
    if not isinstance(versions, Mapping):
        raise TypeError("dependency_versions must be a mapping")
    normalized_versions = {str(name): str(version) for name, version in versions.items()}
    required["dependency_versions"] = normalized_versions
    required["dependency_fingerprint"] = dependency_fingerprint(normalized_versions)
    _science_fields(required, evidence, gated_history)
    _enforce_artifact_validity_contract(required)
    return ExperimentManifest(experiment_id=experiment_id, **required)
