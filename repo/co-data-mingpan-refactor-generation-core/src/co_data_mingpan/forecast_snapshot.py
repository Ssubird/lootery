"""Immutable pre-draw ScoreSurface snapshots for production settlement."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.native_bundle import (
    DATA_SOURCE,
    FUSION_SOURCE,
    MINGPAN_SOURCE,
    RESIDUAL_SOURCE,
)
from co_data_mingpan.sources.score_surface import ScoreSurface

SNAPSHOT_SCHEMA = "production-score-surfaces-v1"
SURFACE_SOURCES = (MINGPAN_SOURCE, DATA_SOURCE, FUSION_SOURCE, RESIDUAL_SOURCE)
SHA256_LENGTH = 64


@dataclass(frozen=True)
class FrozenForecast:
    period: str
    sources: tuple[NumberSource, ...]
    surface_fingerprint: str
    evidence_result_sha256: str
    artifact_pointer_sha256: str


class ForecastSnapshotStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def freeze(
        self,
        sources: Sequence[NumberSource],
        *,
        evidence_result_sha256: str,
        artifact_pointer_sha256: str,
    ) -> Path:
        _require_sha(evidence_result_sha256, "evidence_result_sha256")
        _require_sha(artifact_pointer_sha256, "artifact_pointer_sha256")
        selected = _required_surfaces(sources)
        period = selected[0].period
        surface_rows = [_source_payload(source) for source in selected]
        payload = {
            "schema_version": SNAPSHOT_SCHEMA,
            "period": period,
            "surface_fingerprint": _digest(surface_rows),
            "evidence_result_sha256": evidence_result_sha256,
            "artifact_pointer_sha256": artifact_pointer_sha256,
            "sources": surface_rows,
        }
        path = self.path_for(period)
        if path.exists():
            existing = self.load(period)
            if existing.surface_fingerprint != payload["surface_fingerprint"]:
                raise ValueError(
                    f"period {period} already frozen with different ScoreSurfaces: {path}; "
                    f"existing={existing.surface_fingerprint}, "
                    f"current={payload['surface_fingerprint']}"
                )
            return path
        _atomic_write(path, payload)
        return path

    def load(self, period: str) -> FrozenForecast:
        path = self.path_for(period)
        payload = _read_json(path)
        if payload.get("schema_version") != SNAPSHOT_SCHEMA:
            raise ValueError(f"unsupported forecast snapshot schema: {path}")
        rows = payload.get("sources")
        if not isinstance(rows, list):
            raise TypeError(f"forecast snapshot sources must be a list: {path}")
        fingerprint = _digest(rows)
        if payload.get("surface_fingerprint") != fingerprint:
            raise ValueError(f"forecast snapshot surface fingerprint mismatch: {path}")
        sources = tuple(_source_from_payload(row, path) for row in rows)
        _required_surfaces(sources)
        return FrozenForecast(
            period=str(payload["period"]),
            sources=sources,
            surface_fingerprint=fingerprint,
            evidence_result_sha256=str(payload["evidence_result_sha256"]),
            artifact_pointer_sha256=str(payload["artifact_pointer_sha256"]),
        )

    def periods(self) -> tuple[str, ...]:
        if not self._root.exists():
            return ()
        return tuple(sorted((path.stem for path in self._root.glob("*.json")), key=int))

    def path_for(self, period: str) -> Path:
        normalized = str(period)
        if not normalized.isdigit():
            raise ValueError(f"forecast period must be numeric: {period!r}")
        return self._root / f"{normalized}.json"


def _required_surfaces(sources: Sequence[NumberSource]) -> tuple[NumberSource, ...]:
    by_name: dict[str, NumberSource] = {}
    for source in sources:
        if source.name not in SURFACE_SOURCES:
            continue
        if source.name in by_name:
            raise ValueError(f"duplicate production surface source: {source.name}")
        if source.surface is None:
            raise ValueError(f"{source.name}@{source.period}: calibrated ScoreSurface is required")
        if source.surface.in_sample:
            raise ValueError(f"{source.name}@{source.period}: current forecast cannot be in-sample")
        by_name[source.name] = source
    missing = tuple(name for name in SURFACE_SOURCES if name not in by_name)
    if missing:
        raise ValueError(f"production forecast is missing ScoreSurfaces: {missing}")
    selected = tuple(by_name[name] for name in SURFACE_SOURCES)
    periods = {source.period for source in selected}
    if len(periods) != 1:
        raise ValueError(f"production forecast mixes periods: {sorted(periods)}")
    return selected


def _source_payload(source: NumberSource) -> dict[str, object]:
    surface = source.surface
    if surface is None:
        raise ValueError(f"{source.name}: surface missing")
    return {
        "family": source.family,
        "source": surface.source,
        "period": surface.period,
        "trained_through": surface.trained_through,
        "model_hash": surface.model_hash,
        "calibrator_id": surface.calibrator_id,
        "in_sample": surface.in_sample,
        "raw_scores": list(surface.raw_scores),
        "probabilities": list(surface.probabilities),
        "uncertainty": list(surface.uncertainty),
        "mass_before_projection": surface.mass_before_projection,
    }


def _source_from_payload(value: object, path: Path) -> NumberSource:
    if not isinstance(value, Mapping):
        raise TypeError(f"forecast source row must be an object: {path}")
    surface = ScoreSurface(
        source=str(value["source"]),
        period=str(value["period"]),
        trained_through=str(value["trained_through"]),
        model_hash=str(value["model_hash"]),
        calibrator_id=str(value["calibrator_id"]),
        in_sample=bool(value["in_sample"]),
        raw_scores=tuple(map(float, value["raw_scores"])),
        probabilities=tuple(map(float, value["probabilities"])),
        uncertainty=tuple(map(float, value["uncertainty"])),
        mass_before_projection=float(value["mass_before_projection"]),
    )
    return NumberSource.from_surface(surface, family=str(value["family"]))


def _digest(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"forecast snapshot does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"forecast snapshot must be an object: {path}")
    return payload


def _atomic_write(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _require_sha(value: str, name: str) -> None:
    if len(value) != SHA256_LENGTH or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
