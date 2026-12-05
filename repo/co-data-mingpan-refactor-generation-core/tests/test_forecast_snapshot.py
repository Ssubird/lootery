from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.forecast_snapshot import ForecastSnapshotStore, SURFACE_SOURCES
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.score_surface import NUMBER_COUNT, ScoreSurface

SHA_A = "a" * 64
SHA_B = "b" * 64


def _sources(period: str = "2026207") -> tuple[NumberSource, ...]:
    return tuple(_source(name, period) for name in SURFACE_SOURCES)


def _source(name: str, period: str) -> NumberSource:
    surface = ScoreSurface(
        source=name,
        period=period,
        trained_through=str(int(period) - 1),
        model_hash=f"model:{name}:v1",
        calibrator_id=f"isotonic:{name}:through_{int(period) - 1}",
        in_sample=False,
        raw_scores=tuple(float(index + 1) for index in range(NUMBER_COUNT)),
        probabilities=(0.25,) * NUMBER_COUNT,
        uncertainty=(0.01,) * NUMBER_COUNT,
        mass_before_projection=20.0,
    )
    return NumberSource.from_surface(surface, family="native")


def test_snapshot_is_immutable_and_round_trips_exact_surfaces(tmp_path: Path) -> None:
    store = ForecastSnapshotStore(tmp_path / "forecasts")
    path = store.freeze(
        _sources(),
        evidence_result_sha256=SHA_A,
        artifact_pointer_sha256=SHA_B,
    )
    assert store.freeze(
        _sources(),
        evidence_result_sha256=SHA_A,
        artifact_pointer_sha256=SHA_B,
    ) == path

    frozen = store.load("2026207")

    assert frozen.sources == _sources()
    assert frozen.evidence_result_sha256 == SHA_A
    assert store.periods() == ("2026207",)


def test_snapshot_reuses_same_surfaces_without_rewriting_frozen_provenance(tmp_path: Path) -> None:
    store = ForecastSnapshotStore(tmp_path / "forecasts")
    path = store.freeze(
        _sources(),
        evidence_result_sha256=SHA_A,
        artifact_pointer_sha256=SHA_B,
    )
    original = path.read_bytes()

    assert store.freeze(
        _sources(),
        evidence_result_sha256=SHA_B,
        artifact_pointer_sha256=SHA_A,
    ) == path

    assert path.read_bytes() == original
    frozen = store.load("2026207")
    assert frozen.evidence_result_sha256 == SHA_A
    assert frozen.artifact_pointer_sha256 == SHA_B


def test_snapshot_rejects_changed_surfaces_for_same_period(tmp_path: Path) -> None:
    store = ForecastSnapshotStore(tmp_path / "forecasts")
    store.freeze(
        _sources(),
        evidence_result_sha256=SHA_A,
        artifact_pointer_sha256=SHA_B,
    )
    changed = list(_sources())
    surface = changed[0].surface
    assert surface is not None
    changed[0] = NumberSource.from_surface(
        ScoreSurface(
            source=surface.source,
            period=surface.period,
            trained_through=surface.trained_through,
            model_hash="model:mingpan_line:v2",
            calibrator_id=surface.calibrator_id,
            in_sample=surface.in_sample,
            raw_scores=surface.raw_scores,
            probabilities=surface.probabilities,
            uncertainty=surface.uncertainty,
            mass_before_projection=surface.mass_before_projection,
        ),
        family="native",
    )

    with pytest.raises(ValueError, match="already frozen"):
        store.freeze(
            changed,
            evidence_result_sha256=SHA_B,
            artifact_pointer_sha256=SHA_A,
        )


def test_snapshot_detects_surface_tampering(tmp_path: Path) -> None:
    store = ForecastSnapshotStore(tmp_path / "forecasts")
    path = store.freeze(
        _sources(),
        evidence_result_sha256=SHA_A,
        artifact_pointer_sha256=SHA_B,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["sources"][0]["raw_scores"][0] = 999.0
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        store.load("2026207")
