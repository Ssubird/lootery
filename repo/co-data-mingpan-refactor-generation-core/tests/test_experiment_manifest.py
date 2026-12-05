from __future__ import annotations

import pytest

from co_data_mingpan.evaluation.experiment_manifest import (
    dependency_fingerprint,
    new_manifest,
    write_immutable_manifest,
)


def test_experiment_manifest_is_immutable(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    versions = {"python": "3.13.7", "numpy": "2.3.2"}
    manifest = new_manifest("exp-1", dependency_versions=versions)
    write_immutable_manifest(path, manifest)
    write_immutable_manifest(path, manifest)

    with pytest.raises(ValueError):
        write_immutable_manifest(path, new_manifest("exp-2", dependency_versions=versions))


def test_dependency_versions_are_part_of_manifest_identity() -> None:
    first = new_manifest("exp-1", dependency_versions={"python": "3.13.7", "numpy": "2.3.2"})
    second = new_manifest("exp-1", dependency_versions={"python": "3.13.7", "numpy": "2.3.3"})

    assert first.dependency_fingerprint == dependency_fingerprint(first.dependency_versions)
    assert first.dependency_fingerprint != second.dependency_fingerprint
