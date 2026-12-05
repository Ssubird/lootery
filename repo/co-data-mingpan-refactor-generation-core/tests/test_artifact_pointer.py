"""Tests for co_data_mingpan.artifact_pointer (P0-3 explicit pointers).

The pointer file is the single source of truth for which backbone artifact the
pipeline consumes: missing pointer → FileNotFoundError, hash drift → ValueError,
happy path returns the frozen ArtifactPointer. No mtime guessing, no fallback.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.artifact_pointer import (
    ArtifactPointer,
    build_pointer,
    publish,
    resolve,
    sha256_file,
)

ROOT_SENTINEL_COMPONENT = "policy_rows"


def _write_artifact(root: Path, rel: str, content: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _make_pointer(root: Path, artifact: Path, *, component: str = ROOT_SENTINEL_COMPONENT) -> ArtifactPointer:
    return build_pointer(
        component,
        artifact_path=artifact,
        root=root,
        trained_through="2026132",
        update_type="retrain",
    )


def test_missing_pointer_raises_file_not_found(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    with pytest.raises(FileNotFoundError):
        resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir, root=tmp_path)


def test_sha_mismatch_raises_value_error(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    artifact = _write_artifact(tmp_path, "reports/experiments/policy_rows_x/policy_rows.json", b"original")
    pointer = _make_pointer(tmp_path, artifact)
    publish(pointer, pointer_dir=pointer_dir)
    # content drifts after publish — must be caught, never silently consumed
    artifact.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="content hash mismatch"):
        resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir, root=tmp_path)


def test_resolve_happy_path(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    rel = "reports/experiments/policy_rows_20260805/policy_rows.json"
    artifact = _write_artifact(tmp_path, rel, b"rows-bytes")
    publish(_make_pointer(tmp_path, artifact), pointer_dir=pointer_dir)

    resolved = resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir, root=tmp_path)

    assert resolved.component == ROOT_SENTINEL_COMPONENT
    assert resolved.artifact_id == "policy_rows_20260805"
    assert resolved.path == rel
    assert resolved.content_sha == sha256_file(artifact)
    assert resolved.trained_through == "2026132"
    assert resolved.update_type == "retrain"
    assert resolved.resolved_path(root=tmp_path) == artifact


def test_publish_is_atomic_and_overwrites(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    old = _write_artifact(tmp_path, "a/old.json", b"old")
    new = _write_artifact(tmp_path, "a/new.json", b"new")
    publish(_make_pointer(tmp_path, old), pointer_dir=pointer_dir)
    publish(_make_pointer(tmp_path, new), pointer_dir=pointer_dir)

    payload = json.loads((pointer_dir / f"{ROOT_SENTINEL_COMPONENT}.json").read_text(encoding="utf-8"))
    assert payload["artifact_id"] == "a"
    assert payload["path"] == "a/new.json"
    # no tmp residue after os.replace
    assert list(pointer_dir.glob("*.tmp.*")) == []


def test_malformed_pointer_raises_value_error(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    pointer_dir.mkdir(parents=True)
    (pointer_dir / f"{ROOT_SENTINEL_COMPONENT}.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed artifact pointer"):
        resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir, root=tmp_path)


def test_missing_artifact_raises_file_not_found(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    artifact = _write_artifact(tmp_path, "reports/experiments/v57b_x/rows.json", b"data")
    publish(_make_pointer(tmp_path, artifact), pointer_dir=pointer_dir)
    artifact.unlink()
    with pytest.raises(FileNotFoundError, match="missing artifact"):
        resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir, root=tmp_path)


def test_component_mismatch_raises_value_error(tmp_path: Path) -> None:
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    artifact = _write_artifact(tmp_path, "x/rows.json", b"data")
    publish(_make_pointer(tmp_path, artifact), pointer_dir=pointer_dir)
    # hand-corrupt the component field inside the published file
    pointer_file = pointer_dir / f"{ROOT_SENTINEL_COMPONENT}.json"
    payload = json.loads(pointer_file.read_text(encoding="utf-8"))
    payload["component"] = "other_component"
    pointer_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="component mismatch"):
        resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir, root=tmp_path)


def test_default_pointer_dir_infers_repo_root(tmp_path: Path) -> None:
    """With the default reports/experiments/pointers layout, root= can be omitted."""
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    rel = "reports/experiments/v57b_x/rows.json"
    artifact = _write_artifact(tmp_path, rel, b"data")
    publish(_make_pointer(tmp_path, artifact), pointer_dir=pointer_dir)
    resolved = resolve(ROOT_SENTINEL_COMPONENT, pointer_dir=pointer_dir)
    assert resolved.resolved_path(root=tmp_path) == artifact


def test_unknown_update_type_is_rejected(tmp_path: Path) -> None:
    artifact = _write_artifact(tmp_path, "artifacts/rows.json", b"data")
    with pytest.raises(ValueError, match="update_type"):
        build_pointer(
            ROOT_SENTINEL_COMPONENT,
            artifact_path=artifact,
            root=tmp_path,
            trained_through="2026132",
            update_type="bootstrap",
        )


def test_pointer_path_cannot_escape_repo(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repo-relative"):
        ArtifactPointer(
            component=ROOT_SENTINEL_COMPONENT,
            artifact_id="rows",
            path="../outside.json",
            content_sha="a" * 64,
            trained_through="2026132",
            published_at="2026-08-11T00:00:00+00:00",
            update_type="refit",
        )
