"""Validated publication for artifact generations with multiple files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Mapping

GENERATION_MARKER = "generation.json"
_SAFE_TOKEN = re.compile(r"[^A-Za-z0-9_.-]+")


def json_generation_id(paths: Mapping[str, Path]) -> str:
    generation_ids = {
        str(json.loads(path.read_text(encoding="utf-8")).get("generation_id") or "")
        for filename, path in paths.items()
        if filename.endswith(".json")
    }
    if not generation_ids or "" in generation_ids:
        raise ValueError("JSON artifact generation_id is required")
    if len(generation_ids) != 1:
        raise ValueError(f"artifact generation mismatch: {sorted(generation_ids)}")
    return generation_ids.pop()


def validate_published_generation(
    destination: Path,
    filenames: tuple[str, ...],
) -> str:
    marker_path = destination / GENERATION_MARKER
    if not marker_path.is_file():
        raise FileNotFoundError(f"artifact generation marker missing: {marker_path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    generation_id = str(marker.get("generation_id") or "")
    files = marker.get("files")
    if not generation_id or not isinstance(files, dict):
        raise ValueError(f"invalid artifact generation marker: {marker_path}")
    expected = set(filenames)
    if set(files) != expected:
        raise ValueError(f"artifact generation file set mismatch: {sorted(files)}")
    paths = {filename: destination / filename for filename in filenames}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"published artifact files missing: {missing}")
    for filename, path in paths.items():
        if _sha256(path) != files[filename]:
            raise ValueError(f"published artifact hash mismatch: {path}")
        if not filename.endswith(".json"):
            continue
        if json.loads(path.read_text(encoding="utf-8")).get("generation_id") != generation_id:
            raise ValueError(f"published artifact generation mismatch: {path}")
    return generation_id


def publish_generation(
    sources: Mapping[str, Path],
    destination: Path,
    *,
    generation_id: str,
) -> Path:
    if not sources:
        raise ValueError("artifact generation must contain files")
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"artifact generation files missing: {missing}")
    if json_generation_id(sources) != generation_id:
        raise ValueError("artifact generation_id does not match requested generation")
    destination.mkdir(parents=True, exist_ok=True)
    temporary = _copy_to_temporary(sources, destination, generation_id)
    for filename, path in temporary.items():
        os.replace(path, destination / filename)
    marker = destination / GENERATION_MARKER
    marker_tmp = destination / f".{GENERATION_MARKER}.{generation_token(generation_id)}.tmp"
    marker_tmp.write_text(
        json.dumps(_marker_payload(sources, generation_id), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(marker_tmp, marker)
    return marker


def _copy_to_temporary(
    sources: Mapping[str, Path],
    destination: Path,
    generation_id: str,
) -> dict[str, Path]:
    temporary: dict[str, Path] = {}
    token = generation_token(generation_id)
    for filename, source in sources.items():
        target = destination / f".{filename}.{token}.tmp"
        shutil.copy2(source, target)
        temporary[filename] = target
    return temporary


def generation_token(value: str) -> str:
    token = _SAFE_TOKEN.sub("_", value).strip(".")
    if not token:
        raise ValueError("generation_id cannot produce an empty filesystem token")
    return token


def _marker_payload(sources: Mapping[str, Path], generation_id: str) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "generation_id": generation_id,
        "files": {
            filename: _sha256(path)
            for filename, path in sorted(sources.items())
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
