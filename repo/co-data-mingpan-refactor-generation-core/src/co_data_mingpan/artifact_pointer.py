"""Explicit artifact pointer files — the P0-3 replacement for mtime lazy-resolution.

Every trained derivative component (policy rows, base events, residual memory)
publishes a small JSON pointer into ``reports/experiments/pointers/``. Consumers
``resolve()`` the pointer and get an immutable ``ArtifactPointer`` with the
content hash verified against the on-disk file. No pointer → hard
``FileNotFoundError``; hash drift → ``ValueError``. No silent fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

CONTENT_SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMPONENT_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
UPDATE_TYPES = frozenset({"recompute", "refit", "retrain"})


@dataclass(frozen=True)
class ArtifactPointer:
    component: str
    artifact_id: str
    path: str
    content_sha: str
    trained_through: str
    published_at: str
    update_type: str

    def __post_init__(self) -> None:
        if not COMPONENT_PATTERN.fullmatch(self.component):
            raise ValueError(f"invalid artifact component: {self.component!r}")
        artifact_path = Path(self.path)
        if artifact_path.is_absolute() or ".." in artifact_path.parts:
            raise ValueError(f"artifact path must stay repo-relative: {self.path!r}")
        if not CONTENT_SHA_PATTERN.fullmatch(self.content_sha):
            raise ValueError("content_sha must be a lowercase SHA-256 digest")
        if not self.trained_through.isdigit():
            raise ValueError(f"trained_through must be a numeric period: {self.trained_through!r}")
        if self.update_type not in UPDATE_TYPES:
            raise ValueError(
                f"update_type must be one of {sorted(UPDATE_TYPES)}: {self.update_type!r}"
            )

    def resolved_path(self, *, root: Path) -> Path:
        """Absolute on-disk path; ``path`` is stored repo-relative."""
        return root / self.path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pointer_path(component: str, *, pointer_dir: Path) -> Path:
    return pointer_dir / f"{component}.json"


def resolve(component: str, *, pointer_dir: Path, root: Path | None = None) -> ArtifactPointer:
    """Load pointer ``pointer_dir/{component}.json`` and verify the artifact hash.

    Raises:
        FileNotFoundError: no pointer file or the referenced artifact is missing.
        ValueError: pointer JSON malformed or content hash does not match disk.
    """
    path = pointer_path(component, pointer_dir=pointer_dir)
    if not path.exists():
        raise FileNotFoundError(f"no artifact pointer for {component!r}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        pointer = ArtifactPointer(
            component=str(payload["component"]),
            artifact_id=str(payload["artifact_id"]),
            path=str(payload["path"]),
            content_sha=str(payload["content_sha"]),
            trained_through=str(payload["trained_through"]),
            published_at=str(payload["published_at"]),
            update_type=str(payload["update_type"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed artifact pointer {path}: {exc}") from exc
    if pointer.component != component:
        raise ValueError(
            f"pointer component mismatch: requested {component!r}, file says {pointer.component!r} ({path})"
        )
    base = root if root is not None else _repo_root(pointer_dir)
    artifact = pointer.resolved_path(root=base)
    if not artifact.exists():
        raise FileNotFoundError(f"pointer {path} references missing artifact: {artifact}")
    actual_sha = sha256_file(artifact)
    if actual_sha != pointer.content_sha:
        raise ValueError(
            f"content hash mismatch for {component!r}: pointer={pointer.content_sha} disk={actual_sha} ({artifact})"
        )
    return pointer


def publish(pointer: ArtifactPointer, *, pointer_dir: Path) -> Path:
    """Atomically write the pointer file (tmp + ``os.replace``)."""
    pointer_dir.mkdir(parents=True, exist_ok=True)
    target = pointer_path(pointer.component, pointer_dir=pointer_dir)
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(asdict(pointer), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def build_pointer(
    component: str,
    *,
    artifact_path: Path,
    root: Path,
    trained_through: str,
    update_type: str,
) -> ArtifactPointer:
    """Hash ``artifact_path`` and assemble a publish-ready pointer."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"cannot publish pointer for missing artifact: {artifact_path}")
    return ArtifactPointer(
        component=component,
        artifact_id=artifact_path.parent.name,
        path=artifact_path.relative_to(root).as_posix(),
        content_sha=sha256_file(artifact_path),
        trained_through=trained_through,
        published_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        update_type=update_type,
    )


def _repo_root(pointer_dir: Path) -> Path:
    """Default repo root = parent of ``reports`` when pointer_dir is ``reports/experiments/pointers``."""
    resolved = pointer_dir.resolve()
    parts = resolved.parts
    if len(parts) >= 3 and parts[-3:] == ("reports", "experiments", "pointers"):
        return resolved.parent.parent.parent
    raise ValueError(
        f"cannot infer repo root from non-default pointer_dir {pointer_dir}; pass root= explicitly"
    )
