"""Content fingerprints for analysis refresh manifests."""

from __future__ import annotations

import hashlib
from pathlib import Path

from co_data_mingpan.evaluation.experiment_manifest import sha256_file

ROOT = Path(__file__).resolve().parents[3]

CODE_FINGERPRINT_ROOTS: tuple[Path, ...] = (
    ROOT / "scripts" / "run_analysis_one_click_refresh.py",
    ROOT / "src" / "co_data_mingpan" / "evaluation" / "refresh_fingerprint.py",
    ROOT / "src" / "co_data_mingpan" / "reports" / "daily.py",
    ROOT / "src" / "co_data_mingpan" / "anchor_pipeline",
    ROOT / "src" / "co_data_mingpan" / "sources",
    ROOT / "src" / "co_data_mingpan" / "predict",
)

PRODUCTION_DATA_FINGERPRINT_PATHS: tuple[Path, ...] = (
    ROOT / "data" / "raw" / "keno8_history.json",
    ROOT / "data" / "predict" / "keno8_predict_data.json",
    ROOT / "reports" / "experiments" / "live_forecast" / "live_forecast.json",
    ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json",
    ROOT / "reports" / "experiments" / "pointers" / "base_events.json",
    ROOT / "reports" / "experiments" / "pointers" / "policy_rows.json",
    ROOT / "reports" / "experiments" / "pointers" / "residual_memory.json",
    ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
)
SHADOW_DATA_FINGERPRINT_PATHS: tuple[Path, ...] = (
    *PRODUCTION_DATA_FINGERPRINT_PATHS,
)


def code_fingerprint() -> str:
    components = (
        _directory_fingerprint(path).encode("ascii")
        for path in CODE_FINGERPRINT_ROOTS
    )
    return hashlib.sha256(b"".join(components)).hexdigest()


def data_fingerprint(mode: str) -> str:
    paths = (
        SHADOW_DATA_FINGERPRINT_PATHS
        if mode == "shadow_refresh"
        else PRODUCTION_DATA_FINGERPRINT_PATHS
    )
    missing = tuple(path for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError(
            f"required fingerprint inputs missing: {[str(path) for path in missing]}"
        )
    return _entries_fingerprint(sorted(_fingerprint_entry(path) for path in paths))


def _directory_fingerprint(path: Path) -> str:
    entries = sorted(_fingerprint_entry(item) for item in _iter_fingerprint_files(path))
    return _entries_fingerprint(entries)


def _iter_fingerprint_files(path: Path) -> tuple[Path, ...]:
    if not path.is_dir():
        return (path,)
    return tuple(
        item
        for item in path.rglob("*.py")
        if "__pycache__" not in item.parts
    )


def _fingerprint_entry(path: Path) -> tuple[str, str]:
    return path.relative_to(ROOT).as_posix(), sha256_file(path)


def _entries_fingerprint(entries: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for relative_path, content_sha in entries:
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(content_sha.encode("ascii"))
        digest.update(b"\x00")
    return digest.hexdigest()
