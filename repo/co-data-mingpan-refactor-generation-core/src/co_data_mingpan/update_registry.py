"""Append-only, hash-chained registry for settled production updates."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

GENESIS_HASH = "0" * 64
HASH_LENGTH = 64


@dataclass(frozen=True)
class SettlementProvenance:
    evidence_result_sha256: str
    surface_fingerprint: str
    artifact_pointer_sha256: str

    def __post_init__(self) -> None:
        for name, value in self.as_dict().items():
            if len(value) != HASH_LENGTH or any(char not in "0123456789abcdef" for char in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")

    def as_dict(self) -> dict[str, str]:
        return {
            "evidence_result_sha256": self.evidence_result_sha256,
            "surface_fingerprint": self.surface_fingerprint,
            "artifact_pointer_sha256": self.artifact_pointer_sha256,
        }


class ForwardRegistry:
    def __init__(self, path: Path) -> None:
        self._path = path

    def record_for(self, period: str) -> Mapping[str, Any] | None:
        return next((row for row in self._load() if row["period"] == period), None)

    def records(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._load())

    def count(self) -> int:
        return len(self._load())

    def append(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        rows = self._load()
        event_hash = _digest(payload)
        existing = next((row for row in rows if row["period"] == payload["period"]), None)
        if existing is not None:
            if existing["event_hash"] != event_hash:
                raise ValueError(f"period {payload['period']} already recorded with different content")
            return existing
        self._require_next_period(rows, str(payload["period"]))
        previous_hash = rows[-1]["record_hash"] if rows else GENESIS_HASH
        record = {**payload, "previous_hash": previous_hash, "event_hash": event_hash}
        record["record_hash"] = _digest(record)
        self._publish((*rows, record))
        return record

    def _load(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        rows = [json.loads(line) for line in self._path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self._validate(rows)
        return rows

    def _validate(self, rows: list[dict[str, Any]]) -> None:
        previous_hash = GENESIS_HASH
        previous_period: int | None = None
        for row in rows:
            period = int(row["period"])
            if previous_period is not None and period <= previous_period:
                raise ValueError("forward registry periods must be strictly increasing")
            if row.get("previous_hash") != previous_hash:
                raise ValueError(f"forward registry hash chain broken at {period}")
            content = {key: value for key, value in row.items() if key != "record_hash"}
            if row.get("record_hash") != _digest(content):
                raise ValueError(f"forward registry record hash mismatch at {period}")
            event = {key: value for key, value in content.items() if key not in {"previous_hash", "event_hash"}}
            if row.get("event_hash") != _digest(event):
                raise ValueError(f"forward registry event hash mismatch at {period}")
            previous_hash = row["record_hash"]
            previous_period = period

    def _require_next_period(self, rows: list[dict[str, Any]], period: str) -> None:
        if rows and int(period) <= int(rows[-1]["period"]):
            raise ValueError(f"period {period} is not later than registry tail {rows[-1]['period']}")

    def _publish(self, rows: tuple[Mapping[str, Any], ...]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(_canonical(row) + "\n" for row in rows)
        handle, temp_name = tempfile.mkstemp(prefix=f".{self._path.name}.", dir=self._path.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self._path)
        except BaseException:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
            raise


def _canonical(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()
