"""Pre-draw forecast and post-draw settlement registry for evidence policies."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.update_registry import ForwardRegistry


@dataclass(frozen=True)
class PolicyEpoch:
    policy_id: str
    rules_fingerprint: str
    rules_frozen_at: str
    forecast_log: Path
    settlement_log: Path


class PolicyForwardRegistry:
    """Keep forward evidence isolated by the exact frozen rule fingerprint."""

    def __init__(
        self,
        *,
        root: Path,
        policy_id: str,
        rules_fingerprint: str,
        rules_frozen_at: str,
    ) -> None:
        self._root = root
        self._pointer = root / f"{policy_id}.json"
        self._epoch = self._resolve_epoch(policy_id, rules_fingerprint, rules_frozen_at)
        self._forecasts = ForwardRegistry(self._epoch.forecast_log)
        self._settlements = ForwardRegistry(self._epoch.settlement_log)

    @property
    def epoch(self) -> PolicyEpoch:
        return self._epoch

    def register_forecast(self, period: str, ticket: Sequence[int]) -> Mapping[str, Any]:
        normalized = _ticket(ticket)
        payload = {
            "kind": "policy_forecast",
            "period": str(period),
            "policy_id": self._epoch.policy_id,
            "rules_fingerprint": self._epoch.rules_fingerprint,
            "ticket": list(normalized),
        }
        return self._forecasts.append(payload)

    def settle(self, actual_by_period: Mapping[str, set[int]]) -> tuple[str, ...]:
        settled = []
        for forecast in self._forecasts.records():
            period = str(forecast["period"])
            actual = actual_by_period.get(period)
            if actual is None:
                continue
            payload = _settlement_payload(forecast, actual)
            self._settlements.append(payload)
            settled.append(period)
        return tuple(settled)

    def settled_records(self) -> tuple[Mapping[str, Any], ...]:
        return self._settlements.records()

    def forecast_periods(self) -> tuple[str, ...]:
        return tuple(str(row["period"]) for row in self._forecasts.records())

    def settled_periods(self) -> tuple[str, ...]:
        return tuple(str(row["period"]) for row in self.settled_records())

    def _resolve_epoch(
        self,
        policy_id: str,
        rules_fingerprint: str,
        rules_frozen_at: str,
    ) -> PolicyEpoch:
        _require_identifier(policy_id, "policy_id")
        _require_sha(rules_fingerprint, "rules_fingerprint")
        _require_sha(rules_frozen_at, "rules_frozen_at")
        existing = _read_pointer(self._pointer)
        if existing and existing.get("rules_fingerprint") == rules_fingerprint:
            return _epoch_from_pointer(self._root, existing)
        epoch = _new_epoch(self._root, policy_id, rules_fingerprint, rules_frozen_at)
        _write_pointer(self._pointer, _epoch_payload(epoch))
        return epoch


def fingerprint_files(paths: Sequence[Path], *, root: Path) -> str:
    if not paths:
        raise ValueError("rule fingerprint requires at least one file")
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        if not path.is_file():
            raise FileNotFoundError(f"rule fingerprint input missing: {path}")
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _new_epoch(root: Path, policy_id: str, rules_fingerprint: str, frozen_at: str) -> PolicyEpoch:
    directory = root / policy_id / rules_fingerprint
    return PolicyEpoch(
        policy_id=policy_id,
        rules_fingerprint=rules_fingerprint,
        rules_frozen_at=frozen_at,
        forecast_log=directory / "forecasts.jsonl",
        settlement_log=directory / "settlements.jsonl",
    )


def _epoch_payload(epoch: PolicyEpoch) -> dict[str, str]:
    return {
        "policy_id": epoch.policy_id,
        "rules_fingerprint": epoch.rules_fingerprint,
        "rules_frozen_at": epoch.rules_frozen_at,
        "forecast_log": epoch.forecast_log.relative_to(epoch.forecast_log.parents[2]).as_posix(),
        "settlement_log": epoch.settlement_log.relative_to(epoch.settlement_log.parents[2]).as_posix(),
    }


def _epoch_from_pointer(root: Path, payload: Mapping[str, Any]) -> PolicyEpoch:
    return PolicyEpoch(
        policy_id=str(payload["policy_id"]),
        rules_fingerprint=str(payload["rules_fingerprint"]),
        rules_frozen_at=str(payload["rules_frozen_at"]),
        forecast_log=root / str(payload["forecast_log"]),
        settlement_log=root / str(payload["settlement_log"]),
    )


def _read_pointer(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"policy pointer must be an object: {path}")
    return payload


def _write_pointer(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _settlement_payload(forecast: Mapping[str, Any], actual: set[int]) -> dict[str, Any]:
    ticket = _ticket(forecast.get("ticket") or [])
    normalized_actual = tuple(sorted(int(number) for number in actual))
    if len(normalized_actual) != 20:
        raise ValueError(f"period {forecast['period']} actual must contain 20 numbers")
    return {
        "kind": "policy_settlement",
        "period": str(forecast["period"]),
        "policy_id": str(forecast["policy_id"]),
        "rules_fingerprint": str(forecast["rules_fingerprint"]),
        "forecast_record_hash": str(forecast["record_hash"]),
        "ticket": list(ticket),
        "actual": list(normalized_actual),
        "hits": len(set(ticket) & set(normalized_actual)),
    }


def _ticket(values: Sequence[int]) -> tuple[int, ...]:
    ticket = tuple(sorted(int(number) for number in values))
    if len(ticket) != 6 or len(set(ticket)) != 6 or any(number < 1 or number > 80 for number in ticket):
        raise ValueError(f"policy forecast must contain six unique Keno8 numbers: {ticket}")
    return ticket


def _require_identifier(value: str, label: str) -> None:
    if not value or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for char in value):
        raise ValueError(f"{label} contains unsupported characters: {value!r}")


def _require_sha(value: str, label: str) -> None:
    if len(value) != 40 and len(value) != 64:
        raise ValueError(f"{label} must be a git SHA or SHA-256 digest")
    if any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{label} must be lowercase hexadecimal")
