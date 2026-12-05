"""Explicit lockbox audit helpers for final holdout periods."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class LockboxPolicy:
    last_n_periods: int = 120
    purpose: str = "final-evaluation-only"
    unlocked_for: frozenset[str] = frozenset()


@dataclass(frozen=True)
class LockboxRegistry:
    policy: LockboxPolicy
    locked_periods: frozenset[str]
    audit_log: Path

    @classmethod
    def from_periods(
        cls,
        periods: Iterable[str],
        *,
        policy: LockboxPolicy,
        audit_log: Path,
    ) -> "LockboxRegistry":
        ordered = tuple(sorted((str(period) for period in periods), key=int))
        lock_count = max(0, int(policy.last_n_periods))
        locked = ordered[-lock_count:] if lock_count else ()
        return cls(policy=policy, locked_periods=frozenset(locked), audit_log=audit_log)

    def assert_unlocked(self, periods: Iterable[str], caller: str) -> None:
        requested = frozenset(str(period) for period in periods)
        blocked = tuple(sorted(requested & self.locked_periods))
        allowed = str(caller) in self.policy.unlocked_for
        if not blocked or allowed:
            self._write_audit(caller=caller, action="assert", allowed=True, periods=blocked)
            return
        self._write_audit(caller=caller, action="assert", allowed=False, periods=blocked)
        raise PermissionError(
            f"{caller} attempted to read {len(blocked)} lockbox periods for {self.policy.purpose}; "
            "call request_unlock with a documented justification before final evaluation"
        )

    def authorize_read(
        self,
        periods: Iterable[str],
        *,
        caller: str,
        experiment_id: str,
        commit_sha: str,
        data_snapshot_sha: str,
        justification: str,
    ) -> tuple[str, ...]:
        """Authorize a lockbox read and record the complete evidence identity."""
        if not all(str(value).strip() for value in (experiment_id, commit_sha, data_snapshot_sha, justification)):
            raise ValueError("experiment_id, commit_sha, data_snapshot_sha and justification are required")
        requested = tuple(sorted({str(period) for period in periods}))
        blocked = tuple(period for period in requested if period in self.locked_periods)
        allowed = str(caller) in self.policy.unlocked_for
        self._write_audit(
            caller=caller,
            action="read",
            allowed=allowed or not blocked,
            periods=blocked,
            experiment_id=experiment_id,
            commit_sha=commit_sha,
            data_snapshot_sha=data_snapshot_sha,
            justification=justification,
        )
        if blocked and not allowed:
            raise PermissionError(f"{caller} attempted unauthorized lockbox read for experiment {experiment_id}")
        return requested

    def request_unlock(self, caller: str, justification: str) -> bool:
        if not str(justification).strip():
            raise ValueError("lockbox unlock justification is required")
        allowed = str(caller) in self.policy.unlocked_for
        self._write_audit(
            caller=caller,
            action="request_unlock",
            allowed=allowed,
            periods=tuple(sorted(self.locked_periods)),
            justification=justification,
        )
        return allowed

    def _write_audit(
        self,
        *,
        caller: str,
        action: str,
        allowed: bool,
        periods: Iterable[str],
        justification: str | None = None,
        experiment_id: str | None = None,
        commit_sha: str | None = None,
        data_snapshot_sha: str | None = None,
    ) -> None:
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "caller": str(caller),
            "action": str(action),
            "allowed": bool(allowed),
            "purpose": self.policy.purpose,
            "periods": list(periods),
        }
        if justification is not None:
            payload["justification"] = str(justification)
        for key, value in (("experiment_id", experiment_id), ("commit_sha", commit_sha), ("data_snapshot_sha", data_snapshot_sha)):
            if value is not None:
                payload[key] = str(value)
        with self.audit_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
