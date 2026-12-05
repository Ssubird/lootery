"""Gated history access for experiments: lockbox-aware period visibility.

This module wraps :class:`~co_data_mingpan.evaluation.lockbox.LockboxRegistry`
so that experiment code can enumerate historical draw periods **without ever
touching locked (final-holdout) periods by default**.

- :func:`load_history` is the raw production data loader (unfiltered). It is
  retained for production data refresh / ingestion paths and must not be used
  by experiment or evaluation code.
- :class:`GatedHistory` exposes :meth:`GatedHistory.periods` with an explicit
  ``scope``: ``"development"`` never returns locked periods; ``"holdout"``
  raises unless the caller has an active unlock.
- :meth:`GatedHistory.unlock` requires a full evidence identity
  (experiment_id + commit_sha + data_sha + written reason) and appends an
  audit-log entry through the underlying registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Literal

from co_data_mingpan.evaluation.lockbox import LockboxPolicy, LockboxRegistry

Scope = Literal["development", "holdout"]

GATEWAY_CALLER_PREFIX = "lockbox_gateway"
DEFAULT_LOCKBOX_PERIODS = 120


@dataclass(frozen=True)
class HistoryRecord:
    period: str
    numbers: frozenset[int]
    date: str = ""


@dataclass(frozen=True)
class ResearchHistory:
    """Immutable development-only history view plus lockbox provenance."""

    source_path: Path
    data_sha: str
    records: tuple[HistoryRecord, ...]
    gate: "GatedHistory"

    @property
    def development_periods(self) -> tuple[str, ...]:
        return self.gate.periods(scope="development")

    @property
    def locked_periods(self) -> tuple[str, ...]:
        return tuple(sorted(self.gate.registry.locked_periods, key=int))

    def development_records(self) -> tuple[HistoryRecord, ...]:
        visible = set(self.development_periods)
        return tuple(record for record in self.records if record.period in visible)

    def development_actuals(self) -> dict[str, set[int]]:
        return {
            record.period: set(record.numbers)
            for record in self.development_records()
        }

    def actuals_for_preregistered(
        self,
        periods: Iterable[str],
        *,
        policy_id: str,
    ) -> dict[str, set[int]]:
        """Expose only outcomes named by an immutable pre-draw registry."""
        requested = tuple(sorted({str(period) for period in periods}, key=int))
        by_period = {record.period: record for record in self.records}
        visible = {
            period: set(by_period[period].numbers)
            for period in requested
            if period in by_period and by_period[period].numbers
        }
        self.gate.registry._write_audit(  # noqa: SLF001 - shared append-only audit sink
            caller=f"policy_forward_registry:{policy_id}",
            action="settle-preregistered",
            allowed=True,
            periods=tuple(visible),
            justification="periods were registered before their draw",
        )
        return visible

    @property
    def trained_through(self) -> str:
        records = self.development_records()
        if not records:
            raise ValueError("lockbox leaves no development periods")
        return records[-1].period


@dataclass(frozen=True)
class Justification:
    """Complete evidence identity required to unlock holdout periods."""

    experiment_id: str
    commit_sha: str
    data_sha: str
    reason: str
    unlocked_by: str
    unlocked_at: str

    def validate(self) -> None:
        missing = tuple(
            name
            for name in ("experiment_id", "commit_sha", "data_sha", "reason", "unlocked_by")
            if not str(getattr(self, name)).strip()
        )
        if missing:
            raise ValueError(f"justification fields must be non-empty: {', '.join(missing)}")


@dataclass(frozen=True)
class GatedHistory:
    """Lockbox-gated view over the full period set.

    The instance is immutable; :meth:`unlock` returns a *new* GatedHistory
    carrying the justification instead of mutating state.
    """

    registry: LockboxRegistry
    experiment_id: str
    all_periods: tuple[str, ...]
    justification: Justification | None = field(default=None, compare=False)

    @classmethod
    def from_periods(
        cls,
        periods: Iterable[str],
        *,
        registry: LockboxRegistry,
        experiment_id: str,
    ) -> "GatedHistory":
        if not str(experiment_id).strip():
            raise ValueError("experiment_id is required")
        ordered = tuple(sorted({str(period) for period in periods}, key=int))
        return cls(registry=registry, experiment_id=str(experiment_id), all_periods=ordered)

    def periods(self, scope: Scope = "development") -> tuple[str, ...]:
        """Return visible periods for the given scope.

        ``"development"`` always excludes locked periods. ``"holdout"``
        returns exactly the locked periods and only after a successful
        :meth:`unlock`; otherwise it raises :class:`PermissionError`.
        """
        if scope not in ("development", "holdout"):
            raise ValueError(f"unknown scope: {scope!r}")
        locked = self.registry.locked_periods
        if scope == "development":
            visible = tuple(period for period in self.all_periods if period not in locked)
            self._audit(scope=scope, periods=visible, allowed=True, action="list")
            return visible
        holdout = tuple(period for period in self.all_periods if period in locked)
        if self.justification is None:
            self._audit(scope=scope, periods=holdout, allowed=False, action="list")
            raise PermissionError(
                f"{self.experiment_id} requested holdout periods without unlock; "
                "call unlock(Justification(...)) with full evidence identity first"
            )
        if self.justification.experiment_id != self.experiment_id:
            self._audit(scope=scope, periods=holdout, allowed=False, action="list")
            raise PermissionError(
                f"justification experiment_id {self.justification.experiment_id!r} "
                f"does not match gated history {self.experiment_id!r}"
            )
        self._audit(scope=scope, periods=holdout, allowed=True, action="list")
        return holdout

    def unlock(self, justification: Justification) -> "GatedHistory":
        """Authorize holdout access and return an unlocked GatedHistory copy.

        Requires experiment_id + commit_sha + data_sha + written reason and
        records the attempt in the registry audit log via
        :meth:`LockboxRegistry.authorize_read`.
        """
        justification.validate()
        if justification.experiment_id != self.experiment_id:
            raise PermissionError(
                f"justification experiment_id {justification.experiment_id!r} "
                f"does not match gated history {self.experiment_id!r}"
            )
        caller = f"{GATEWAY_CALLER_PREFIX}:{self.experiment_id}"
        self.registry.authorize_read(
            tuple(sorted(self.registry.locked_periods, key=int)),
            caller=caller,
            experiment_id=justification.experiment_id,
            commit_sha=justification.commit_sha,
            data_snapshot_sha=justification.data_sha,
            justification=f"{justification.reason} (by {justification.unlocked_by} at {justification.unlocked_at})",
        )
        return replace(self, justification=justification)

    def _audit(self, *, scope: str, periods: Iterable[str], allowed: bool, action: str) -> None:
        caller = f"{GATEWAY_CALLER_PREFIX}:{self.experiment_id}"
        # Route through the registry's audit writer with a non-locking path:
        # development listing must never raise, so only assert on holdout.
        if allowed and scope == "development":
            return
        if allowed:
            self.registry.assert_unlocked((), caller=caller)
        else:
            self.registry._write_audit(  # noqa: SLF001 - intentional reuse of the registry audit sink
                caller=caller,
                action=action,
                allowed=False,
                periods=tuple(periods),
                justification=f"scope={scope}",
            )


def load_history(path: Path) -> list[dict[str, Any]]:
    """Load the full raw keno8 history (production-only).

    PRODUCTION-ONLY: this returns every period including locked holdout
    periods with no gating. It exists for production data refresh / ingestion
    pipelines that own the raw file. Experiment and evaluation code must go
    through :class:`GatedHistory` instead of calling this directly.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted(
        ({"period": str(row["period"]), "numbers": sorted(map(int, row["numbers"]))} for row in data),
        key=lambda row: int(row["period"]),
    )


def load_research_history(
    path: Path,
    *,
    experiment_id: str,
    audit_log: Path,
    last_n_periods: int = DEFAULT_LOCKBOX_PERIODS,
) -> ResearchHistory:
    """Load a raw history file and expose only its development partition."""
    rows = _history_records(path)
    periods = tuple(record.period for record in rows)
    registry = LockboxRegistry.from_periods(
        periods,
        policy=LockboxPolicy(last_n_periods=last_n_periods),
        audit_log=audit_log,
    )
    gate = GatedHistory.from_periods(
        periods,
        registry=registry,
        experiment_id=experiment_id,
    )
    return ResearchHistory(
        source_path=path,
        data_sha=_sha256_file(path),
        records=rows,
        gate=gate,
    )


def _history_records(path: Path) -> tuple[HistoryRecord, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"history file does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise TypeError(f"history must be a list: {path}")
    records = tuple(_history_record(row, path) for row in payload)
    periods = tuple(record.period for record in records)
    if len(set(periods)) != len(periods):
        raise ValueError(f"history contains duplicate periods: {path}")
    return tuple(sorted(records, key=lambda record: int(record.period)))


def _history_record(row: Any, path: Path) -> HistoryRecord:
    if not isinstance(row, dict) or not row.get("period"):
        raise TypeError(f"history row must be an object with period: {path}")
    numbers = frozenset(int(number) for number in row.get("numbers") or [])
    if numbers and (len(numbers) != 20 or any(number < 1 or number > 80 for number in numbers)):
        raise ValueError(f"invalid settled numbers for period {row['period']}: {sorted(numbers)}")
    return HistoryRecord(
        period=str(row["period"]),
        numbers=numbers,
        date=str(row.get("date") or ""),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_justification(
    *,
    experiment_id: str,
    commit_sha: str,
    data_sha: str,
    reason: str,
    unlocked_by: str,
) -> Justification:
    """Build a Justification stamped with the current UTC time."""
    return Justification(
        experiment_id=str(experiment_id),
        commit_sha=str(commit_sha),
        data_sha=str(data_sha),
        reason=str(reason),
        unlocked_by=str(unlocked_by),
        unlocked_at=datetime.now(timezone.utc).isoformat(),
    )
