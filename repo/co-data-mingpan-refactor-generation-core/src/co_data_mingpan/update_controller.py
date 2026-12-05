"""Per-settlement production update controller.

The controller freezes the settled prediction, evaluates it, refits only the
walk-forward isotonic calibrators, records the complete event in an atomic
hash-chained registry, and commits in-memory state only after publication.
Core retraining remains manual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from co_data_mingpan.constants import KENO8_DRAW_SIZE, KENO8_NUMBERS
from co_data_mingpan.evaluation.calibration import brier_score
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.surface_calibration import (
    MIN_CALIBRATION_PERIODS,
    RawLine,
    fit_calibrator,
)
from co_data_mingpan.update_registry import ForwardRegistry, SettlementProvenance

EPSILON = 1e-12
DRIFT_EWMA_ALPHA = 0.3
DEFAULT_MEDIUM_DRIFT_THRESHOLD = 1.0
DEFAULT_SLOW_DRIFT_THRESHOLD = 2.0
MEDIUM_REFIT_PERIODS = 32
SLOW_RETRAIN_PERIODS = 128
EXPECTED_TOP20 = KENO8_DRAW_SIZE * KENO8_DRAW_SIZE / len(KENO8_NUMBERS)
ONLINE_CALIBRATOR_PREFIX = "isotonic:"


@dataclass(frozen=True)
class UpdateDecision:
    """Decision emitted after one settled period."""

    period: str
    fast_update: bool
    medium_refit: bool
    slow_retrain: bool
    drift_score: float
    reason: str


@dataclass(frozen=True)
class PeriodEvaluation:
    """Frozen prediction evaluation against a settled draw."""

    brier: float
    log_loss: float
    top20_enrichment: dict[str, float]


@dataclass(frozen=True)
class UpdatePolicy:
    medium_periods: int = MEDIUM_REFIT_PERIODS
    slow_periods: int = SLOW_RETRAIN_PERIODS
    medium_drift_threshold: float = DEFAULT_MEDIUM_DRIFT_THRESHOLD
    slow_drift_threshold: float = DEFAULT_SLOW_DRIFT_THRESHOLD

    def __post_init__(self) -> None:
        if self.medium_periods <= 0 or self.slow_periods <= 0:
            raise ValueError("update cadence periods must be positive")
        if self.slow_periods % self.medium_periods != 0:
            raise ValueError("slow cadence must be a multiple of medium cadence")
        if self.slow_drift_threshold < self.medium_drift_threshold:
            raise ValueError("slow drift threshold must not be below medium threshold")


@dataclass(frozen=True)
class _PendingUpdate:
    decision: UpdateDecision
    evaluation: PeriodEvaluation
    calibration_train: dict[str, list[RawLine]]
    calibrator_ids: tuple[str, ...]
    drift_ewma: float
    settlement_index: int
    last_medium_period: str | None
    last_slow_period: str | None


class UpdateController:
    """Advance production state through one atomic settlement transaction."""

    def __init__(
        self,
        *,
        registry_path: Path,
        calibration_history: Mapping[str, Sequence[RawLine]],
        medium_drift_threshold: float = DEFAULT_MEDIUM_DRIFT_THRESHOLD,
        slow_drift_threshold: float | None = None,
    ) -> None:
        effective_slow_threshold = (
            slow_drift_threshold
            if slow_drift_threshold is not None
            else max(DEFAULT_SLOW_DRIFT_THRESHOLD, medium_drift_threshold * 2.0)
        )
        self._policy = UpdatePolicy(
            medium_drift_threshold=medium_drift_threshold,
            slow_drift_threshold=effective_slow_threshold,
        )
        self._registry = ForwardRegistry(registry_path)
        self._frozen: dict[str, tuple[NumberSource, ...]] = {}
        self._calibration_train = {
            name: list(lines) for name, lines in calibration_history.items()
        }
        self._drift_ewma = 0.0
        self._last_medium_period: str | None = None
        self._last_slow_period: str | None = None
        self._history: list[UpdateDecision] = []
        self._restore_registry_state()

    @property
    def history(self) -> tuple[UpdateDecision, ...]:
        return tuple(self._history)

    def freeze(self, sources: Sequence[NumberSource]) -> None:
        """Freeze one period's source bundle as an immutable snapshot."""
        snapshot = tuple(sources)
        if not snapshot:
            raise ValueError("cannot freeze an empty source bundle")
        periods = {source.period for source in snapshot}
        if len(periods) != 1:
            raise ValueError(f"cannot freeze mixed periods: {sorted(periods)}")
        period = snapshot[0].period
        existing = self._frozen.get(period)
        if existing is not None and existing != snapshot:
            raise ValueError(f"period {period} already frozen with different sources")
        self._frozen[period] = snapshot

    def on_settled_period(
        self,
        period: str,
        actual: frozenset[int],
        current_sources: Sequence[NumberSource],
        *,
        provenance: SettlementProvenance,
    ) -> UpdateDecision:
        """Evaluate, publish, then commit one settled period."""
        period = str(period)
        existing = self._registry.record_for(period)
        if existing is not None:
            _validate_retry(existing, actual, provenance)
            return _decision_from_record(existing)
        frozen = self._settled_snapshot(period, actual, current_sources)
        pending = self._prepare_update(period, frozen, actual)
        self._registry.append(_registry_payload(pending, actual, provenance))
        self._commit(pending)
        return pending.decision

    def _settled_snapshot(
        self,
        period: str,
        actual: frozenset[int],
        current_sources: Sequence[NumberSource],
    ) -> tuple[NumberSource, ...]:
        if not actual:
            raise ValueError(f"{period}: settled period must carry actual numbers")
        frozen = self._frozen.get(period)
        if frozen is None:
            self.freeze(current_sources)
            frozen = self._frozen[period]
        if any(source.period != period for source in frozen):
            raise ValueError(f"{period}: frozen source period mismatch")
        return frozen

    def _prepare_update(
        self,
        period: str,
        frozen: Sequence[NumberSource],
        actual: frozenset[int],
    ) -> _PendingUpdate:
        evaluation = _evaluate(frozen, actual)
        calibration_train, calibrator_ids = self._update_calibrators(frozen, actual)
        drift = _next_drift(self._drift_ewma, evaluation)
        settlement_index = len(self._history) + 1
        decision = _decision(
            period,
            drift,
            settlement_index=settlement_index,
            policy=self._policy,
        )
        return _PendingUpdate(
            decision=decision,
            evaluation=evaluation,
            calibration_train=calibration_train,
            calibrator_ids=calibrator_ids,
            drift_ewma=drift,
            settlement_index=settlement_index,
            last_medium_period=period if decision.medium_refit else self._last_medium_period,
            last_slow_period=period if decision.slow_retrain else self._last_slow_period,
        )

    def _update_calibrators(
        self,
        frozen: Sequence[NumberSource],
        actual: frozenset[int],
    ) -> tuple[dict[str, list[RawLine]], tuple[str, ...]]:
        histories = {name: list(lines) for name, lines in self._calibration_train.items()}
        pending_lines: list[tuple[NumberSource, RawLine]] = []
        for source in frozen:
            if source.surface is None or not source.surface.calibrator_id.startswith(ONLINE_CALIBRATOR_PREFIX):
                continue
            train = histories.setdefault(source.name, [])
            line = _settled_line(source, actual, len(train))
            train.append(line)
            pending_lines.append((source, line))
        self._require_calibration_depth(histories, pending_lines)
        calibrator_ids: list[str] = []
        for source, line in pending_lines:
            train = histories[source.name]
            calibrator = fit_calibrator(source.name, train)
            if calibrator.trained_through != line.period:
                raise ValueError(
                    f"{source.name}: calibrator trained_through {calibrator.trained_through} "
                    f"does not equal settled period {line.period}"
                )
            calibrator_ids.append(calibrator.calibrator_id)
        return histories, tuple(calibrator_ids)

    @staticmethod
    def _require_calibration_depth(
        histories: Mapping[str, Sequence[RawLine]],
        pending_lines: Sequence[tuple[NumberSource, RawLine]],
    ) -> None:
        for source, _ in pending_lines:
            period_count = len(histories[source.name])
            if period_count < MIN_CALIBRATION_PERIODS:
                raise ValueError(
                    f"{source.name}: calibration history has {period_count} periods; "
                    f"need at least {MIN_CALIBRATION_PERIODS}"
                )

    def _commit(self, pending: _PendingUpdate) -> None:
        self._calibration_train = pending.calibration_train
        self._drift_ewma = pending.drift_ewma
        self._last_medium_period = pending.last_medium_period
        self._last_slow_period = pending.last_slow_period
        self._history.append(pending.decision)

    def _restore_registry_state(self) -> None:
        rows = self._registry.records()
        if not rows:
            return
        self._history = [_decision_from_record(row) for row in rows]
        tail = rows[-1]
        self._drift_ewma = self._history[-1].drift_score
        self._last_medium_period = _optional_period(tail.get("last_medium_period"))
        self._last_slow_period = _optional_period(tail.get("last_slow_period"))


def _evaluate(
    frozen: Sequence[NumberSource],
    actual: frozenset[int],
) -> PeriodEvaluation:
    probabilities: list[list[float]] = []
    labels: list[list[int]] = []
    enrichment: dict[str, float] = {}
    for source in frozen:
        surface = source.surface
        if surface is None:
            continue
        probabilities.append(list(surface.probabilities))
        labels.append([1 if number in actual else 0 for number in KENO8_NUMBERS])
        hits = len(set(surface.top(KENO8_DRAW_SIZE)) & actual)
        enrichment[source.name] = hits / EXPECTED_TOP20
    if not probabilities:
        raise ValueError("frozen sources carry no calibrated surface")
    return PeriodEvaluation(
        brier=brier_score(probabilities, labels),
        log_loss=_log_loss(probabilities, labels),
        top20_enrichment=enrichment,
    )


def _settled_line(source: NumberSource, actual: frozenset[int], order: int) -> RawLine:
    surface = source.surface
    if surface is None:
        raise ValueError(f"{source.name}: cannot create a settled line without a surface")
    return RawLine(
        source=source.name,
        period=source.period,
        order=order,
        scores=surface.raw_scores,
        actual=actual,
        model_hash=surface.model_hash,
    )


def _next_drift(previous: float, evaluation: PeriodEvaluation) -> float:
    values = evaluation.top20_enrichment.values()
    if not values:
        return previous
    deviation = sum(abs(value - 1.0) for value in values) / len(evaluation.top20_enrichment)
    return DRIFT_EWMA_ALPHA * deviation + (1.0 - DRIFT_EWMA_ALPHA) * previous


def _decision(
    period: str,
    drift: float,
    *,
    settlement_index: int,
    policy: UpdatePolicy,
) -> UpdateDecision:
    medium_cadence = settlement_index % policy.medium_periods == 0
    slow_cadence = settlement_index % policy.slow_periods == 0
    slow = slow_cadence or drift >= policy.slow_drift_threshold
    medium = slow or medium_cadence or drift >= policy.medium_drift_threshold
    reason = _decision_reason(
        drift,
        settlement_index=settlement_index,
        medium=medium,
        slow=slow,
        policy=policy,
    )
    return UpdateDecision(
        period=period,
        fast_update=True,
        medium_refit=medium,
        slow_retrain=slow,
        drift_score=round(drift, 6),
        reason=reason,
    )


def _decision_reason(
    drift: float,
    *,
    settlement_index: int,
    medium: bool,
    slow: bool,
    policy: UpdatePolicy,
) -> str:
    triggers: list[str] = []
    if settlement_index % policy.medium_periods == 0:
        triggers.append(f"medium_cadence:{policy.medium_periods}")
    if settlement_index % policy.slow_periods == 0:
        triggers.append(f"slow_cadence:{policy.slow_periods}")
    if drift >= policy.medium_drift_threshold:
        triggers.append(f"medium_drift:{policy.medium_drift_threshold}")
    if drift >= policy.slow_drift_threshold:
        triggers.append(f"slow_drift:{policy.slow_drift_threshold}")
    if slow:
        return f"{','.join(triggers)}; core retrain may enter challenger only (manual promote)"
    if medium:
        return f"{','.join(triggers)}; run derivative refresh"
    return f"settlement:{settlement_index}; drift {drift:.4f}; fast calibration update only"


def _registry_payload(
    pending: _PendingUpdate,
    actual: frozenset[int],
    provenance: SettlementProvenance,
) -> dict[str, object]:
    decision = pending.decision
    evaluation = pending.evaluation
    return {
        "kind": "forward_registry",
        "period": decision.period,
        "actual_numbers": sorted(actual),
        "provenance": provenance.as_dict(),
        "decision": {
            "fast_update": decision.fast_update,
            "medium_refit": decision.medium_refit,
            "slow_retrain": decision.slow_retrain,
            "drift_score": decision.drift_score,
            "reason": decision.reason,
        },
        "evaluation": {
            "brier": round(evaluation.brier, 6),
            "log_loss": round(evaluation.log_loss, 6),
            "top20_enrichment": {
                name: round(value, 6)
                for name, value in evaluation.top20_enrichment.items()
            },
        },
        "calibrators": [
            *pending.calibrator_ids,
        ],
        "settlement_index": pending.settlement_index,
        "last_medium_period": pending.last_medium_period,
        "last_slow_period": pending.last_slow_period,
    }


def _validate_retry(
    record: Mapping[str, object],
    actual: frozenset[int],
    provenance: SettlementProvenance,
) -> None:
    if record.get("actual_numbers") != sorted(actual):
        raise ValueError(f"period {record['period']} retry carries different actual numbers")
    if record.get("provenance") != provenance.as_dict():
        raise ValueError(f"period {record['period']} retry carries different provenance")


def _decision_from_record(record: Mapping[str, object]) -> UpdateDecision:
    value = record.get("decision")
    if not isinstance(value, Mapping):
        raise ValueError(f"period {record.get('period')} registry decision is malformed")
    return UpdateDecision(
        period=str(record["period"]),
        fast_update=bool(value["fast_update"]),
        medium_refit=bool(value["medium_refit"]),
        slow_retrain=bool(value["slow_retrain"]),
        drift_score=float(value["drift_score"]),
        reason=str(value["reason"]),
    )


def _optional_period(value: object) -> str | None:
    return str(value) if value not in (None, "") else None


def _log_loss(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
) -> float:
    total = 0.0
    count = 0
    for probs_row, labels_row in zip(probabilities, labels):
        for probability, label in zip(probs_row, labels_row):
            clipped = min(max(probability, EPSILON), 1.0 - EPSILON)
            total += label * math.log(clipped) + (1 - label) * math.log(1.0 - clipped)
            count += 1
    if count == 0:
        raise ValueError("empty arrays in log loss")
    return -total / count
