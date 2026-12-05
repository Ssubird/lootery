"""Injected generation services for the root-anchor research pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Sequence

from co_data_mingpan.evaluation.lockbox_gateway import load_research_history
from co_data_mingpan.predict.verifier_generation import VerifierGenerationServices

RootAnchorServices = VerifierGenerationServices

LOCKBOX_PERIODS = 120
# A lockbox thinner than this cannot support any verdict, so shrinking below it
# requires an explicit opt-in. The research chain's version guard needs
# ``base_version.cutoff <= trained_through``, and ``trained_through`` is derived as
# "the period before the last ``lockbox`` periods" — so every period removed from the
# lockbox advances the boundary by exactly one. Unblocking a cutoff of 2026280 against
# a 2104-period history therefore needs a 3-period lockbox, which is not a lockbox.
# The override exists so the operator can make that trade deliberately and loudly;
# it must never happen by silently editing the constant.
MIN_MEANINGFUL_LOCKBOX = 20
LOCKBOX_ENV = "K8_LOCKBOX_PERIODS"
THIN_LOCKBOX_ENV = "K8_ALLOW_THIN_LOCKBOX"


def lockbox_periods() -> int:
    """Resolve the lockbox size, honouring ``K8_LOCKBOX_PERIODS``.

    Refuses a thin lockbox unless ``K8_ALLOW_THIN_LOCKBOX=1`` is also set, so
    advancing the research boundary past a base version's cutoff costs a deliberate,
    auditable decision rather than an unnoticed constant change.
    """
    raw = os.environ.get(LOCKBOX_ENV)
    if raw is None or not str(raw).strip():
        return LOCKBOX_PERIODS
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{LOCKBOX_ENV} must be an integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{LOCKBOX_ENV} must be >= 0, got {value}")
    if value < MIN_MEANINGFUL_LOCKBOX and os.environ.get(THIN_LOCKBOX_ENV) != "1":
        raise ValueError(
            f"{LOCKBOX_ENV}={value} is below the meaningful minimum "
            f"({MIN_MEANINGFUL_LOCKBOX}). A lockbox that thin cannot support any "
            "verdict; it exists only to move the development boundary past a base "
            f"version's cutoff. Set {THIN_LOCKBOX_ENV}=1 to accept that explicitly."
        )
    return value
LOCKBOX_AUDIT = Path("reports/audit/evidence_lockbox.jsonl")


@dataclass(frozen=True)
class RootAnchorResearchInputs:
    history: list[dict[str, object]]
    actual_by_period: dict[str, set[int]]
    locked_periods: tuple[str, ...]
    data_sha: str
    trained_through: str


def load_research_inputs(path: Path) -> RootAnchorResearchInputs:
    research = load_research_history(
        path,
        experiment_id="root-anchor-feature-builder-v1",
        audit_log=LOCKBOX_AUDIT,
        last_n_periods=lockbox_periods(),
    )
    records = research.development_records()
    history = [
        {"period": record.period, "numbers": sorted(record.numbers), "date": record.date}
        for record in records
    ]
    return RootAnchorResearchInputs(
        history=history,
        actual_by_period={record.period: set(record.numbers) for record in records},
        locked_periods=research.locked_periods,
        data_sha=research.data_sha,
        trained_through=research.trained_through,
    )


def research_scope(path: Path) -> dict[str, object]:
    inputs = load_research_inputs(path)
    return {
        "development_trained_through": inputs.trained_through,
        "lockbox_periods": list(inputs.locked_periods),
        "lockbox_count": len(inputs.locked_periods),
        "history_data_sha256": inputs.data_sha,
    }


def development_versions(versions: Sequence[Any], trained_through: str) -> list[Any]:
    """Base versions that do not see beyond the research development boundary.

    The ``cutoff <= trained_through`` guard is a leak guard: a version trained past
    the boundary has already observed the lockbox periods, so using it would make
    every research number look better than it is. It must not be relaxed.

    When no version qualifies the pipeline is genuinely blocked, so the error names
    the available cutoffs and both legitimate remedies instead of only stating the
    boundary. Without that, the webapp's 研究证据 button fails with a message that
    does not say what to do.
    """
    eligible = [version for version in versions if int(version.cutoff) <= int(trained_through)]
    if not eligible:
        available = sorted({str(getattr(version, "cutoff", "?")) for version in versions})
        raise ValueError(
            "no base version is trained within development through "
            f"{trained_through}; available cutoffs: {available or 'none'}. "
            "The cutoff<=boundary rule is a leak guard, so it cannot be bypassed. "
            "Remedy either (a) rebuild a base version with cutoff <= "
            f"{trained_through}, or (b) advance the research development boundary to "
            ">= the smallest available cutoff in reports/research/ and regenerate the "
            "lockbox before trusting any research result."
        )
    return eligible
