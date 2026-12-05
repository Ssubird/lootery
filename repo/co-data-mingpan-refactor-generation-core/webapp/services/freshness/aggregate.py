"""Cross-source severity aggregation (改造计划 B6).

Replaces ``model_freshness._severity``'s 5-positional-boolean signature with one that
takes the ``{channel: Freshness}`` map. Most reasons are per-source (already on each
``Freshness``); the two ``legacy × daily`` rules are irreducibly cross-source — they
fire only when the daily report still CONSUMES the legacy archive AND that archive is
stale/lagging — so they live here, not in any single provider.

Reason ordering and the stale/soft/unknown/fresh ladder match the legacy ``_severity``
EXCEPT that codex_stage2 no longer contributes a soft reason (改造计划 B8: it is not
refreshed on this machine, so its staleness is info-only — surfaced as a fact, never a
severity signal). A snapshot test pins the rest of the ordering.
"""
from __future__ import annotations

from typing import Mapping

from webapp.services.freshness.protocol import SLIGHTLY_STALE_PERIOD_GAP, Freshness


def aggregate(by_channel: Mapping[str, Freshness]) -> tuple[str, list[str]]:
    """Return ``(severity, reasons)`` from the per-source freshness map.

    Ladder (high → low): ``stale`` (blocks the hero / verifier) → ``slightly_stale``
    (minor, usable) → ``unknown`` (no key signal at all) → ``fresh``. The live GBM training
    gap is already computed per-source, so no history context is needed here.
    """
    live_gbm = by_channel["live_gbm"]
    daily = by_channel["daily"]
    legacy = by_channel["legacy"]

    gap = live_gbm.facts.get("gap")
    legacy_current_stale = bool(legacy.facts.get("current_stale"))
    daily_uses_archive = daily.facts.get("source") == "archive"
    legacy_validation_gap = legacy.facts.get("validation_gap")

    stale = _cross_source_stale(daily_uses_archive, legacy_current_stale, legacy_validation_gap)
    stale.extend(live_gbm.stale_reasons)
    soft = list(live_gbm.soft_reasons)

    if stale:
        return "stale", stale + soft
    if soft:
        return "slightly_stale", soft
    # codex_stage2 is intentionally NOT consulted here (改造计划 B8): it is never
    # refreshed on this machine, so its age is a passive INFO fact (surfaced via
    # ``_flatten``), never a severity signal — and must not flip an unknown live GBM
    # gap into a fake "fresh" (G8).
    if gap is None and not legacy_current_stale:
        return "unknown", []
    return "fresh", []


def _cross_source_stale(
    daily_uses_archive: bool, legacy_current_stale: bool, legacy_validation_gap: int | None
) -> list[str]:
    """The two legacy-archive × daily-consumption hard-stale rules, in legacy order."""
    reasons: list[str] = []
    if legacy_current_stale and daily_uses_archive:
        reasons.append("three_line_archive_mtime_stale_and_daily_consumes_archive")
    if (
        daily_uses_archive
        and legacy_validation_gap is not None
        and legacy_validation_gap > SLIGHTLY_STALE_PERIOD_GAP
    ):
        reasons.append(f"daily_consumes_archive_with_scope_lag_{legacy_validation_gap}")
    return reasons
