"""Production hero selection + G6 runtime guard (改造计划 C1).

The dashboard hero ("今天买这 5 个") is one of three production sources, chosen by
recency: the live GBM forecast when it targets the open period, else the promoted
production decision, else the period-aligned live forecast. This module owns that
choice so it is testable in isolation, and it enforces the G6 invariant at RUNTIME —
only an ``enters_production`` source may be the hero (命盘/native/codex never). That
runtime wiring is exactly what B6 deferred to C1; until now ``guard_hero_source`` was
test-enforced only (改造计划 B6 / freshness/protocol.py).
"""
from __future__ import annotations

from typing import Any

from webapp.services.console import cards_decision
from webapp.services.console.loader import ReportLoad
from webapp.services.freshness import (
    CodexStage2Freshness,
    DailyFreshness,
    LegacyFreshness,
    LiveGbmFreshness,
    guard_hero_source,
)

# ``channel`` / ``enters_production`` are class attributes, so the G6 guard reads the
# production-source allowlist straight off the provider classes — no path wiring, no
# filesystem IO (the per-source freshness() pass that needs paths lives in
# model_freshness; the guard only needs the flags).
_HERO_PROVIDERS = (
    LiveGbmFreshness,
    DailyFreshness,
    LegacyFreshness,
    CodexStage2Freshness,
)

# The two production hero channels. The live forecast is part of the daily production
# pipeline, so it rides the "daily" channel rather than introducing a new one.
_LIVE_GBM_CHANNEL = "live_gbm"
_DAILY_CHANNEL = "daily"


def select_hero(
    reports: dict[str, ReportLoad],
    daily: dict[str, Any],
    live: dict[str, Any],
) -> dict[str, Any]:
    """Pick the production decision card and enforce the G6 source guard at runtime.

    改造计划 bug③: when neither live GBM nor the live forecast targets the open period,
    we must not present a stale registry-promoted decision (an old period like
    2026128) as "today's numbers". We still return that card (so the page has content) but
    stamp ``stale`` + ``target_period`` so the template shows "本期推荐尚未生成 — 请点刷新"
    instead of passing an old period off as current (G8 — no silent stale fallback).
    """
    target_period = str((daily.get("target") or {}).get("period") or "")
    decision = reports["daily_forecast"].payload or {}
    report = reports["live_gbm_forecast"].payload or {}

    if cards_decision.live_gbm_is_current(decision, target_period):
        card = cards_decision.live_gbm_decision_card(decision, report)
        channel = _LIVE_GBM_CHANNEL
    else:
        card = cards_decision.promoted_decision_card(reports["production_decision"].payload or {})
        channel = _DAILY_CHANNEL
        if cards_decision.live_forecast_is_current(live, daily) and str(card.get("period") or "") != target_period:
            card = cards_decision.live_forecast_decision_card(live)

    card = _stamp_currency(card, target_period)
    card = _stamp_authority(card, channel)
    guard_hero_source(channel, _HERO_PROVIDERS)  # G6: 命盘/native/codex 不可成 hero
    return card


# Which artifact is allowed to state "today's numbers", and what the others are for.
# The decision card (daily_forecast.json: one ticket + rationale + verifier score) is
# authoritative. The portfolio (live_forecast.json: 5 main + 2 exploration) is the
# ranked candidate list behind it. keno8_live_forecast.json is an older three-line
# producer that can still emit a different ticket count for the same period, so it is
# a fallback only and must never be presented as the headline.
AUTHORITY_BY_CHANNEL = {
    _LIVE_GBM_CHANNEL: "decision_card",
    _DAILY_CHANNEL: "production_decision",
}


def _stamp_authority(card: dict[str, Any], channel: str) -> dict[str, Any]:
    return {
        **card,
        "authority": AUTHORITY_BY_CHANNEL.get(channel, "fallback"),
        "authority_note": (
            "authoritative: today's single recommendation"
            if channel == _LIVE_GBM_CHANNEL
            else "fallback: authoritative decision card was not current for the target period"
        ),
    }


def _stamp_currency(card: dict[str, Any], target_period: str) -> dict[str, Any]:
    """Flag the hero card stale when its period lags the open target period (G8)."""
    card_period = str(card.get("period") or "")
    stale = bool(target_period) and card_period != target_period
    return {**card, "target_period": target_period, "stale": stale}
