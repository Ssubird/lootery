"""Freshness providers + cross-source severity (改造计划 B6).

One ``FreshnessProvider`` per active prediction source (live_gbm/daily/legacy/codex_stage2).
``webapp.services.model_freshness`` wires them with config paths and flattens
the result into the dashboard freshness card's view-model.
"""
from __future__ import annotations

from webapp.services.freshness.aggregate import aggregate
from webapp.services.freshness.codex_stage2 import CodexStage2Freshness
from webapp.services.freshness.daily import DailyFreshness
from webapp.services.freshness.legacy import LegacyFreshness
from webapp.services.freshness.protocol import (
    Freshness,
    FreshnessContext,
    FreshnessProvider,
    age_days,
    guard_hero_source,
    period_gap,
    production_channels,
)
from webapp.services.freshness.live_gbm import LiveGbmFreshness

__all__ = [
    "Freshness",
    "FreshnessContext",
    "FreshnessProvider",
    "LiveGbmFreshness",
    "DailyFreshness",
    "LegacyFreshness",
    "CodexStage2Freshness",
    "aggregate",
    "guard_hero_source",
    "production_channels",
    "period_gap",
    "age_days",
]
