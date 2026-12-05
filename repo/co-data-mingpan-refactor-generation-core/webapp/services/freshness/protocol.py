"""Freshness-provider protocol + value objects (改造计划 B6).

A ``FreshnessProvider`` answers one question for one prediction source: *how stale
is the artifact this source last produced?* It is deliberately distinct from
``co_data_mingpan.sources.SourceProvider`` (which produces ``NumberSource`` candidate
pools) — freshness is a webapp display concern, so these live in the webapp layer
and read injected paths (testable: a fixed clock + temp files give a deterministic
snapshot, which the old hard-coded ``model_freshness`` could not).

``Freshness`` is the per-source result: raw ``facts`` for the view-model plus this
source's OWN stale/soft reasons. Cross-source rules (legacy archive × daily archive
consumption) are NOT here — they are inherently multi-source and live in
``aggregate.py``.

G6 (诚实红线): ``enters_production`` marks whether a source may become the production
hero ("今天买这 5 个"). ``命盘`` (legacy) and the native parallel architecture are
``False``. ``guard_hero_source`` + ``enters_production`` make "命盘不进 production" a
**test-enforced** invariant today; runtime wiring into the hero router is deferred to
改造计划 C1 (``production_router``). It cannot leak meanwhile because the live hero path
(``prediction_loader.load_latest_daily_decision``) structurally reads only the production
``daily_decision`` channel — never the legacy/native lanes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable

# A live GBM training gap strictly greater than this (in draw periods) is a hard
# "stale" (re-train needed); 1..this is a soft "slightly_stale". Shared by the
# live GBM provider (its own gap reason) and aggregate.py (the legacy×daily cross rule).
SLIGHTLY_STALE_PERIOD_GAP = 3
SECONDS_PER_DAY = 86_400.0
# Coarse cross-year period-distance approximation (period ids are YYYYNNN, draws/yr
# are not exactly 365 but only the sign/magnitude matters for the stale verdict).
DRAWS_PER_YEAR_APPROX = 365


@dataclass(frozen=True)
class FreshnessContext:
    """Shared inputs handed to every provider in one pass.

    ``now_ts`` is injected (not read from the clock inside providers) so tests pin a
    fixed time and get byte-stable ``age_days`` values.
    """

    history_max: str | None
    now_ts: float


@dataclass(frozen=True)
class Freshness:
    """One source's freshness verdict."""

    channel: str
    enters_production: bool
    facts: Mapping[str, Any] = field(default_factory=dict)
    stale_reasons: tuple[str, ...] = ()
    soft_reasons: tuple[str, ...] = ()


@runtime_checkable
class FreshnessProvider(Protocol):
    """Reads one source's artifact and reports its staleness."""

    channel: str
    enters_production: bool

    def freshness(self, ctx: FreshnessContext) -> Freshness:
        ...


def period_gap(latest: str | None, cutoff: str | None) -> int | None:
    """Distance in draw periods between two ``YYYYNNN`` ids, or None if unparseable."""
    if not latest or not cutoff:
        return None
    try:
        lat_y, lat_n = int(latest[:4]), int(latest[4:])
        cut_y, cut_n = int(cutoff[:4]), int(cutoff[4:])
    except (ValueError, IndexError):
        return None
    if lat_y == cut_y:
        return lat_n - cut_n
    return (lat_y - cut_y) * DRAWS_PER_YEAR_APPROX + (lat_n - cut_n)


def age_days(now_ts: float, mtime: float) -> float:
    """Age of a file in days, rounded to 0.1 — matches the legacy card precision."""
    return round((now_ts - mtime) / SECONDS_PER_DAY, 1)


def production_channels(providers: Iterable[FreshnessProvider]) -> frozenset[str]:
    """Channels allowed to supply the production hero (``enters_production`` True)."""
    return frozenset(p.channel for p in providers if p.enters_production)


def guard_hero_source(channel: str, providers: Iterable[FreshnessProvider]) -> None:
    """Raise if ``channel`` is not a production source (G6 — never a silent pass, G8).

    Intended for the production hero router; runtime wiring is deferred to 改造计划 C1
    (``production_router``). TODAY this is enforced only by tests — ``命盘`` (legacy),
    native and codex are ``enters_production=False`` and rejected here — while the live
    hero path reads only the production ``daily_decision`` channel, so they cannot reach
    it by construction.
    """
    allowed = production_channels(providers)
    if channel not in allowed:
        raise ValueError(
            f"hero source {channel!r} is not a production source "
            f"(G6: 命盘/native 不进 production); allowed={sorted(allowed)}"
        )
