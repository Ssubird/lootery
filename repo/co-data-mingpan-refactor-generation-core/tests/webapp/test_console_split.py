"""Production hero router contracts."""
from __future__ import annotations

import pytest


# ---- G6: only enters_production sources may be the hero (runtime-enforced in C1) ----

def test_production_hero_channels_exclude_mingpan_native() -> None:
    from webapp.services.console import production_router as pr
    from webapp.services.freshness import production_channels

    allowed = production_channels(pr._HERO_PROVIDERS)
    assert allowed == {"live_gbm", "daily"}
    assert "legacy" not in allowed and "native" not in allowed and "codex_stage2" not in allowed


def test_select_hero_guards_nonproduction_channel() -> None:
    """If the router ever yielded a 命盘/native channel, the G6 guard must raise (never silent, G8)."""
    from webapp.services.console import production_router as pr
    from webapp.services.freshness import guard_hero_source

    with pytest.raises(ValueError, match="not a production source"):
        guard_hero_source("legacy", pr._HERO_PROVIDERS)


def test_select_hero_returns_live_gbm_when_current() -> None:
    from webapp.services.console import production_router as pr
    from webapp.services.console.loader import ReportLoad

    daily = {"target": {"period": "2026200"}}
    reports = {
        "daily_forecast": ReportLoad(None, True, {"period": "2026200", "main": {"ticket": [1, 2, 3, 4, 5]}}),
        "live_gbm_forecast": ReportLoad(None, True, {}),
        "production_decision": ReportLoad(None, False, None),
    }
    hero = pr.select_hero(reports, daily, {})
    assert hero["period"] == "2026200"
    assert hero["source"] == "live_gbm_forecast"
    assert hero["stale"] is False  # bug③: current period must not be flagged stale


def test_select_hero_flags_stale_when_period_lags(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale promoted decision must be marked stale, never presented as current."""
    from webapp.services.console import production_router as pr
    from webapp.services.console.loader import ReportLoad

    daily = {"target": {"period": "2026200"}}  # open period
    reports = {
        "daily_forecast": ReportLoad(None, True, {"period": "2026128"}),  # stale
        "live_gbm_forecast": ReportLoad(None, True, {}),
        "production_decision": ReportLoad(
            None,
            True,
            {"daily_decision": {"period": "2026128", "main": {"ticket": [1, 2, 3, 4, 5]}},},
        ),
    }
    hero = pr.select_hero(reports, daily, {})  # live empty → no current fallback
    assert hero["period"] == "2026128"
    assert hero["stale"] is True
    assert hero["target_period"] == "2026200"
