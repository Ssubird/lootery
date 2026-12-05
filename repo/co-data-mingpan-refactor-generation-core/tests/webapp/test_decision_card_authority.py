"""The decision card is the single authority for "today's numbers".

Three artifacts exist for one period and they do not agree:

* ``reports/experiments/live_forecast/daily_forecast.json`` — decision card, one
  ticket + rationale + verifier score. **Authoritative.**
* ``reports/experiments/live_forecast/live_forecast.json`` — portfolio, 5 main +
  2 exploration. The ranked candidates behind the card.
* ``reports/daily_keno8/keno8_live_forecast.json`` — an older three-line producer
  that can still emit a different ticket count for the same period. Fallback only.

These tests pin which one the home page hero reads and that it is labelled.
"""

from __future__ import annotations

import pytest

from webapp.services.console import cards_decision, production_router


def _daily(period: str = "2026284") -> dict:
    return {"target": {"period": period}}


def _decision_card(period: str = "2026284") -> dict:
    return {
        "period": period,
        "main": {"ticket": [8, 15, 17, 21, 73], "rationale": "live GBM forecast + overlap gate"},
        "abstain": False,
    }


def _reports(decision: dict, portfolio: dict | None = None, promoted: dict | None = None):
    return {
        "daily_forecast": type("Load", (), {"payload": decision})(),
        "live_gbm_forecast": type("Load", (), {"payload": portfolio or {}})(),
        "production_decision": type("Load", (), {"payload": promoted or {}})(),
    }


def test_current_decision_card_is_authoritative(monkeypatch) -> None:
    monkeypatch.setattr(cards_decision, "live_gbm_is_current", lambda d, p: True)
    monkeypatch.setattr(
        cards_decision,
        "live_gbm_decision_card",
        lambda d, r: dict(d),
    )
    card = production_router.select_hero(_reports(_decision_card()), _daily(), {})
    assert card["authority"] == "decision_card"
    assert "authoritative" in card["authority_note"]
    assert card["main"]["ticket"] == [8, 15, 17, 21, 73]
    assert card["stale"] is False


def test_stale_decision_card_is_flagged_and_demoted(monkeypatch) -> None:
    monkeypatch.setattr(cards_decision, "live_gbm_is_current", lambda d, p: False)
    monkeypatch.setattr(
        cards_decision,
        "promoted_decision_card",
        lambda p: {"period": "2026280", "ticket": [1, 2, 3, 4, 5]},
    )
    monkeypatch.setattr(cards_decision, "live_forecast_is_current", lambda live, daily: False)
    card = production_router.select_hero(_reports(_decision_card()), _daily(), {})
    assert card["authority"] == "production_decision"
    assert "fallback" in card["authority_note"]
    assert card["stale"] is True
    assert card["target_period"] == "2026284"


def test_portfolio_is_never_labelled_authoritative(monkeypatch) -> None:
    """The 5-ticket portfolio must not become the headline."""
    monkeypatch.setattr(cards_decision, "live_gbm_is_current", lambda d, p: True)
    monkeypatch.setattr(cards_decision, "live_gbm_decision_card", lambda d, r: dict(d))
    card = production_router.select_hero(
        _reports(_decision_card(), portfolio={"portfolio": {"main": [1, 2, 3, 4, 5]}}),
        _daily(),
        {},
    )
    assert card["authority"] == "decision_card"
    assert "portfolio" not in card["authority_note"]


def test_authority_mapping_covers_every_hero_channel() -> None:
    for channel in (production_router._LIVE_GBM_CHANNEL, production_router._DAILY_CHANNEL):
        assert channel in production_router.AUTHORITY_BY_CHANNEL


def test_unknown_channel_degrades_to_fallback() -> None:
    stamped = production_router._stamp_authority({"period": "2026284"}, "mystery")
    assert stamped["authority"] == "fallback"
