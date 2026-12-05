"""Tests for Stage40 trailing_K50_hit4plus_rate monitor field.

Phase 6 monitor — stage44 paired bootstrap p>0.24 证伪决策用途，仅作可观察字段。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "stage40_portfolio_optimizer"

spec = importlib.util.spec_from_file_location("stage40_run", EXPERIMENT / "run.py")
stage40 = importlib.util.module_from_spec(spec)
sys.modules["stage40_run"] = stage40
spec.loader.exec_module(stage40)


def _make_verifier(periods_hit_flags: list[tuple[str, bool]]) -> dict:
    """Build a synthetic verifier report where each period's top_k[0].ticket
    either fully covers actual (hit5 → counts as hit4+) or has no overlap (miss)."""
    decisions = []
    for period, is_hit in periods_hit_flags:
        ticket = [1, 2, 3, 4, 5] if is_hit else [76, 77, 78, 79, 80]
        decisions.append({
            "period": period,
            "abstain": False,
            "ticket": ticket,
            "score_median": 0.5,
            "source_layer": "test",
            "verifier_score": 1.0,
            "top_k": [{"score": 1.0, "source_layer": "test", "ticket": ticket}],
        })
    return {"decisions": decisions}


def _make_history(periods: list[str], actual: list[int]) -> dict[str, set[int]]:
    return {p: set(actual) for p in periods}


def test_trailing_rate_returns_none_when_warmup_insufficient():
    verifier = _make_verifier([(str(2000 + i), True) for i in range(10)])
    history = _make_history([str(2000 + i) for i in range(10)], [1, 2, 3, 4, 5])
    rate = stage40.trailing_candidate_hit4plus_rate(verifier, history, "2009", window=50)
    assert rate is None


def test_trailing_rate_all_hits_returns_one():
    flags = [(str(2000 + i), True) for i in range(60)]
    verifier = _make_verifier(flags)
    history = _make_history([str(2000 + i) for i in range(60)], [1, 2, 3, 4, 5])
    # Current period 2055 → window = 50 previous (2005..2054) all hit
    rate = stage40.trailing_candidate_hit4plus_rate(verifier, history, "2055", window=50)
    assert rate == 1.0


def test_trailing_rate_all_misses_returns_zero():
    flags = [(str(2000 + i), False) for i in range(60)]
    verifier = _make_verifier(flags)
    history = _make_history([str(2000 + i) for i in range(60)], [1, 2, 3, 4, 5])
    rate = stage40.trailing_candidate_hit4plus_rate(verifier, history, "2055", window=50)
    assert rate == 0.0


def test_trailing_rate_mixed():
    # 50 periods before 2055; first 10 hit, next 40 miss → rate 0.2
    flags = [(str(2000 + i), i < 15) for i in range(60)]  # 2000..2059
    # Window = pp[2005..2054] = 50 periods (idx 5..54): hits at idx 5..14 = 10 hits
    verifier = _make_verifier(flags)
    history = _make_history([str(2000 + i) for i in range(60)], [1, 2, 3, 4, 5])
    rate = stage40.trailing_candidate_hit4plus_rate(verifier, history, "2055", window=50)
    assert rate == 0.2


def test_trailing_rate_unknown_period_returns_none():
    verifier = _make_verifier([(str(2000 + i), True) for i in range(60)])
    history = _make_history([str(2000 + i) for i in range(60)], [1, 2, 3, 4, 5])
    rate = stage40.trailing_candidate_hit4plus_rate(verifier, history, "9999", window=50)
    assert rate is None


def test_daily_decision_diagnostics_includes_trailing_field():
    portfolio = {
        "period": "2026128",
        "abstain": False,
        "abstain_reason": None,
        "tickets": [{"ticket": [1, 2, 3, 4, 5], "verifier_score": 1.0, "source_layer": "test"}],
        "candidate_pool_size": 10,
        "verifier_top1_score": 1.0,
        "verifier_score_distribution_median": 0.5,
        "portfolio_avg_shared_numbers": 0.0,
    }
    daily = stage40.daily_decision(portfolio, stage37=None, trailing_K50_hit4plus_rate=0.18)
    assert "trailing_K50_hit4plus_rate" in daily["diagnostics"]
    assert daily["diagnostics"]["trailing_K50_hit4plus_rate"] == 0.18


def test_daily_decision_trailing_field_defaults_to_none():
    portfolio = {
        "period": "2026128",
        "abstain": False,
        "abstain_reason": None,
        "tickets": [{"ticket": [1, 2, 3, 4, 5], "verifier_score": 1.0, "source_layer": "test"}],
        "candidate_pool_size": 10,
        "verifier_top1_score": 1.0,
        "verifier_score_distribution_median": 0.5,
        "portfolio_avg_shared_numbers": 0.0,
    }
    daily = stage40.daily_decision(portfolio, stage37=None)
    assert daily["diagnostics"]["trailing_K50_hit4plus_rate"] is None


def test_select_portfolio_unaffected_by_trailing_rate():
    """Trailing rate is monitor-only — abstain logic must not consume it."""
    # select_portfolio signature doesn't take trailing rate at all
    import inspect
    sig = inspect.signature(stage40.select_portfolio)
    assert "trailing" not in str(sig).lower()
    assert "trailing_K50" not in str(sig)
