"""Hermetic tests for the freshness providers + G6 production guard (改造计划 B6).

Each provider reads ONE injected path under a FIXED clock (``FreshnessContext.now_ts``)
with mtimes set via ``os.utime`` — so ``age_days`` is exact and these snapshots never
flake. The old hard-coded ``model_freshness`` could not be tested this way at all; the
dependency-injected providers are the win B6 buys.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

NOW = 1_900_000_000.0
DAY = 86_400.0


def _write(path: Path, payload, *, age_days: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    if age_days is not None:
        mtime = NOW - age_days * DAY
        os.utime(path, (mtime, mtime))
    return path


def _ctx(history_max: str | None = "2026135"):
    from webapp.services.freshness import FreshnessContext
    return FreshnessContext(history_max=history_max, now_ts=NOW)


# -- live_gbm ---------------------------------------------------------------------

def test_live_gbm_hard_gap(tmp_path: Path) -> None:
    from webapp.services.freshness import LiveGbmFreshness
    decision = _write(tmp_path / "d.json", {"training_periods": ["2026100", "2026130"],
                                            "target_period": "2026131", "generated_at": "G"})
    rows = _write(tmp_path / "rows.json", [{"period": "2026130"}, {"target_period": "2026120"}], age_days=1.0)
    fr = LiveGbmFreshness(decision, rows).freshness(_ctx("2026135"))
    assert fr.channel == "live_gbm" and fr.enters_production is True
    assert fr.facts["training_cutoff"] == "2026130"
    assert fr.facts["target_period"] == "2026131"
    assert fr.facts["gap"] == 5
    assert fr.facts["policy_rows_max_period"] == "2026130"
    assert fr.facts["policy_rows_age_days"] == 1.0
    assert fr.stale_reasons == ("live_gbm_training_gap_5",)
    assert fr.soft_reasons == ()


def test_live_gbm_soft_gap(tmp_path: Path) -> None:
    from webapp.services.freshness import LiveGbmFreshness
    decision = _write(tmp_path / "d.json", {"training_periods": ["2026130"]})
    rows = _write(tmp_path / "rows.json", [{"period": "2026130"}], age_days=0.5)
    fr = LiveGbmFreshness(decision, rows).freshness(_ctx("2026132"))
    assert fr.facts["gap"] == 2
    assert fr.stale_reasons == ()
    assert fr.soft_reasons == ("live_gbm_training_gap_2",)


def test_live_gbm_missing_files_all_none(tmp_path: Path) -> None:
    from webapp.services.freshness import LiveGbmFreshness
    fr = LiveGbmFreshness(tmp_path / "nope.json", tmp_path / "norows.json").freshness(_ctx())
    assert fr.facts["training_cutoff"] is None
    assert fr.facts["gap"] is None
    assert fr.facts["policy_rows_max_period"] is None
    assert fr.facts["policy_rows_age_days"] is None
    assert fr.stale_reasons == () and fr.soft_reasons == ()


def test_live_gbm_corrupt_rows_keeps_age_drops_period(tmp_path: Path) -> None:
    from webapp.services.freshness import LiveGbmFreshness
    decision = _write(tmp_path / "d.json", {"training_periods": ["2026130"]})
    rows = tmp_path / "rows.json"
    rows.write_text("{not json", encoding="utf-8")
    os.utime(rows, (NOW - 2 * DAY, NOW - 2 * DAY))
    fr = LiveGbmFreshness(decision, rows).freshness(_ctx("2026130"))
    assert fr.facts["policy_rows_age_days"] == 2.0
    assert fr.facts["policy_rows_max_period"] is None
    assert fr.facts["gap"] == 0


# -- daily -----------------------------------------------------------------------

def test_daily_reads_three_line_provenance(tmp_path: Path) -> None:
    from webapp.services.freshness import DailyFreshness
    report = _write(tmp_path / "daily.json", {"three_lines_source": "archive",
                                              "three_lines_fallback_reason": None,
                                              "three_lines_archive_lag_periods": 7})
    fr = DailyFreshness(report).freshness(_ctx())
    assert fr.channel == "daily" and fr.enters_production is True
    assert fr.facts == {"source": "archive", "fallback_reason": None, "archive_lag_periods": 7}


def test_daily_missing_all_none(tmp_path: Path) -> None:
    from webapp.services.freshness import DailyFreshness
    fr = DailyFreshness(tmp_path / "nope.json").freshness(_ctx())
    assert fr.facts == {"source": None, "fallback_reason": None, "archive_lag_periods": None}


# -- legacy ----------------------------------------------------------------------

def test_legacy_scope_list_and_staleness(tmp_path: Path) -> None:
    from webapp.services.freshness import LegacyFreshness
    archive = _write(tmp_path / "arc.json", {"scope": ["2026100", "2026110", "2026120"]}, age_days=5.0)
    fr = LegacyFreshness(archive).freshness(_ctx("2026125"))
    assert fr.channel == "legacy" and fr.enters_production is False
    assert fr.facts["latest_period"] == "2026120"
    assert fr.facts["age_days"] == 5.0
    assert fr.facts["current_stale"] is True  # 5.0 > 2.0
    assert fr.facts["validation_gap"] == 5
    assert fr.stale_reasons == () and fr.soft_reasons == ()  # legacy reasons are cross-source


def test_legacy_scope_dict_form(tmp_path: Path) -> None:
    from webapp.services.freshness import LegacyFreshness
    archive = _write(tmp_path / "arc.json", {"scope": {"scope": ["2026100", "2026121"]}}, age_days=1.0)
    fr = LegacyFreshness(archive).freshness(_ctx("2026125"))
    assert fr.facts["latest_period"] == "2026121"
    assert fr.facts["current_stale"] is False  # 1.0 < 2.0


def test_legacy_missing(tmp_path: Path) -> None:
    from webapp.services.freshness import LegacyFreshness
    fr = LegacyFreshness(tmp_path / "nope.json").freshness(_ctx())
    assert fr.facts == {"latest_period": None, "age_days": None, "validation_gap": None, "current_stale": False}


# -- codex_stage2 ----------------------------------------------------------------

def test_codex_stale_and_counts(tmp_path: Path) -> None:
    from webapp.services.freshness import CodexStage2Freshness
    d = tmp_path / "codex"
    _write(d / "a.json", {}, age_days=4.0)
    _write(d / "b.json", {}, age_days=1.0)
    fr = CodexStage2Freshness(d).freshness(_ctx())
    assert fr.channel == "codex_stage2" and fr.enters_production is False
    assert fr.facts == {"max_age_days": 4.0, "min_age_days": 1.0, "file_count": 2, "stale": True}
    assert fr.soft_reasons == ()  # B8: staleness is an info-only fact, never a severity reason


def test_codex_fresh_no_reason(tmp_path: Path) -> None:
    from webapp.services.freshness import CodexStage2Freshness
    d = tmp_path / "codex"
    _write(d / "a.json", {}, age_days=1.0)
    fr = CodexStage2Freshness(d).freshness(_ctx())
    assert fr.facts["stale"] is False
    assert fr.soft_reasons == ()


def test_codex_missing_dir(tmp_path: Path) -> None:
    from webapp.services.freshness import CodexStage2Freshness
    fr = CodexStage2Freshness(tmp_path / "nope").freshness(_ctx())
    assert fr.facts == {"max_age_days": None, "min_age_days": None, "file_count": 0, "stale": False}


# -- period_gap ------------------------------------------------------------------

def test_period_gap_cross_year_and_unparseable() -> None:
    from webapp.services.freshness import period_gap
    assert period_gap("2026135", "2026130") == 5
    assert period_gap("2027005", "2026360") == 10  # (1)*365 + (5-360)
    assert period_gap(None, "2026130") is None
    assert period_gap("2026130", None) is None
    assert period_gap("badp", "2026130") is None


# -- G6 production guard ---------------------------------------------------------

def _all_providers(tmp_path: Path):
    from webapp.services.freshness import (
        CodexStage2Freshness, DailyFreshness, LegacyFreshness, LiveGbmFreshness,
    )
    return (
        LiveGbmFreshness(tmp_path / "d.json", tmp_path / "r.json"),
        DailyFreshness(tmp_path / "daily.json"),
        LegacyFreshness(tmp_path / "arc.json"),
        CodexStage2Freshness(tmp_path / "codex"),
    )


def test_production_channels_excludes_parallel_sources(tmp_path: Path) -> None:
    from webapp.services.freshness import production_channels
    assert production_channels(_all_providers(tmp_path)) == frozenset({"live_gbm", "daily"})


@pytest.mark.parametrize("blocked", ["legacy", "native", "codex_stage2", "unknown"])
def test_guard_rejects_non_production(tmp_path: Path, blocked: str) -> None:
    from webapp.services.freshness import guard_hero_source
    with pytest.raises(ValueError, match="not a production source"):
        guard_hero_source(blocked, _all_providers(tmp_path))


@pytest.mark.parametrize("allowed", ["live_gbm", "daily"])
def test_guard_allows_production(tmp_path: Path, allowed: str) -> None:
    from webapp.services.freshness import guard_hero_source
    guard_hero_source(allowed, _all_providers(tmp_path))  # no raise


def test_providers_satisfy_runtime_protocol(tmp_path: Path) -> None:
    from webapp.services.freshness import FreshnessProvider
    for p in _all_providers(tmp_path):
        assert isinstance(p, FreshnessProvider)
