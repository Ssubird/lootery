"""Freshness aggregation + build() contract snapshot (改造计划 B6).

Two layers:
1. ``aggregate`` — pins the stale/soft/unknown/fresh ladder and the EXACT reason
   ordering inherited from the legacy ``_severity`` (incl. the two legacy×daily
   cross-source rules that no single provider can own).
2. ``build`` — wires all four providers against monkeypatched fixture paths under a
   fixed clock and asserts the full view-model consumed by the model page.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

NOW = 1_900_000_000.0
DAY = 86_400.0


def _fr(channel: str, enters: bool, facts: dict, *, stale=(), soft=()):
    from webapp.services.freshness import Freshness
    return Freshness(channel=channel, enters_production=enters, facts=facts,
                     stale_reasons=tuple(stale), soft_reasons=tuple(soft))


def _bundle(*, gap=None, daily_source=None, legacy_stale=False, legacy_vgap=None,
            codex_stale=False, upstream_stale=(), upstream_soft=()):
    return {
        "live_gbm": _fr("live_gbm", True, {"gap": gap}, stale=upstream_stale, soft=upstream_soft),
        "daily": _fr("daily", True, {"source": daily_source}),
        "legacy": _fr("legacy", False, {"current_stale": legacy_stale, "validation_gap": legacy_vgap}),
        "codex_stage2": _fr("codex_stage2", False, {"stale": codex_stale}),
        "native": _fr("native", False, {}),
    }


def _agg(bundle):
    from webapp.services.freshness import aggregate
    return aggregate(bundle)


def test_fresh() -> None:
    assert _agg(_bundle(gap=0, daily_source="native")) == ("fresh", [])


def test_unknown_when_no_signal() -> None:
    assert _agg(_bundle(gap=None, daily_source="native")) == ("unknown", [])


def test_archive_consumed_but_legacy_fresh_is_not_stale() -> None:
    # daily uses archive, but archive neither mtime-stale nor scope-lagging → not stale
    assert _agg(_bundle(gap=0, daily_source="archive", legacy_stale=False, legacy_vgap=2)) == ("fresh", [])


def test_soft_upstream_gap() -> None:
    assert _agg(_bundle(gap=2, daily_source="native", upstream_soft=("live_gbm_training_gap_2",))) == (
        "slightly_stale", ["live_gbm_training_gap_2"])


def test_codex_stale_is_severity_neutral() -> None:
    # 改造计划 B8: codex_stage2 is never refreshed on this machine, so its staleness must
    # NOT escalate severity. With a fresh stage52 gap the verdict stays "fresh".
    assert _agg(_bundle(gap=0, daily_source="native", codex_stale=True)) == ("fresh", [])


def test_codex_stale_does_not_fake_fresh_when_gap_unknown() -> None:
    # G8 regression: codex stale + unknown stage52 gap stays "unknown", never a fake "fresh".
    assert _agg(_bundle(gap=None, daily_source="native", codex_stale=True)) == ("unknown", [])


def test_hard_upstream_gap() -> None:
    assert _agg(_bundle(gap=5, daily_source="native", upstream_stale=("live_gbm_training_gap_5",))) == (
        "stale", ["live_gbm_training_gap_5"])


def test_cross_rule_both_fire_in_order() -> None:
    assert _agg(_bundle(gap=0, daily_source="archive", legacy_stale=True, legacy_vgap=5)) == (
        "stale", ["three_line_archive_mtime_stale_and_daily_consumes_archive",
                  "daily_consumes_archive_with_scope_lag_5"])


def test_cross_rule1_only_mtime_stale() -> None:
    assert _agg(_bundle(gap=0, daily_source="archive", legacy_stale=True, legacy_vgap=2)) == (
        "stale", ["three_line_archive_mtime_stale_and_daily_consumes_archive"])


def test_cross_rule2_only_scope_lag() -> None:
    assert _agg(_bundle(gap=0, daily_source="archive", legacy_stale=False, legacy_vgap=9)) == (
        "stale", ["daily_consumes_archive_with_scope_lag_9"])


def test_full_stack_ordering() -> None:
    assert _agg(_bundle(gap=5, daily_source="archive", legacy_stale=True, legacy_vgap=7,
                        upstream_stale=("live_gbm_training_gap_5",))) == (
        "stale", ["three_line_archive_mtime_stale_and_daily_consumes_archive",
                  "daily_consumes_archive_with_scope_lag_7",
                  "live_gbm_training_gap_5"])


# -- build() full contract snapshot ----------------------------------------------

def _wire(monkeypatch, tmp_path: Path, *, daily_source, legacy_age, codex_age, history="2026135", cutoff_periods):
    from webapp.services import model_freshness as mf

    def w(name, payload, age=None):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")
        if age is not None:
            os.utime(p, (NOW - age * DAY, NOW - age * DAY))
        return p

    monkeypatch.setattr(mf, "HISTORY_PATH", w("history.json", [{"period": history}]))
    monkeypatch.setattr(mf, "LIVE_GBM_FORECAST",
                        w("d.json", {"training_periods": cutoff_periods, "target_period": "2026131", "generated_at": "G"}))
    rows = w("rows.json", [{"period": cutoff_periods[-1]}], age=1.0)
    monkeypatch.setattr(mf, "_policy_rows_path", lambda: rows)
    monkeypatch.setattr(mf, "DAILY_REPORT_PATH",
                        w("daily.json", {"three_lines_source": daily_source,
                                         "three_lines_fallback_reason": None,
                                         "three_lines_archive_lag_periods": 4,
                                         "target": {"period": "2026131"}}))
    monkeypatch.setattr(mf, "THREE_LINE_ARCHIVE",
                        w("arc.json", {"scope": ["2026100", "2026110", "2026128"]}, age=legacy_age))
    codex_dir = tmp_path / "codex"
    w("codex/a.json", {}, age=codex_age)
    monkeypatch.setattr(mf, "CODEX_STAGE2_DIR", codex_dir)
    return mf


def test_build_full_contract_stale(monkeypatch, tmp_path: Path) -> None:
    mf = _wire(monkeypatch, tmp_path, daily_source="archive", legacy_age=5.0, codex_age=4.0,
               cutoff_periods=["2026100", "2026130"])
    out = mf.build(now_ts=NOW)
    gen = datetime.fromtimestamp(NOW - DAY, tz=timezone.utc).isoformat(timespec="seconds")
    assert out == {
        "history_max_period": "2026135",
        "live_gbm_training_cutoff": "2026130",
        "live_gbm_training_periods": ["2026100", "2026130"],
        "live_gbm_generated_at": "G",
        "live_gbm_target_period": "2026131",
        "policy_rows_generated_at": gen,
        "policy_rows_max_period": "2026130",
        "policy_rows_age_days": 1.0,
        "gap_periods": 5,
        "three_line_latest_period": "2026128",
        "three_line_age_days": 5.0,
        "three_line_gap_periods": 7,
        "three_line_current_stale": True,
        "three_line_validation_gap_periods": 7,
        "codex_stage2_max_age_days": 4.0,
        "codex_stage2_stale": True,
        "daily_three_lines_source": "archive",
        "daily_three_lines_fallback_reason": None,
        "daily_three_lines_archive_lag_periods": 4,
        "severity": "stale",
        # B8: codex_age=4.0 sets the codex_stage2_stale FACT (above) but NO severity
        # reason — codex is severity-neutral. The three real reasons remain, in order.
        "severity_reasons": [
            "three_line_archive_mtime_stale_and_daily_consumes_archive",
            "daily_consumes_archive_with_scope_lag_7",
            "live_gbm_training_gap_5",
        ],
    }


def test_build_full_contract_fresh(monkeypatch, tmp_path: Path) -> None:
    mf = _wire(monkeypatch, tmp_path, daily_source="native", legacy_age=1.0, codex_age=1.0,
               history="2026130", cutoff_periods=["2026130"])
    out = mf.build(now_ts=NOW)
    assert out["gap_periods"] == 0
    assert out["severity"] == "fresh"
    assert out["severity_reasons"] == []
    assert out["daily_three_lines_source"] == "native"
    assert out["three_line_current_stale"] is False
    assert out["codex_stage2_stale"] is False
