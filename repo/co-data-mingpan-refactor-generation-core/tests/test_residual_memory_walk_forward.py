"""The residual config for period P must be selected without seeing period P.

Historical bug: 405 configs were each replayed over the whole event history, a
winner was picked on whole-history performance, and that winner was then
replayed back across the same history — so every early period's ranking was
shaped by draws that had not happened yet. That is hyperparameter-selection
leakage, not look-ahead in the EMA state, and it inflated the shipped deltas
into max-of-N artefacts. These tests pin the nested walk-forward that replaces it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.residual_memory_producer import run as residual_memory

PREFIX_CUTS = (5, 8, 12, 20)
WARMUP = 4
RESELECT = 3


def args(tmp_path: Path, *, warmup: int = WARMUP, reselect: int = RESELECT) -> residual_memory.Args:
    return residual_memory.Args(
        validation_report=tmp_path / "validation.json",
        candidate_cache=tmp_path / "cache.json",
        candidate="gpt_data",
        output_dir=tmp_path,
        objective="prefix_avg",
        protected_depths=(5, 8),
        decays=(0.95, 0.99),
        add_weights=(0.01, 0.05),
        suppress_weights=(0.0,),
        hit_weights=(0.05,),
        top_k=20,
        prefix_cuts=PREFIX_CUTS,
        min_events=1,
        warmup_events=warmup,
        reselect_every=reselect,
    )


def events(count: int) -> tuple[residual_memory.PreparedEvent, ...]:
    raw = [
        {
            "period": str(2026001 + index),
            "generated_order": [((index * 7 + n * 3) % 80) + 1 for n in range(80)],
            "actual_numbers": [((index * 5 + n * 4) % 80) + 1 for n in range(20)],
        }
        for index in range(count)
    ]
    return residual_memory.prepare_events(raw, PREFIX_CUTS)


def test_every_period_is_emitted_exactly_once(tmp_path: Path) -> None:
    prepared = events(12)

    walk = residual_memory.walk_forward_records(prepared, args(tmp_path))

    assert [row["period"] for row in walk.records] == [item.period for item in prepared]


def test_future_events_cannot_change_an_earlier_period(tmp_path: Path) -> None:
    """The decisive property: truncating the future must reproduce the past exactly."""
    prepared = events(14)
    options = args(tmp_path)

    full = residual_memory.walk_forward_records(prepared, options)
    truncated = residual_memory.walk_forward_records(prepared[:9], options)

    assert truncated.records == full.records[:9]
    assert truncated.selection_path == [
        entry for entry in full.selection_path if entry["selected_from_events"] < 9
    ]


def test_selection_only_ever_reads_earlier_events(tmp_path: Path) -> None:
    prepared = events(14)

    walk = residual_memory.walk_forward_records(prepared, args(tmp_path))

    assert walk.selection_path, "expected at least one blind re-selection"
    for entry in walk.selection_path:
        index = entry["selected_from_events"]
        assert index >= WARMUP
        assert prepared[index].period == entry["effective_from_period"]


def test_warmup_periods_run_on_the_declared_config_not_a_selected_one(tmp_path: Path) -> None:
    prepared = events(10)
    options = args(tmp_path)

    walk = residual_memory.walk_forward_records(prepared, options)

    declared = residual_memory.config_payload(residual_memory.warmup_config(options))
    assert all(row["config"] == declared for row in walk.records[:WARMUP])


def test_out_of_sample_summary_excludes_the_warmup_window(tmp_path: Path) -> None:
    prepared = events(12)
    options = args(tmp_path)

    walk = residual_memory.walk_forward_records(prepared, options)
    summary = residual_memory.out_of_sample_summary(walk, options)

    assert summary["scored_periods"] == 12 - WARMUP
    assert summary["warmup_periods"] == WARMUP
    assert summary["configs_per_selection"] == len(residual_memory.grid(options))


def test_out_of_sample_summary_refuses_to_score_nothing(tmp_path: Path) -> None:
    prepared = events(3)
    options = args(tmp_path, warmup=10)

    walk = residual_memory.walk_forward_records(prepared, options)

    with pytest.raises(ValueError, match="no post-warmup periods"):
        residual_memory.out_of_sample_summary(walk, options)
