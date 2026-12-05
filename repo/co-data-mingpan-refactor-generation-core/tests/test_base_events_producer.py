"""Tests for base-events producer helpers."""

from __future__ import annotations

from co_data_mingpan.evaluation.walk_forward import RankingEvent
from experiments.base_events_producer import run as base_events


def test_full_ranking_pad_natural_completes_permutation() -> None:
    ranking = base_events.full_ranking(
        (3, 1, 3, 80),
        "pad_natural",
        "2026001",
        candidate="gpt_data",
    )
    assert ranking[:3] == (3, 1, 80)
    assert len(ranking) == 80
    assert sorted(ranking) == list(range(1, 81))


def test_full_ranking_fail_if_short_raises() -> None:
    try:
        base_events.full_ranking(
            (1, 2, 3),
            "fail_if_short",
            "2026001",
            candidate="gpt_data",
        )
    except ValueError as exc:
        assert "only 3 ranked numbers" in str(exc)
    else:
        raise AssertionError("short ranking should fail in fail_if_short mode")


def test_payload_schema_contains_core_compatible_events() -> None:
    events = []
    for index in range(base_events.MIN_EVENT_COUNT):
        period = str(2026000 + index)
        actual = frozenset(range(1, 21))
        events.append(RankingEvent(period, "gpt_data", tuple(range(1, 81)), actual))
    config = base_events.EmitConfig(
        config_path="config/keno8.yaml",
        candidate="gpt_data",
        candidate_mode="fast_gpt_sources",
        output_dir=base_events.DEFAULT_OUTPUT_DIR,
        full_ranking_mode="pad_natural",
        validation_tail_limit=base_events.MIN_EVENT_COUNT,
    )
    payload = base_events.build_payload(events, config)
    first = payload["recent_examples"][0]
    assert payload["component"] == "base_events"
    assert payload["split"]["event_count"] == base_events.MIN_EVENT_COUNT
    assert first["generated_order"] == list(range(1, 81))
    assert first["actual_numbers"] == list(range(1, 21))
    assert first["prefix_hits"]["5"] == 5
    assert payload["prefix_summary"]["5"]["ge5"] == base_events.MIN_EVENT_COUNT
