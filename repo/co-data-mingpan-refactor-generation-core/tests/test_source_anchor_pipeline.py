import json
from dataclasses import replace
from pathlib import Path

from co_data_mingpan.anchor_pipeline import source_anchor_pipeline as pipeline
from co_data_mingpan.anchor_pipeline import anchor_cache
from co_data_mingpan.anchor_pipeline import root_anchor_services
from co_data_mingpan.anchor_pipeline.anchor_backbone import (
    AnchorContext,
    anchorized_ranking,
    anchorized_ticket,
)


def test_anchorized_ranking_ignores_target_actual_numbers() -> None:
    base_actuals = {
        "100": {10, 20, 30},
        "101": {5, 15, 25},
    }
    period_order = ("100", "101", "102")
    clean = AnchorContext(base_actuals, period_order)
    with_target_actual = AnchorContext({**base_actuals, "102": {78, 79, 80}}, period_order)

    clean_rank = anchorized_ranking(clean, period="102", variant="root_anchor_cold50", ranking=[1, 2, 3, 4, 5])
    leaked_rank = anchorized_ranking(
        with_target_actual,
        period="102",
        variant="root_anchor_cold50",
        ranking=[1, 2, 3, 4, 5],
    )

    assert clean_rank == leaked_rank


def test_anchorized_ticket_keeps_five_unique_valid_numbers() -> None:
    context = AnchorContext(
        {
            "100": {10, 20, 30},
            "101": {5, 15, 25},
        },
        ("100", "101"),
    )

    ticket = anchorized_ticket(context, period="102", variant="root_anchor_blend", ticket=[1, 2, 3, 4, 5])

    assert len(ticket) == 5
    assert len(set(ticket)) == 5
    assert all(1 <= number <= 80 for number in ticket)
    assert len(set(ticket) & {1, 2, 3, 4, 5}) >= 3


def test_non_root_variant_only_completes_ranking() -> None:
    context = AnchorContext({}, ())

    ranking = anchorized_ranking(context, period="102", variant="direct_source", ranking=[3, 3, 2])

    assert ranking[:4] == [3, 2, 1, 4]
    assert len(ranking) == 80


def test_source_anchor_research_history_excludes_last_120_periods(tmp_path, monkeypatch) -> None:
    history_path = tmp_path / "history.json"
    rows = [
        {
            "period": str(2026001 + index),
            "date": f"2026-01-{(index % 28) + 1:02d}",
            "numbers": list(range(1, 21)),
        }
        for index in range(130)
    ]
    history_path.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(root_anchor_services, "LOCKBOX_AUDIT", tmp_path / "lockbox.jsonl")

    inputs = root_anchor_services.load_research_inputs(history_path)

    assert len(inputs.history) == 10
    assert len(inputs.locked_periods) == 120
    assert inputs.trained_through == rows[9]["period"]
    assert set(inputs.actual_by_period).isdisjoint(inputs.locked_periods)


def test_source_anchor_pipeline_does_not_import_retired_implementation() -> None:
    source = Path(pipeline.__file__).read_text(encoding="utf-8")

    assert "stage52_live_inference" not in source
    assert "stage52._" not in source


def fingerprint_context(tmp_path: Path) -> tuple[pipeline.Config, pipeline.Context]:
    history = tmp_path / "history.json"
    history.write_text("[]", encoding="utf-8")
    config = pipeline.Config(
        history_path=history,
        archive_root=tmp_path,
        experiments_dir=tmp_path,
        output_dir=tmp_path,
        target_count=2,
        lag_periods=(1,),
        topk_size=30,
        max_main=5,
        max_exploration=2,
        max_shared_numbers=3,
        classifier_seed=42,
        max_pairs_per_period=250,
        publish_fixed=False,
        reuse_published=True,
        reuse_report=tmp_path / "reuse.json",
    )
    context = pipeline.Context(
        config=config,
        history=[],
        actual_by_period={},
        versions=[],
        period_order=(),
        anchors=AnchorContext({}, ()),
    )
    return config, context


def test_source_anchor_pipeline_fingerprint_changes_with_config(tmp_path: Path) -> None:
    config, context = fingerprint_context(tmp_path)
    changed = replace(config, topk_size=31)
    assert pipeline.pipeline_fingerprint(config) != pipeline.pipeline_fingerprint(changed)


def test_source_anchor_pipeline_fingerprint_ignores_appended_history(tmp_path: Path) -> None:
    config, context = fingerprint_context(tmp_path)
    before = pipeline.pipeline_fingerprint(config)
    config.history_path.write_text('[{"period":"1","numbers":[1]}]', encoding="utf-8")
    assert before == pipeline.pipeline_fingerprint(config)


def test_target_history_fingerprint_ignores_future_and_detects_correction() -> None:
    history = [
        {"period": "100", "numbers": [1, 2]},
        {"period": "101", "numbers": [3, 4]},
    ]
    before = anchor_cache.target_history_fingerprints(history, ["100"])
    with_future = anchor_cache.target_history_fingerprints(
        [*history, {"period": "102", "numbers": [5, 6]}],
        ["100"],
    )
    corrected = anchor_cache.target_history_fingerprints(
        [{"period": "100", "numbers": [1, 9]}, history[1]],
        ["100"],
    )

    assert with_future == before
    assert corrected != before


def make_version(tmp_path: Path, stamp: str = "20260101") -> pipeline.base_versions.BaseVersion:
    paths = [tmp_path / f"{stamp}-{name}.json" for name in ("rows", "events", "residual")]
    for index, path in enumerate(paths):
        path.write_text(f"artifact-{index}", encoding="utf-8")
    return pipeline.base_versions.BaseVersion(
        stamp=stamp,
        cutoff="2026001",
        first_period="2025001",
        policy_rows_path=paths[0],
        base_events_path=paths[1],
        residual_memory_path=paths[2],
    )


def test_version_fingerprint_changes_only_for_modified_version(tmp_path: Path) -> None:
    first = make_version(tmp_path, "20260101")
    second = make_version(tmp_path, "20260102")
    first_before = anchor_cache.version_fingerprint(first)
    second_before = anchor_cache.version_fingerprint(second)

    first.policy_rows_path.write_text("modified", encoding="utf-8")

    assert anchor_cache.version_fingerprint(first) != first_before
    assert anchor_cache.version_fingerprint(second) == second_before


def test_selected_version_fingerprints_ignore_unrelated_version(tmp_path: Path) -> None:
    config, context = fingerprint_context(tmp_path)
    selected = make_version(tmp_path, "20260101")
    unrelated = make_version(tmp_path, "20260102")
    context = replace(context, versions=[selected, unrelated])

    before = anchor_cache.current_version_fingerprints(context.versions, {selected.stamp})
    unrelated.base_events_path.write_text("modified", encoding="utf-8")

    assert anchor_cache.current_version_fingerprints(context.versions, {selected.stamp}) == before


def test_reusable_row_rejects_modified_selected_version(tmp_path: Path) -> None:
    config, context = fingerprint_context(tmp_path)
    version = make_version(tmp_path)
    target = "2026002"
    context = replace(context, versions=[version])
    options = anchor_cache.ReuseOptions(
        report_basename=pipeline.REPORT_BASENAME,
        variants=pipeline.VARIANTS,
        pipeline_fingerprint="pipeline",
    )
    row = {
        "target": target,
        "requested_lag": 1,
        "variant": "direct_source",
        "base_stamp": version.stamp,
        "base_cutoff": version.cutoff,
    }
    payload = {
        "component": pipeline.REPORT_BASENAME,
        "architecture": {"variants": list(pipeline.VARIANTS)},
        "data_scope": {
            "cache_schema": anchor_cache.CACHE_SCHEMA,
            "pipeline_fingerprint": "pipeline",
            "lag_periods": [1],
            "max_pairs_per_period": config.max_pairs_per_period,
            "version_fingerprints": {version.stamp: anchor_cache.version_fingerprint(version)},
            "target_history_fingerprints": anchor_cache.target_history_fingerprints([], [target]),
        },
        "rows": [row],
    }
    state = anchor_cache.build_reuse_state(config, context, [target], payload, mode=anchor_cache.CACHE_SCHEMA, options=options)
    assert anchor_cache.reusable_row(row, config=config, context=context, state=state) is not None

    version.residual_memory_path.write_text("modified", encoding="utf-8")
    changed_state = anchor_cache.build_reuse_state(
        config,
        context,
        [target],
        payload,
        mode=anchor_cache.CACHE_SCHEMA,
        options=options,
    )
    assert anchor_cache.reusable_row(row, config=config, context=context, state=changed_state) is None


def test_reusable_row_rejects_modified_target_history(tmp_path: Path) -> None:
    config, context = fingerprint_context(tmp_path)
    version = make_version(tmp_path)
    target = "2026002"
    original_history = [{"period": target, "numbers": [1, 2]}]
    corrected_history = [{"period": target, "numbers": [1, 9]}]
    context = replace(context, versions=[version], history=corrected_history)
    row = {
        "target": target,
        "requested_lag": 1,
        "variant": "direct_source",
        "base_stamp": version.stamp,
        "base_cutoff": version.cutoff,
    }
    payload = {
        "data_scope": {
            "version_fingerprints": {version.stamp: anchor_cache.version_fingerprint(version)},
            "target_history_fingerprints": anchor_cache.target_history_fingerprints(original_history, [target]),
        },
    }
    options = anchor_cache.ReuseOptions(
        report_basename=pipeline.REPORT_BASENAME,
        variants=pipeline.VARIANTS,
        pipeline_fingerprint="pipeline",
    )
    state = anchor_cache.build_reuse_state(
        config,
        context,
        [target],
        payload,
        mode=anchor_cache.CACHE_SCHEMA,
        options=options,
    )

    assert anchor_cache.reusable_row(row, config=config, context=context, state=state) is None


def test_numbered_cache_schema_is_incompatible(tmp_path: Path) -> None:
    config, context = fingerprint_context(tmp_path)
    version = make_version(tmp_path)
    context = replace(context, versions=[version])
    options = anchor_cache.ReuseOptions(
        report_basename=pipeline.REPORT_BASENAME,
        variants=pipeline.VARIANTS,
        pipeline_fingerprint="pipeline",
    )
    payload = {
        "component": pipeline.REPORT_BASENAME,
        "architecture": {"variants": list(pipeline.VARIANTS)},
        "data_scope": {
            "cache_schema": "numbered-cache-v3",
            "pipeline_fingerprint": "pipeline",
            "lag_periods": [1],
            "max_pairs_per_period": config.max_pairs_per_period,
        },
    }

    assert anchor_cache.reusable_payload_mode(config, context, payload, options=options) is None
