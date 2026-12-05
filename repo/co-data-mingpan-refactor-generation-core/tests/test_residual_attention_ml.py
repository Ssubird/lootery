import pytest

from co_data_mingpan.config import load_config
from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.fusion.residual_attention_ml import all_numbers, build_residual_line_bundle
from co_data_mingpan.sources.codex_stage2 import CodexStage2Reports
from co_data_mingpan.sources.native import (
    MingpanHistoryIndex,
    build_current,
    build_historical,
    mingpan_scores_for_target,
    ranked_numbers,
)
from co_data_mingpan.sources.native_bundle import calibrated_bundle
from helpers import SAMPLE_CONFIG, SAMPLE_PREDICT_DATA


def test_residual_feature_matrix_shape() -> None:
    config = load_config(SAMPLE_CONFIG)
    rows = read_json(SAMPLE_PREDICT_DATA)
    codex = CodexStage2Reports(config.paths.codex_stage2_reports_dir)
    current_codex = codex.current_sources(str(rows[-1]["period"]))
    native = calibrated_bundle(
        historical=build_historical(rows, codex.historical_sources()),
        current=build_current(rows, current_codex),
    )
    bundle = build_residual_line_bundle(
        current_sources=[*native.current, *current_codex],
        historical_sources=[*native.historical, *codex.historical_sources()],
        validation_window=8,
    )
    period_count = len(set(bundle.matrix.periods))
    assert bundle.current.family == "residual_attention_ml"
    assert bundle.matrix.features.shape[0] == period_count * len(tuple(all_numbers()))
    assert bundle.matrix.labels.shape[0] == bundle.matrix.features.shape[0]
    assert bundle.matrix.features.shape[1] > 20
    assert set(bundle.matrix.labels.tolist()) == {0, 1}


def test_incremental_mingpan_index_matches_full_history_scan() -> None:
    rows = read_json(SAMPLE_PREDICT_DATA)
    index = MingpanHistoryIndex()
    history = []
    for row in rows:
        indexed = index.scores_for(row)
        scanned = mingpan_scores_for_target(row, history)
        assert indexed == pytest.approx(scanned, abs=1e-12)
        assert ranked_numbers(indexed) == ranked_numbers(scanned)
        if row.get("numbers"):
            history.append(row)
            index.add(row)
