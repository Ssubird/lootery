from co_data_mingpan.experiments.anchor_selection_memory import MemoryConfig, memory_scores, repeat_rate
from co_data_mingpan.anchor_pipeline.anchor_features import AnchorRow, number_range
from co_data_mingpan.anchor_pipeline.focused_anchor_model import FOCUSED_FEATURE_KEYS


def _row() -> AnchorRow:
    features = {number: {key: 0.0 for key in FOCUSED_FEATURE_KEYS} for number in number_range()}
    features[10]["fusion_pick_exact"] = 1.0
    features[20]["fusion_pick_exact"] = 0.9
    return AnchorRow("p", "", "unit", features, {}, {}, None)


def test_memory_penalizes_repeated_anchor() -> None:
    scores = memory_scores(_row(), [(10, 30), (10, 40)], MemoryConfig(window=4, penalty=0.3))
    assert scores[10] < 1.0
    assert scores[20] > 0.0


def test_repeat_rate_counts_adjacent_overlap() -> None:
    rows = [
        {"anchors": [1, 10]},
        {"anchors": [10, 20]},
        {"anchors": [30, 40]},
    ]
    assert repeat_rate(rows) == 0.5
