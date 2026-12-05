from __future__ import annotations

from types import MappingProxyType

import pytest

from co_data_mingpan.stage_aliases import STAGE_ALIASES


def test_stage_aliases_are_complete_and_read_only() -> None:
    assert STAGE_ALIASES == {
        "stage52": "live_gbm_forecast",
        "stage191": "source_anchor_pipeline",
        "stage192": "focused_anchor_model",
        "stage193": "shadow_evidence",
        "stage35": "residual_augmenter",
        "stage22b": "xuan5_policy_rows",
    }
    assert isinstance(STAGE_ALIASES, MappingProxyType)
    with pytest.raises(TypeError):
        STAGE_ALIASES["stage52"] = "changed"  # type: ignore[index]
