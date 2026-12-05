"""Read-only vocabulary translating legacy stage identifiers to domain roles."""

from types import MappingProxyType
from typing import Final, Mapping

STAGE_ALIASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "stage52": "live_gbm_forecast",
        "stage191": "source_anchor_pipeline",
        "stage192": "focused_anchor_model",
        "stage193": "shadow_evidence",
        "stage35": "residual_augmenter",
        "stage22b": "xuan5_policy_rows",
    }
)
