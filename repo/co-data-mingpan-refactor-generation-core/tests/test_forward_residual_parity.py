"""Train/serve parity for the residual-memory slots consumed by the verifier.

The verifier reads slot 0 as ``protected_augmented`` (candidate layer + aug
overlap features), slot 1 as ``residual_tail_only`` (source-gate candidate
layer) and slot 2 as ``underpredicted_pool``. The open period must therefore be
served the producer's own ``current_rankings``, which share that generator, and
never a substitute assembled from unrelated daily lines.
"""

from __future__ import annotations

from typing import Any

import pytest

from co_data_mingpan.domain.forward import current_residual_rankings
from co_data_mingpan.predict.pairwise_ticket_verifier import residual_memory_features

SLOT_SIZE = 20
TARGET = "2026220"
SETTLED = ("2026218", "2026219")


def memory(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "source_names": ["protected_augmented", "residual_tail_only", "underpredicted_pool"],
        "historical_rankings_by_period": {
            period: [
                list(range(1, SLOT_SIZE + 1)),
                list(range(11, SLOT_SIZE + 11)),
                list(range(21, SLOT_SIZE + 21)),
            ]
            for period in SETTLED
        },
        "current_rankings": [
            list(range(3, SLOT_SIZE + 3)),
            list(range(13, SLOT_SIZE + 13)),
            list(range(23, SLOT_SIZE + 23)),
        ],
    }
    payload.update(overrides)
    return payload


def actual_by_period() -> dict[str, set[int]]:
    return {period: {1, 2, 3} for period in SETTLED}


def test_serves_producer_current_rankings_with_training_slot_shape() -> None:
    slots = current_residual_rankings(memory(), TARGET, actual_by_period())

    assert [len(slot) for slot in slots] == [SLOT_SIZE, SLOT_SIZE, SLOT_SIZE]
    assert slots[0][0] == 3
    assert slots[1][0] == 13
    assert slots[2][0] == 23


def test_underpredicted_overlap_stays_discriminative_for_the_open_period() -> None:
    """A full-universe slot 2 would make this feature identically 5 for any ticket."""
    slots = current_residual_rankings(memory(), TARGET, actual_by_period())

    inside = residual_memory_features((23, 24, 25, 26, 27), slots)
    outside = residual_memory_features((1, 2, 60, 70, 80), slots)

    assert inside["residual_underpredicted_overlap"] == 5.0
    assert outside["residual_underpredicted_overlap"] == 0.0


def test_rejects_a_slot_padded_to_the_full_number_universe() -> None:
    padded = memory()
    padded["current_rankings"][2] = list(range(1, 81))

    with pytest.raises(ValueError, match="holds 80 numbers"):
        current_residual_rankings(padded, TARGET, actual_by_period())


def test_rejects_residual_memory_trained_before_the_newest_settled_period() -> None:
    stale = memory()
    del stale["historical_rankings_by_period"]["2026219"]

    with pytest.raises(ValueError, match="trained through 2026218"):
        current_residual_rankings(stale, TARGET, actual_by_period())


def test_rejects_residual_memory_without_current_rankings() -> None:
    incomplete = memory()
    del incomplete["current_rankings"]

    with pytest.raises(TypeError, match="current_rankings"):
        current_residual_rankings(incomplete, TARGET, actual_by_period())
