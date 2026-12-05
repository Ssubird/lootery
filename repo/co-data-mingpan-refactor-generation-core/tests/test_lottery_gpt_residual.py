"""Tests for models/lottery_gpt_residual.py adapter."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # noqa: F841 - skip module if torch absent

from co_data_mingpan.models.lottery_gpt_residual import (  # noqa: E402
    ResidualAdapterConfig,
    build_training_samples,
    empty_residual_state,
    fit_residual_adapter,
    residual_adapted_ranking,
    update_residual_state,
)


def _events(seed: int = 0, count: int = 12) -> list[tuple[list[int], frozenset[int]]]:
    import random

    rng = random.Random(seed)
    rows: list[tuple[list[int], frozenset[int]]] = []
    for _ in range(count):
        ranking = list(range(1, 81))
        rng.shuffle(ranking)
        actual = frozenset(rng.sample(range(1, 81), 20))
        rows.append((ranking, actual))
    return rows


def test_build_training_samples_walk_forward_zero_for_first_event() -> None:
    samples = build_training_samples(_events(count=3), config=ResidualAdapterConfig())
    assert len(samples) == 3
    assert all(value == 0.0 for value in samples[0].under)
    assert all(value == 0.0 for value in samples[0].over)
    assert all(value == 0.0 for value in samples[0].hit)
    assert any(value > 0.0 for value in samples[1].under + samples[1].over + samples[1].hit)


def test_fit_residual_adapter_reduces_loss() -> None:
    fit_short = fit_residual_adapter(_events(), epochs=2, learning_rate=0.05, seed=0)
    fit_long = fit_residual_adapter(_events(), epochs=120, learning_rate=0.05, seed=0)
    assert fit_long.final_loss < fit_short.final_loss


def test_fit_residual_adapter_returns_config_compatible_with_pure_path() -> None:
    events = _events(count=8)
    fit = fit_residual_adapter(events, epochs=20, learning_rate=0.05, seed=0)
    state = empty_residual_state()
    for ranking, actual in events:
        state = update_residual_state(ranking, actual, state, fit.config)
    ranking = residual_adapted_ranking(events[-1][0], state, fit.config)
    assert sorted(ranking) == list(range(1, 81))


def test_fit_residual_adapter_rejects_short_inputs() -> None:
    with pytest.raises(ValueError):
        fit_residual_adapter([], epochs=5, learning_rate=0.05)
