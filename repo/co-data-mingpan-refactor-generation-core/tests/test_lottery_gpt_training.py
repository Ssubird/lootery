"""Tiny training smoke for lottery_gpt_training.train_lottery_gpt."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from co_data_mingpan.models.lottery_gpt import LotteryGPTConfig, build_gpt_dataset  # noqa: E402
from co_data_mingpan.models.lottery_gpt_training import (  # noqa: E402
    split_train_size,
    train_lottery_gpt,
)


def _tiny_rows(period_count: int) -> list[dict]:
    return [
        {"period": str(index + 1), "numbers": list(range((index % 60) + 1, (index % 60) + 21))}
        for index in range(period_count)
    ]


def test_split_train_size_keeps_validation_slot() -> None:
    assert split_train_size(10, 0.2) == 8
    assert split_train_size(2, 0.5) == 1


def test_split_train_size_rejects_too_few_samples() -> None:
    with pytest.raises(ValueError):
        split_train_size(1, 0.2)


def test_train_lottery_gpt_returns_history_and_checkpoint_state(tmp_path) -> None:
    rows = _tiny_rows(20)
    cfg = LotteryGPTConfig(
        context_draws=2,
        block_size=120,
        target_size=20,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        batch_size=2,
        epochs=1,
        use_amp=False,
        early_stopping_patience=0,
        seed=0,
    )
    dataset = build_gpt_dataset(rows, cfg)
    model, history = train_lottery_gpt(dataset, cfg, validation_fraction=0.2, device="cpu")
    assert history["device"] == "cpu"
    assert history["train_size"] >= 1
    assert "best_val_loss" in history
    assert len(history["train_loss"]) == 1
    assert history["set_head_trained"] is True


def test_set_loss_weight_defaults_on() -> None:
    """The set head is the only branch producing per-number probabilities.

    With weight 0 it receives no gradient and stays at its xavier initialisation,
    so the model would rank numbers by noise while generation reads those logits.
    """
    assert LotteryGPTConfig().set_loss_weight > 0.0


def test_training_refuses_an_untrained_set_head() -> None:
    rows = _tiny_rows(20)
    cfg = LotteryGPTConfig(
        context_draws=2,
        block_size=120,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        batch_size=2,
        epochs=1,
        use_amp=False,
        early_stopping_patience=0,
        seed=0,
        set_loss_weight=0.0,
        contrastive_loss_weight=0.0,
    )
    dataset = build_gpt_dataset(rows, cfg)
    with pytest.raises(ValueError, match="set head"):
        train_lottery_gpt(dataset, cfg, validation_fraction=0.2, device="cpu")
