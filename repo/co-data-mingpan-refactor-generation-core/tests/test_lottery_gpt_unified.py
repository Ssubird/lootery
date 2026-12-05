"""Tests for models/lottery_gpt_unified.py."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from co_data_mingpan.models.latent_history import MLALiteMTPConfig  # noqa: E402
from co_data_mingpan.models.lottery_gpt_tokens import LotteryGPTConfig, VOCAB_SIZE  # noqa: E402
from co_data_mingpan.models.lottery_gpt_unified import (  # noqa: E402
    UnifiedConfig,
    UnifiedLossWeights,
    build_lottery_gpt_unified,
    unified_loss,
)


def _config(*, mtp_steps: int = 3) -> UnifiedConfig:
    mla = MLALiteMTPConfig(
        number_count=80,
        context_window=8,
        latent_slots=4,
        mtp_steps=mtp_steps,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        batch_size=2,
        epochs=1,
        use_amp=False,
        early_stopping_patience=0,
        seed=0,
    )
    gpt = LotteryGPTConfig(
        vocab_size=VOCAB_SIZE,
        block_size=64,
        context_draws=2,
        target_size=20,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        feature_dim=16,
        batch_size=2,
        epochs=1,
        use_amp=False,
        early_stopping_patience=0,
        seed=0,
    )
    return UnifiedConfig(mla=mla, gpt=gpt, mtp_steps=mtp_steps)


def _inputs(batch: int = 2, *, seq_len: int = 32, context_window: int = 8):
    torch.manual_seed(0)
    prompt_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    history_context = torch.zeros(batch, context_window, 80)
    history_context[:, :, : 20] = 1.0
    prompt_lengths = torch.tensor([seq_len, seq_len])
    return prompt_ids, history_context, prompt_lengths


def test_unified_forward_shapes() -> None:
    cfg = _config()
    model = build_lottery_gpt_unified(cfg)
    prompt_ids, history_context, prompt_lengths = _inputs()
    output = model(prompt_ids, history_context, prompt_lengths)
    assert output.token_logits.shape == (2, 32, VOCAB_SIZE)
    assert output.set_logits.shape == (2, 3, 80)
    assert output.hidden.shape == (2, 32, 16)


def test_unified_loss_runs_backward() -> None:
    cfg = _config()
    model = build_lottery_gpt_unified(cfg)
    prompt_ids, history_context, prompt_lengths = _inputs()
    output = model(prompt_ids, history_context, prompt_lengths)
    set_targets = torch.zeros(2, 3, 80)
    set_targets[:, :, :20] = 1.0
    token_targets = prompt_ids.clone()
    loss = unified_loss(output, set_targets=set_targets, token_targets=token_targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(param.grad is not None for param in model.parameters())


def test_unified_loss_skips_ce_when_weight_zero() -> None:
    cfg = _config()
    model = build_lottery_gpt_unified(cfg)
    prompt_ids, history_context, prompt_lengths = _inputs()
    output = model(prompt_ids, history_context, prompt_lengths)
    set_targets = torch.zeros(2, 3, 80)
    set_targets[:, :, :20] = 1.0
    weights = UnifiedLossWeights(set_loss=1.0, smoothness=0.0, ce_aux=0.0)
    loss = unified_loss(output, set_targets=set_targets, weights=weights)
    assert torch.isfinite(loss)


def test_unified_config_rejects_zero_feature_dim() -> None:
    mla = MLALiteMTPConfig(number_count=80, context_window=4, latent_slots=2, d_model=8, n_layers=1)
    gpt = LotteryGPTConfig(feature_dim=0)
    with pytest.raises(ValueError):
        UnifiedConfig(mla=mla, gpt=gpt, mtp_steps=2)


def test_unified_config_rejects_zero_steps() -> None:
    mla = MLALiteMTPConfig(number_count=80, context_window=4, latent_slots=2, d_model=8, n_layers=1)
    gpt = LotteryGPTConfig(feature_dim=8)
    with pytest.raises(ValueError):
        UnifiedConfig(mla=mla, gpt=gpt, mtp_steps=0)
