"""Tests for models/expert_head_fusion.py."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from co_data_mingpan.models.expert_head_fusion import (  # noqa: E402
    ExpertHeadFusionConfig,
    build_expert_head_fusion,
)


def test_expert_head_fusion_forward_shapes() -> None:
    config = ExpertHeadFusionConfig(d_model=8, expert_count=4)
    fusion = build_expert_head_fusion(config)
    batch = torch.randn(3, 8)
    fused, weights, expert_logits = fusion(batch)
    assert fused.shape == (3, 80)
    assert weights.shape == (3, 4)
    assert expert_logits.shape == (3, 4, 80)


def test_expert_head_fusion_weights_sum_to_one() -> None:
    fusion = build_expert_head_fusion(ExpertHeadFusionConfig(d_model=4, expert_count=3, temperature=0.5))
    batch = torch.randn(5, 4)
    _, weights, _ = fusion(batch)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_expert_head_fusion_temperature_smoothes_routing() -> None:
    torch.manual_seed(0)
    cold = build_expert_head_fusion(ExpertHeadFusionConfig(d_model=4, expert_count=3, temperature=0.1))
    hot = build_expert_head_fusion(ExpertHeadFusionConfig(d_model=4, expert_count=3, temperature=5.0))
    hot.gate.load_state_dict(cold.gate.state_dict())
    batch = torch.randn(8, 4)
    _, weights_cold, _ = cold(batch)
    _, weights_hot, _ = hot(batch)
    cold_entropy = -(weights_cold * torch.log(weights_cold + 1e-9)).sum(dim=-1).mean()
    hot_entropy = -(weights_hot * torch.log(weights_hot + 1e-9)).sum(dim=-1).mean()
    assert hot_entropy > cold_entropy


def test_expert_head_fusion_load_balance_loss_minimised_at_uniform() -> None:
    fusion = build_expert_head_fusion(ExpertHeadFusionConfig(d_model=4, expert_count=4))
    uniform = torch.full((6, 4), 0.25)
    loss = fusion.load_balance_loss(uniform)
    assert loss.item() == pytest.approx(1.0, abs=1e-5)


def test_expert_head_fusion_load_balance_loss_grows_under_routing_collapse() -> None:
    fusion = build_expert_head_fusion(ExpertHeadFusionConfig(d_model=4, expert_count=4))
    collapsed = torch.tensor([[0.97, 0.01, 0.01, 0.01]] * 6)
    loss = fusion.load_balance_loss(collapsed)
    assert loss.item() > 3.0


def test_expert_head_fusion_rejects_wrong_input_shape() -> None:
    fusion = build_expert_head_fusion(ExpertHeadFusionConfig(d_model=8, expert_count=2))
    with pytest.raises(ValueError):
        fusion(torch.randn(3, 7))


def test_expert_head_fusion_config_validation() -> None:
    with pytest.raises(ValueError):
        ExpertHeadFusionConfig(d_model=0, expert_count=1)
    with pytest.raises(ValueError):
        ExpertHeadFusionConfig(d_model=4, expert_count=0)
    with pytest.raises(ValueError):
        ExpertHeadFusionConfig(d_model=4, expert_count=1, temperature=0)
