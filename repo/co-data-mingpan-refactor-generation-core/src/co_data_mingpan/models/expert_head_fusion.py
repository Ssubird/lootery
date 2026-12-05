"""Head-level expert fusion for LotteryGPT output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.models.torch_runtime import require_torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

NUMBER_COUNT = len(KENO8_NUMBERS)


@dataclass(frozen=True)
class ExpertHeadFusionConfig:
    """Configuration for ``ExpertHeadFusion``.

    expert_count corresponds to the number of named experts the fusion head
    learns to weight. ``temperature`` smoothes the gate distribution; values >1
    produce flatter weights, values <1 sharpen routing to a single expert.
    """

    d_model: int
    expert_count: int
    output_dim: int = NUMBER_COUNT
    temperature: float = 1.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.expert_count <= 0:
            raise ValueError("expert_count must be positive")
        if self.output_dim <= 0:
            raise ValueError("output_dim must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")


def build_expert_head_fusion(config: ExpertHeadFusionConfig):
    """Create the ``ExpertHeadFusion`` ``nn.Module``.

    Defining the class inside a factory keeps the torch import lazy: callers
    that never construct the head do not need torch installed.
    """

    torch, nn, _, _ = require_torch()

    class ExpertHeadFusion(nn.Module):
        def __init__(self, cfg: ExpertHeadFusionConfig) -> None:
            super().__init__()
            self.config = cfg
            self.gate = nn.Linear(cfg.d_model, cfg.expert_count, bias=cfg.bias)
            self.experts = nn.ModuleList(
                [nn.Linear(cfg.d_model, cfg.output_dim, bias=cfg.bias) for _ in range(cfg.expert_count)]
            )

        def forward(self, h_pooled: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            if h_pooled.dim() != 2 or h_pooled.size(-1) != self.config.d_model:
                raise ValueError(
                    f"expected (batch, {self.config.d_model}) pooled tensor, got shape {tuple(h_pooled.shape)}"
                )
            gate_logits = self.gate(h_pooled) / self.config.temperature
            weights = torch.softmax(gate_logits, dim=-1)
            expert_logits = torch.stack([expert(h_pooled) for expert in self.experts], dim=1)
            fused = (expert_logits * weights.unsqueeze(-1)).sum(dim=1)
            return fused, weights, expert_logits

        def load_balance_loss(self, weights: "torch.Tensor") -> "torch.Tensor":
            """Load-balance auxiliary loss (Switch Transformer style).

            Returns ``expert_count * sum(mean_routing * mean_assignment)`` which
            equals 1 when the gate spreads probability mass evenly across
            experts and grows as routing concentrates on a few of them. Use a
            small coefficient (e.g. 0.01) on top of the main loss.
            """

            if weights.dim() != 2 or weights.size(-1) != self.config.expert_count:
                raise ValueError("weights must have shape (batch, expert_count)")
            mean_routing = weights.mean(dim=0)
            assignments = nn.functional.one_hot(
                weights.argmax(dim=-1),
                num_classes=self.config.expert_count,
            ).float()
            mean_assignment = assignments.mean(dim=0)
            return float(self.config.expert_count) * (mean_routing * mean_assignment).sum()

    return ExpertHeadFusion(config)
