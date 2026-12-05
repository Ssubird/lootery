"""Unified LotteryGPT: MLA prefix + GPT decoder + multi-step set heads.

This module fixes the historical gap where ``MLALiteHistoryCompressor`` lived
inside ``latent_history`` and was never combined with ``LotteryGPT``. The
unified model wires both into one ``nn.Module`` and adds K multi-step set
heads on top of the decoder's last hidden state, so the training target can
be the no-order BCE objective (one head per future period) instead of being
dominated by next-token CE.

Loss helpers stay as pure functions to keep optimisers, mixed-precision and
gradient-clipping decisions in the caller's hands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from co_data_mingpan.constants import KENO8_MAX_NUMBER
from co_data_mingpan.models.latent_history import MLALiteHistoryCompressor, MLALiteMTPConfig
from co_data_mingpan.models.lottery_gpt_model import LotteryGPT
from co_data_mingpan.models.lottery_gpt_tokens import LotteryGPTConfig
from co_data_mingpan.models.torch_runtime import require_torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


@dataclass(frozen=True)
class UnifiedConfig:
    mla: MLALiteMTPConfig
    gpt: LotteryGPTConfig
    mtp_steps: int = 3

    def __post_init__(self) -> None:
        if self.mtp_steps <= 0:
            raise ValueError("mtp_steps must be positive")
        if int(self.gpt.feature_dim) <= 0:
            raise ValueError(
                "UnifiedConfig.gpt.feature_dim must be > 0 so the MLA summary can be injected; "
                "set LotteryGPTConfig(feature_dim=...) to a positive value (e.g. mla.d_model)."
            )


@dataclass(frozen=True)
class UnifiedOutput:
    token_logits: "torch.Tensor"
    set_logits: "torch.Tensor"
    hidden: "torch.Tensor"


def build_lottery_gpt_unified(config: UnifiedConfig):
    """Factory keeps the torch import lazy so unit tests can skip cleanly."""

    torch, nn, _, _ = require_torch()

    class LotteryGPTUnified(nn.Module):
        def __init__(self, cfg: UnifiedConfig) -> None:
            super().__init__()
            self.config = cfg
            self.history_compressor = MLALiteHistoryCompressor(cfg.mla)
            self.compress_to_gpt = nn.Linear(cfg.mla.d_model, int(cfg.gpt.feature_dim))
            self.decoder = LotteryGPT(cfg.gpt)
            self.set_heads = nn.ModuleList(
                [nn.Linear(cfg.gpt.d_model, KENO8_MAX_NUMBER) for _ in range(cfg.mtp_steps)]
            )

        def forward(
            self,
            prompt_ids: "torch.Tensor",
            history_context: "torch.Tensor",
            prompt_lengths: "torch.Tensor",
            *,
            draw_patch_features: "torch.Tensor | None" = None,
        ) -> UnifiedOutput:
            summary = self._latent_summary(history_context)
            feature_vectors = self.compress_to_gpt(summary)
            token_logits, hidden = self.decoder(
                prompt_ids,
                feature_vectors=feature_vectors,
                draw_patch_features=draw_patch_features,
                return_hidden=True,
            )
            set_logits = self._stacked_set_logits(hidden, prompt_lengths)
            return UnifiedOutput(token_logits=token_logits, set_logits=set_logits, hidden=hidden)

        def _latent_summary(self, history_context: "torch.Tensor") -> "torch.Tensor":
            latents = self.history_compressor(history_context)
            return latents.mean(dim=1)

        def _stacked_set_logits(self, hidden: "torch.Tensor", prompt_lengths: "torch.Tensor") -> "torch.Tensor":
            batch_ids = torch.arange(hidden.shape[0], device=hidden.device)
            positions = prompt_lengths.to(hidden.device).long().clamp(min=1, max=hidden.shape[1]) - 1
            state = hidden[batch_ids, positions]
            return torch.stack([head(state) for head in self.set_heads], dim=1)

    return LotteryGPTUnified(config)


@dataclass(frozen=True)
class UnifiedLossWeights:
    set_loss: float = 1.0
    smoothness: float = 0.1
    ce_aux: float = 0.2


def unified_loss(
    output: UnifiedOutput,
    *,
    set_targets: "torch.Tensor",
    token_targets: "torch.Tensor | None" = None,
    weights: UnifiedLossWeights = UnifiedLossWeights(),
    set_pos_weight: float = 3.0,
) -> "torch.Tensor":
    """Compose set BCE + smoothness + optional token CE into a scalar loss.

    set_targets: ``(batch, mtp_steps, 80)`` binary targets.
    token_targets: ``(batch, seq_len)`` next-token IDs (``-100`` ignored). If
    ``weights.ce_aux`` is 0 the CE term is skipped, so callers can train pure
    set objectives without supplying token labels.
    """

    torch, _, _, _ = require_torch()
    if set_targets.shape != output.set_logits.shape:
        raise ValueError(
            f"set_targets shape {tuple(set_targets.shape)} != set_logits {tuple(output.set_logits.shape)}"
        )
    bce = _set_bce_loss(output.set_logits, set_targets, set_pos_weight)
    smooth = _smoothness_term(output.set_logits)
    ce = _ce_term(output.token_logits, token_targets) if weights.ce_aux > 0 else torch.zeros((), device=bce.device)
    return weights.set_loss * bce + weights.smoothness * smooth + weights.ce_aux * ce


def _set_bce_loss(set_logits: "torch.Tensor", set_targets: "torch.Tensor", pos_weight: float) -> "torch.Tensor":
    torch, _, _, _ = require_torch()
    pos = torch.full((set_logits.shape[-1],), float(pos_weight), device=set_logits.device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos)
    return loss_fn(set_logits, set_targets)


def _smoothness_term(set_logits: "torch.Tensor") -> "torch.Tensor":
    torch, _, _, _ = require_torch()
    if set_logits.shape[1] < 2:
        return torch.zeros((), device=set_logits.device)
    diff = set_logits[:, 1:] - set_logits[:, :-1]
    return diff.pow(2).mean()


def _ce_term(token_logits: "torch.Tensor", token_targets: "torch.Tensor | None") -> "torch.Tensor":
    torch, _, _, _ = require_torch()
    if token_targets is None:
        return torch.zeros((), device=token_logits.device)
    flat_logits = token_logits.reshape(-1, token_logits.shape[-1])
    flat_targets = token_targets.reshape(-1)
    return torch.nn.functional.cross_entropy(flat_logits, flat_targets, ignore_index=-100)
