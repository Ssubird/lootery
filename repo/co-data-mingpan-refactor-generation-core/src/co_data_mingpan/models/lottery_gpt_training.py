"""Training loop for LotteryGPT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER
from co_data_mingpan.models.lottery_gpt_model import LotteryGPT
from co_data_mingpan.models.lottery_gpt_tokens import GPTTokenDataset, LotteryGPTConfig, require_torch
from co_data_mingpan.models.torch_runtime import (
    autocast as _autocast_impl,
    grad_scaler as _scaler_impl,
)


def train_lottery_gpt(
    dataset: GPTTokenDataset,
    config: LotteryGPTConfig,
    *,
    validation_fraction: float = 0.2,
    device: str | None = None,
) -> tuple[LotteryGPT, dict[str, Any]]:
    torch, nn, DataLoader, TensorDataset = require_torch()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if float(config.set_loss_weight) <= 0.0 and float(config.contrastive_loss_weight) <= 0.0:
        raise ValueError(
            "set_loss_weight and contrastive_loss_weight are both 0, so the set head "
            "(the only branch that produces per-number probabilities read by generation) "
            "would receive no gradient and stay randomly initialised. Set "
            "set_loss_weight > 0, or remove the set head and stop reading set logits."
        )
    resolved_device = _resolve_device(torch, device)
    model = LotteryGPT(config).to(resolved_device)
    train_size = split_train_size(len(dataset), validation_fraction)
    train_loader = _build_loader(dataset, train_size, config)
    validation_batch = _validation_batch(dataset, train_size, torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    amp_enabled = bool(config.use_amp and str(resolved_device).startswith("cuda"))
    scaler = _build_scaler(torch, amp_enabled)
    history = _initial_history(
        config,
        resolved_device=resolved_device,
        requested_device=device,
        train_size=train_size,
        val_x=validation_batch["x"],
    )
    best_state: dict[str, Any] | None = None
    best_val = float("inf")
    stale = 0
    pos_weight = torch.full((KENO8_MAX_NUMBER,), float(config.set_pos_weight), device=resolved_device)
    for epoch in range(config.epochs):
        train_loss = _train_epoch(
            _TrainContext(model, train_loader, optimizer, scaler, nn, config, resolved_device, amp_enabled, pos_weight)
        )
        val_terms = _validation_terms(
            model,
            validation_batch,
            config,
            device=resolved_device,
            amp_enabled=amp_enabled,
            pos_weight=pos_weight,
        )
        val_loss = float(val_terms["loss"].detach().cpu())
        _record_epoch(history, epoch, train_loss, val_terms=val_terms, model=model, config=config)
        if val_loss <= best_val:
            stale = 0
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            continue
        stale += 1
        if config.early_stopping_patience > 0 and stale >= config.early_stopping_patience:
            history["early_stopped"] = True
            break
    if best_state:
        model.load_state_dict(best_state, strict=False)
    history["best_val_loss"] = round(best_val, 6)
    return model, history


def split_train_size(count: int, validation_fraction: float) -> int:
    if count < 2:
        raise ValueError("need at least two samples")
    val_size = max(1, int(round(count * validation_fraction))) if count >= 5 else 1
    return max(1, count - val_size)


def _resolve_device(torch, requested: str | None) -> str:
    resolved = requested or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(resolved).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch build cannot use CUDA. "
            "Install a CUDA-enabled torch build before GPU training."
        )
    return str(resolved)


def _build_scaler(torch, amp_enabled: bool):
    return _scaler_impl(torch, amp_enabled=amp_enabled)


def _autocast_context(torch, amp_enabled: bool):
    return _autocast_impl(torch, amp_enabled=amp_enabled)


def _build_loader(dataset: GPTTokenDataset, train_size: int, config: LotteryGPTConfig):
    torch, _, DataLoader, TensorDataset = require_torch()
    tensors = TensorDataset(
        torch.from_numpy(dataset.inputs[:train_size]),
        torch.from_numpy(dataset.targets[:train_size]),
        torch.from_numpy(dataset.set_targets[:train_size]),
        torch.from_numpy(dataset.feature_vectors[:train_size]),
        torch.from_numpy(dataset.number_features[:train_size]),
        torch.from_numpy(dataset.draw_patch_features[:train_size]),
        torch.tensor(dataset.prompt_lengths[:train_size], dtype=torch.long),
    )
    return DataLoader(tensors, batch_size=config.batch_size, shuffle=True)


def _validation_batch(dataset: GPTTokenDataset, train_size: int, torch) -> dict[str, Any]:
    return {
        "x": torch.from_numpy(dataset.inputs[train_size:]),
        "y": torch.from_numpy(dataset.targets[train_size:]),
        "set": torch.from_numpy(dataset.set_targets[train_size:]),
        "features": torch.from_numpy(dataset.feature_vectors[train_size:]),
        "number_features": torch.from_numpy(dataset.number_features[train_size:]),
        "draw_patches": torch.from_numpy(dataset.draw_patch_features[train_size:]),
        "prompt_lengths": torch.tensor(dataset.prompt_lengths[train_size:], dtype=torch.long),
    }


def _initial_history(
    config: LotteryGPTConfig,
    *,
    resolved_device: str,
    requested_device: str | None,
    train_size: int,
    val_x,
) -> dict[str, Any]:
    return {
        "model": "LotteryGPT-Causal-v1-set-source",
        "train_loss": [],
        "val_loss": [],
        "val_ce_loss": [],
        "val_set_loss": [],
        "val_contrastive_loss": [],
        "device": str(resolved_device),
        "requested_device": requested_device,
        "train_size": train_size,
        "val_size": int(len(val_x)),
        "amp": bool(config.use_amp and str(resolved_device).startswith("cuda")),
        "ffn_type": config.ffn_type,
        "moe_num_experts": config.moe_num_experts,
        "moe_top_k": config.moe_top_k,
        "moe_load_balance_weight": config.moe_load_balance_weight,
        "target_order": config.target_order,
        "source_top_k": config.source_top_k,
        "set_loss_weight": config.set_loss_weight,
        "set_pos_weight": config.set_pos_weight,
        "ce_loss_weight": config.ce_loss_weight,
        "set_head_trained": bool(float(config.set_loss_weight) > 0.0 or float(config.contrastive_loss_weight) > 0.0),
        "contrastive_loss_weight": config.contrastive_loss_weight,
        "contrastive_margin": config.contrastive_margin,
        "feature_dim": config.feature_dim,
        "number_feature_dim": config.number_feature_dim,
        "number_feature_weight": config.number_feature_weight,
        "draw_patch_dim": config.draw_patch_dim,
        "position_encoding": config.position_encoding,
    }


@dataclass(frozen=True)
class _TrainContext:
    model: Any
    train_loader: Any
    optimizer: Any
    scaler: Any
    nn: Any
    config: LotteryGPTConfig
    device: str
    amp_enabled: bool
    pos_weight: Any


def _train_epoch(ctx: _TrainContext) -> float:
    torch, _, _, _ = require_torch()
    ctx.model.train()
    losses: list[float] = []
    for batch in ctx.train_loader:
        batch = [item.to(ctx.device) for item in batch]
        ctx.optimizer.zero_grad(set_to_none=True)
        with _autocast_context(torch, ctx.amp_enabled):
            loss = _loss_terms(ctx.model, batch, ctx.config, pos_weight=ctx.pos_weight)["loss"]
        ctx.scaler.scale(loss).backward()
        ctx.scaler.unscale_(ctx.optimizer)
        ctx.nn.utils.clip_grad_norm_(ctx.model.parameters(), max_norm=1.0)
        ctx.scaler.step(ctx.optimizer)
        ctx.scaler.update()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def _validation_terms(
    model,
    batch,
    config,
    *,
    device: str,
    amp_enabled: bool,
    pos_weight,
) -> dict[str, Any]:
    torch, _, _, _ = require_torch()
    model.eval()
    moved = [
        batch["x"].to(device),
        batch["y"].to(device),
        batch["set"].to(device),
        batch["features"].to(device),
        batch["number_features"].to(device),
        batch["draw_patches"].to(device),
        batch["prompt_lengths"].to(device),
    ]
    with torch.no_grad():
        with _autocast_context(torch, amp_enabled):
            return _loss_terms(model, moved, config, pos_weight=pos_weight)


def _loss_terms(model, batch, config, *, pos_weight) -> dict[str, Any]:
    batch_x, batch_y, batch_set, batch_features, batch_number_features, batch_draw_patches, batch_prompt_lengths = batch
    feature_vectors = batch_features if int(config.feature_dim) > 0 else None
    number_features = batch_number_features if int(config.number_feature_dim) > 0 else None
    draw_patches = batch_draw_patches if int(config.draw_patch_dim) > 0 else None
    logits, hidden = model(batch_x, feature_vectors=feature_vectors, draw_patch_features=draw_patches, return_hidden=True)
    ce_loss = _torch_ce(logits, batch_y, config.vocab_size)
    set_logits = model.set_logits_from_hidden(hidden, batch_prompt_lengths, number_features=number_features)
    set_loss = _torch_bce(set_logits, batch_set, pos_weight)
    contrastive_loss = _contrastive_set_loss(set_logits, batch_set, config.contrastive_margin)
    loss = float(config.ce_loss_weight) * ce_loss + float(config.set_loss_weight) * set_loss
    loss = loss + float(config.contrastive_loss_weight) * contrastive_loss
    if config.ffn_type == "moe" and float(config.moe_load_balance_weight) > 0:
        loss = loss + float(config.moe_load_balance_weight) * model.auxiliary_loss()
    return {"loss": loss, "ce": ce_loss, "set": set_loss, "contrastive": contrastive_loss}


def _torch_ce(logits, target, vocab_size):
    torch, _, _, _ = require_torch()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), target.reshape(-1), ignore_index=-100)


def _torch_bce(logits, target, pos_weight):
    torch, _, _, _ = require_torch()
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def _contrastive_set_loss(logits, target, margin: float):
    torch, _, _, _ = require_torch()
    positive = target.gt(0.5)
    negative = target.le(0.5)
    if not bool(positive.any()) or not bool(negative.any()):
        raise ValueError("contrastive set loss requires both positive and negative labels")
    pos_logits = logits.masked_select(positive).view(logits.shape[0], -1)
    neg_logits = logits.masked_select(negative).view(logits.shape[0], -1)
    pairwise = neg_logits[:, :, None] - pos_logits[:, None, :] + float(margin)
    return torch.nn.functional.softplus(pairwise).mean()


def _record_epoch(history, epoch, train_loss, *, val_terms, model, config) -> None:
    history["train_loss"].append(round(float(train_loss), 6))
    history["val_loss"].append(round(float(val_terms["loss"].detach().cpu()), 6))
    history["val_ce_loss"].append(round(float(val_terms["ce"].detach().cpu()), 6))
    history["val_set_loss"].append(round(float(val_terms["set"].detach().cpu()), 6))
    history["val_contrastive_loss"].append(round(float(val_terms["contrastive"].detach().cpu()), 6))
    history["epochs_ran"] = epoch + 1
    if config.ffn_type == "moe":
        history["moe_diagnostics_last"] = model.moe_diagnostics()
