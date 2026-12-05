"""MLA-inspired latent-history MTP model for Keno8.

This is not a literal DeepSeek MLA implementation.  DeepSeek MLA compresses KV
cache for long-context language-model inference.  Keno8 has a different shape:
short sequences of draw sets.  The useful transferable idea is to compress a
long historical window into a small learned latent memory before prediction.

Input shape:  batch x context_window x 80 multi-hot draws
Latent state: batch x latent_slots x d_model
Output shape: batch x mtp_steps x 80 logits
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.dataset import KenoArrayDataset
from co_data_mingpan.models.tokenizer import DEFAULT_TOKENIZER
from co_data_mingpan.models.torch_runtime import (
    autocast as torch_autocast,
    default_device,
    grad_scaler,
    load_checkpoint_payload,
    require_torch,
    save_checkpoint_payload,
)


@dataclass(frozen=True)
class MLALiteMTPConfig:
    number_count: int = KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1
    context_window: int = 64
    mtp_steps: int = 3
    d_model: int = 128
    latent_slots: int = 8
    n_heads: int = 4
    n_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.10
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    positive_class_weight: float = 3.0
    grad_accumulation_steps: int = 1
    use_amp: bool = True
    early_stopping_patience: int = 8
    seed: int = 20260513

    @property
    def compression_ratio(self) -> float:
        return float(self.context_window) / max(1, float(self.latent_slots))


def profile_3060ti_config(
    *,
    context_window: int = 64,
    mtp_steps: int = 3,
    epochs: int = 30,
    profile: str = "balanced",
) -> MLALiteMTPConfig:
    """Return safe presets for an RTX 3060 Ti class 8GB GPU.

    The project data is small, so these defaults are intentionally conservative.
    Use ``large`` only after the walk-forward scripts show stable validation.
    """
    profile = profile.lower().strip()
    if profile == "tiny":
        return MLALiteMTPConfig(
            context_window=context_window,
            mtp_steps=mtp_steps,
            epochs=epochs,
            d_model=96,
            latent_slots=fit_latent_slots(context_window, 6),
            n_layers=2,
            n_heads=4,
            dim_feedforward=192,
            batch_size=32,
            grad_accumulation_steps=1,
            dropout=0.12,
        )
    if profile == "large":
        return MLALiteMTPConfig(
            context_window=context_window,
            mtp_steps=mtp_steps,
            epochs=epochs,
            d_model=192,
            latent_slots=fit_latent_slots(context_window, 10),
            n_layers=4,
            n_heads=6,
            dim_feedforward=384,
            batch_size=24,
            grad_accumulation_steps=2,
            dropout=0.12,
        )
    if profile != "balanced":
        raise ValueError("profile must be one of: tiny, balanced, large")
    return MLALiteMTPConfig(
        context_window=context_window,
        mtp_steps=mtp_steps,
        epochs=epochs,
        d_model=128,
        latent_slots=fit_latent_slots(context_window, 8),
        n_layers=3,
        n_heads=4,
        dim_feedforward=256,
        batch_size=32,
        grad_accumulation_steps=1,
        dropout=0.10,
    )


def fit_latent_slots(context_window: int, preferred_slots: int) -> int:
    """Keep latent memory smaller than short user-provided contexts."""
    window = int(context_window)
    preferred = int(preferred_slots)
    if window <= 0:
        raise ValueError("context_window must be positive")
    if window > preferred:
        return preferred
    return max(1, min(window, (window + 1) // 2))


_torch_mod, _nn_mod, _, _ = require_torch()


class _LatentBlock(_nn_mod.Module):
    def __init__(self, config: MLALiteMTPConfig) -> None:
        super().__init__()
        nn = _nn_mod
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.dim_feedforward),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim_feedforward, config.d_model),
        )
        self.norm_cross = nn.LayerNorm(config.d_model)
        self.norm_self = nn.LayerNorm(config.d_model)
        self.norm_ffn = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, latents, history):
        cross, _ = self.cross_attn(query=latents, key=history, value=history, need_weights=False)
        latents = self.norm_cross(latents + self.dropout(cross))
        self_out, _ = self.self_attn(query=latents, key=latents, value=latents, need_weights=False)
        latents = self.norm_self(latents + self.dropout(self_out))
        latents = self.norm_ffn(latents + self.dropout(self.ffn(latents)))
        return latents


class MLALiteHistoryCompressor(_nn_mod.Module):
    """Compress ``context_window`` historical draws into a few latent slots."""

    def __init__(self, config: MLALiteMTPConfig) -> None:
        super().__init__()
        nn = _nn_mod
        self.config = config
        self.input_projection = nn.Linear(config.number_count, config.d_model)
        self.position_embedding = nn.Parameter(_torch_mod.zeros(1, config.context_window, config.d_model))
        self.latent_queries = nn.Parameter(_torch_mod.zeros(1, config.latent_slots, config.d_model))
        self.blocks = nn.ModuleList([_LatentBlock(config) for _ in range(config.n_layers)])
        self.output_norm = nn.LayerNorm(config.d_model)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn = _nn_mod
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, context):
        if context.shape[-2] != self.config.context_window:
            raise ValueError(f"expected context_window={self.config.context_window}, got {context.shape[-2]}")
        history = self.input_projection(context)
        history = history + self.position_embedding[:, : history.shape[1], :]
        batch = history.shape[0]
        latents = self.latent_queries.repeat(batch, 1, 1)
        for block in self.blocks:
            latents = block(latents, history)
        return self.output_norm(latents)


class LotteryMLALiteMTP(_nn_mod.Module):
    """Small MTP model with MLA-like compressed historical memory."""

    def __init__(self, config: MLALiteMTPConfig) -> None:
        super().__init__()
        nn = _nn_mod
        self.config = config
        self.compressor = MLALiteHistoryCompressor(config)
        self.pooled_norm = nn.LayerNorm(config.d_model)
        self.heads = nn.ModuleList([nn.Linear(config.d_model, config.number_count) for _ in range(config.mtp_steps)])
        self.uncertainty_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Linear(config.d_model // 2, 1),
        )
        for module in self.heads:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, context, *, return_latents: bool = False):
        latents = self.compressor(context)
        pooled = self.pooled_norm(latents.mean(dim=1))
        logits = _torch_mod.stack([head(pooled) for head in self.heads], dim=1)
        if return_latents:
            uncertainty = self.uncertainty_head(pooled).squeeze(-1)
            return logits, {"latents": latents, "uncertainty_logit": uncertainty}
        return logits


def mtp_set_loss(logits, targets, positive_class_weight: float = 3.0, smoothness_weight: float = 0.03):
    torch = _torch_mod
    if targets.ndim == 2:
        targets = targets.unsqueeze(1).repeat(1, logits.shape[1], 1)
    if targets.shape != logits.shape:
        raise ValueError(f"targets/logits shape mismatch: {targets.shape} vs {logits.shape}")
    pos_weight = torch.full((logits.shape[-1],), float(positive_class_weight), device=logits.device)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
    # MTP heads should not diverge wildly on a random process.  This is a small
    # stabilizer, not a prediction claim.
    if logits.shape[1] > 1 and smoothness_weight > 0:
        probabilities = torch.sigmoid(logits)
        smooth = torch.mean(torch.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]))
        return bce + float(smoothness_weight) * smooth
    return bce


def _split_dataset(dataset: KenoArrayDataset, validation_fraction: float):
    n = len(dataset)
    if n < 2:
        raise ValueError("need at least two samples to train/validate")
    val_size = max(1, int(round(n * validation_fraction))) if n >= 5 else 1
    train_size = max(1, n - val_size)
    return train_size


def train_mla_mtp_model(
    dataset: KenoArrayDataset,
    config: MLALiteMTPConfig | None = None,
    validation_fraction: float = 0.2,
    device: str | None = None,
) -> tuple[LotteryMLALiteMTP, dict[str, Any]]:
    """Train MLALite-MTP and return the model plus JSON-safe history."""
    torch, nn, DataLoader, TensorDataset = require_torch()
    cfg = config or MLALiteMTPConfig(context_window=dataset.contexts.shape[1], mtp_steps=dataset.future_targets.shape[1])
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    try:
        torch.set_num_threads(max(1, min(int(torch.get_num_threads()), 4)))
    except Exception:
        pass

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = LotteryMLALiteMTP(cfg).to(resolved_device)
    train_size = _split_dataset(dataset, validation_fraction)
    train_x = torch.from_numpy(dataset.contexts[:train_size])
    train_y = torch.from_numpy(dataset.future_targets[:train_size])
    val_x = torch.from_numpy(dataset.contexts[train_size:])
    val_y = torch.from_numpy(dataset.future_targets[train_size:])
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    amp_enabled = bool(cfg.use_amp and str(resolved_device).startswith("cuda"))
    scaler = grad_scaler(torch, amp_enabled=amp_enabled)

    def autocast_context():
        return torch_autocast(torch, amp_enabled=amp_enabled)

    history: dict[str, Any] = {
        "model": "LotteryMLA-Lite-MTP-v1",
        "train_loss": [],
        "val_loss": [],
        "device": str(resolved_device),
        "train_size": int(train_size),
        "val_size": int(len(val_x)),
        "compression_ratio": round(cfg.compression_ratio, 3),
        "amp": amp_enabled,
    }
    best_state: dict[str, Any] | None = None
    best_val = float("inf")
    stale = 0

    for epoch in range(cfg.epochs):
        model.train()
        train_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        for step, (batch_x, batch_y) in enumerate(train_loader, start=1):
            batch_x = batch_x.to(resolved_device)
            batch_y = batch_y.to(resolved_device)
            with autocast_context():
                loss = mtp_set_loss(model(batch_x), batch_y, cfg.positive_class_weight)
                loss = loss / max(1, cfg.grad_accumulation_steps)
            scaler.scale(loss).backward()
            if step % max(1, cfg.grad_accumulation_steps) == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_losses.append(float(loss.detach().cpu()) * max(1, cfg.grad_accumulation_steps))

        model.eval()
        with torch.no_grad():
            if len(val_x):
                with autocast_context():
                    val_loss_tensor = mtp_set_loss(model(val_x.to(resolved_device)), val_y.to(resolved_device), cfg.positive_class_weight)
                val_loss = float(val_loss_tensor.detach().cpu())
            else:
                val_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        train_loss = float(np.mean(train_losses)) if train_losses else val_loss
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["epochs_ran"] = epoch + 1

        if val_loss <= best_val:
            best_val = val_loss
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if cfg.early_stopping_patience > 0 and stale >= cfg.early_stopping_patience:
                history["early_stopped"] = True
                break

    if best_state:
        model.load_state_dict(best_state)
    history["best_val_loss"] = round(float(best_val), 6)
    return model, history


def predict_probabilities(
    model: LotteryMLALiteMTP,
    context: np.ndarray,
    device: str | None = None,
    head: int = 0,
    temperature: float = 1.0,
) -> np.ndarray:
    torch, _, _, _ = require_torch()
    if context.ndim == 2:
        context = context[None, :, :]
    resolved_device = device or next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(context.astype(np.float32)).to(resolved_device)
        logits = model(tensor)[:, head, :] / max(float(temperature), 1e-6)
        probabilities = torch.sigmoid(logits).detach().cpu().numpy()[0]
    return np.clip(probabilities, 0.0, 1.0)


def inspect_latent_state(model: LotteryMLALiteMTP, context: np.ndarray, device: str | None = None) -> dict[str, Any]:
    torch, _, _, _ = require_torch()
    if context.ndim == 2:
        context = context[None, :, :]
    resolved_device = device or next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(context.astype(np.float32)).to(resolved_device)
        _logits, extra = model(tensor, return_latents=True)
        latents = extra["latents"].detach().cpu().numpy()[0]
        uncertainty = float(torch.sigmoid(extra["uncertainty_logit"]).detach().cpu().numpy()[0])
    return {
        "latent_slots": int(latents.shape[0]),
        "latent_dim": int(latents.shape[1]),
        "latent_l2_mean": round(float(np.linalg.norm(latents, axis=1).mean()), 6),
        "uncertainty_score": round(uncertainty, 6),
        "compression_ratio": round(model.config.compression_ratio, 3),
    }


def rank_from_probabilities(probabilities: Sequence[float], top_k: int = 80) -> tuple[int, ...]:
    return DEFAULT_TOKENIZER.top_numbers(probabilities, top_k=top_k)


def checkpoint_payload(model: LotteryMLALiteMTP, history: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model_name": "LotteryMLA-Lite-MTP-v1",
        "config": dict(model.config.__dict__),
        "history": dict(history),
        "state_dict": model.state_dict(),
    }


def save_checkpoint(path: Path | str, model: LotteryMLALiteMTP, history: Mapping[str, Any]) -> None:
    save_checkpoint_payload(
        path,
        schema_label="LotteryMLA-Lite-MTP-v1",
        state_dict=model.state_dict(),
        config=dict(model.config.__dict__),
        history=dict(history),
    )


def load_checkpoint(path: Path | str, map_location: str | None = None) -> tuple[LotteryMLALiteMTP, dict[str, Any]]:
    location = map_location or default_device()
    payload = load_checkpoint_payload(path, map_location=location)
    cfg = MLALiteMTPConfig(**payload["config"])
    model = LotteryMLALiteMTP(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(location)
    return model, dict(payload.get("history") or {})


def model_card(model: LotteryMLALiteMTP, history: Mapping[str, Any]) -> dict[str, Any]:
    cfg = model.config
    parameter_count = sum(int(param.numel()) for param in model.parameters())
    return {
        "model": "LotteryMLA-Lite-MTP-v1",
        "purpose": "compress historical Keno8 draw states and output multi-label next-draw probabilities",
        "config": dict(cfg.__dict__),
        "parameter_count": parameter_count,
        "compression_ratio": round(cfg.compression_ratio, 3),
        "history": dict(history),
        "notes": [
            "MLA-lite means learned latent compression of historical draw states, not a claim of deterministic lottery prediction.",
            "Use walk-forward ROI/backtest reports before using any ticket suggestions.",
        ],
    }
