"""Small multi-token-prediction Transformer for Keno8.

This is intentionally tiny: it is a research source that outputs 80 calibrated-ish
appearance probabilities, not a claim of deterministic prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.dataset import KenoArrayDataset
from co_data_mingpan.models.tokenizer import DEFAULT_TOKENIZER
from co_data_mingpan.models.torch_runtime import configure_thread_budget, require_torch


@dataclass(frozen=True)
class LotteryMTPConfig:
    number_count: int = KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1
    context_window: int = 50
    mtp_steps: int = 2
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    positive_class_weight: float = 3.0
    seed: int = 20260513


_torch_mod, _nn_mod, _, _ = require_torch()


class LotteryMTPTransformer(_nn_mod.Module):
    def __init__(self, config: LotteryMTPConfig) -> None:
        super().__init__()
        self.config = config
        nn = _nn_mod
        self.input_projection = nn.Linear(config.number_count, config.d_model)
        self.position_embedding = nn.Parameter(_torch_mod.zeros(1, config.context_window, config.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.heads = nn.ModuleList([nn.Linear(config.d_model, config.number_count) for _ in range(config.mtp_steps)])
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn = _nn_mod
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, context):
        if context.shape[-2] != self.config.context_window:
            raise ValueError(f"expected context_window={self.config.context_window}, got {context.shape[-2]}")
        x = self.input_projection(context)
        x = x + self.position_embedding[:, : x.shape[1], :]
        encoded = self.encoder(x)
        pooled = self.norm(encoded[:, -1, :])
        logits = [head(pooled) for head in self.heads]
        return _torch_mod.stack(logits, dim=1)


def mtp_loss(logits, targets, positive_class_weight: float = 3.0):
    torch = _torch_mod
    if targets.ndim == 2:
        targets = targets.unsqueeze(1).repeat(1, logits.shape[1], 1)
    if targets.shape != logits.shape:
        raise ValueError(f"targets/logits shape mismatch: {targets.shape} vs {logits.shape}")
    pos_weight = torch.full((logits.shape[-1],), float(positive_class_weight), device=logits.device)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)


def train_mtp_model(
    dataset: KenoArrayDataset,
    config: LotteryMTPConfig | None = None,
    validation_fraction: float = 0.2,
    device: str | None = None,
) -> tuple[LotteryMTPTransformer, dict[str, Any]]:
    """Train the small MTP model and return a compact history dictionary."""
    torch, nn, DataLoader, TensorDataset = require_torch()
    cfg = config or LotteryMTPConfig(context_window=dataset.contexts.shape[1], mtp_steps=dataset.future_targets.shape[1])
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    configure_thread_budget()
    model = LotteryMTPTransformer(cfg)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(resolved_device)

    n = len(dataset)
    if n < 2:
        raise ValueError("need at least two samples to train/validate")
    val_size = max(1, int(round(n * validation_fraction))) if n >= 5 else 1
    train_size = max(1, n - val_size)
    train_x = torch.from_numpy(dataset.contexts[:train_size])
    train_y = torch.from_numpy(dataset.future_targets[:train_size])
    val_x = torch.from_numpy(dataset.contexts[train_size:])
    val_y = torch.from_numpy(dataset.future_targets[train_size:])
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history: dict[str, Any] = {"train_loss": [], "val_loss": [], "device": resolved_device, "train_size": train_size, "val_size": len(val_x)}
    best_state: dict[str, Any] | None = None
    best_val = float("inf")
    for _epoch in range(cfg.epochs):
        model.train()
        train_losses: list[float] = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(resolved_device)
            batch_y = batch_y.to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            loss = mtp_loss(model(batch_x), batch_y, cfg.positive_class_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            if len(val_x):
                val_logits = model(val_x.to(resolved_device))
                val_loss = float(mtp_loss(val_logits, val_y.to(resolved_device), cfg.positive_class_weight).cpu())
            else:
                val_loss = float(np.mean(train_losses))
        train_loss = float(np.mean(train_losses)) if train_losses else val_loss
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        if val_loss <= best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    history["best_val_loss"] = round(best_val, 6)
    return model, history


def predict_probabilities(
    model: LotteryMTPTransformer,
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
        logits = model(tensor)[:, head, :] / max(temperature, 1e-6)
        probabilities = torch.sigmoid(logits).detach().cpu().numpy()[0]
    return np.clip(probabilities, 0.0, 1.0)


def rank_from_probabilities(probabilities: Sequence[float], top_k: int = 80) -> tuple[int, ...]:
    return DEFAULT_TOKENIZER.top_numbers(probabilities, top_k=top_k)


def state_dict_payload(model: LotteryMTPTransformer, history: Mapping[str, Any]) -> dict[str, Any]:
    """Small JSON-serializable metadata; use torch.save for the actual weights."""
    cfg = model.config
    return {
        "config": cfg.__dict__,
        "history": dict(history),
    }
