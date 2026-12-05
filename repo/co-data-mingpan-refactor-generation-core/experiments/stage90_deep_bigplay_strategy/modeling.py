"""PyTorch model for Stage90 deep big-play strategy policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from co_data_mingpan.models.torch_runtime import configure_thread_budget, require_torch

STABLE_CLIP_LOW = -2.0
STABLE_CLIP_HIGH = 2.0
RAW_CLIP_LOW = -2.0
RAW_CLIP_HIGH = 5.0
POSITIVE_LOSS_WEIGHT = 0.18
TAIL_LOSS_WEIGHT = 0.18
GRAD_CLIP_NORM = 1.0
STD_FLOOR = 1e-6


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 48
    epochs: int = 10
    batch_size: int = 8192
    lr: float = 0.0025
    weight_decay: float = 1e-4
    seed: int = 9000


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    mean: np.ndarray
    std: np.ndarray
    config: ModelConfig


@dataclass(frozen=True)
class TrainingData:
    x: np.ndarray
    raw_y: np.ndarray
    stable_y: np.ndarray
    positive_y: np.ndarray
    large_tail_y: np.ndarray


@dataclass(frozen=True)
class EpochContext:
    loader: Any
    optimizer: Any
    torch: Any


def build_model(input_dim: int, config: ModelConfig) -> Any:
    torch, nn, _, _ = require_torch()

    class StrategyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Linear(input_dim, config.hidden),
                nn.ReLU(),
                nn.Dropout(0.10),
                nn.Linear(config.hidden, config.hidden),
                nn.ReLU(),
            )
            self.raw = nn.Linear(config.hidden, 1)
            self.stable = nn.Linear(config.hidden, 1)
            self.positive = nn.Linear(config.hidden, 1)
            self.large_tail = nn.Linear(config.hidden, 1)

        def forward(self, x):
            hidden = self.body(x)
            return (
                self.raw(hidden).squeeze(-1),
                self.stable(hidden).squeeze(-1),
                self.positive(hidden).squeeze(-1),
                self.large_tail(hidden).squeeze(-1),
            )

    return StrategyNet()


def fit_model(data: TrainingData, config: ModelConfig) -> ModelBundle:
    configure_thread_budget()
    torch, _, DataLoader, TensorDataset = require_torch()
    torch.manual_seed(config.seed)
    mean = data.x.mean(axis=0)
    std = np.where(data.x.std(axis=0) < STD_FLOOR, 1.0, data.x.std(axis=0))
    x_scaled = ((data.x - mean) / std).astype(np.float32)
    dataset = TensorDataset(
        torch.from_numpy(x_scaled),
        torch.from_numpy(np.clip(data.raw_y, RAW_CLIP_LOW, RAW_CLIP_HIGH).astype(np.float32)),
        torch.from_numpy(np.clip(data.stable_y, STABLE_CLIP_LOW, STABLE_CLIP_HIGH).astype(np.float32)),
        torch.from_numpy(data.positive_y.astype(np.float32)),
        torch.from_numpy(data.large_tail_y.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    model = build_model(data.x.shape[1], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    context = EpochContext(loader, optimizer, torch)
    for _ in range(config.epochs):
        train_epoch(model, context)
    return ModelBundle(model=model, mean=mean, std=std, config=config)


def train_epoch(model: Any, context: EpochContext) -> None:
    model.train()
    for x_values, raw_y, stable_y, positive_y, large_tail_y in context.loader:
        context.optimizer.zero_grad(set_to_none=True)
        raw, stable, positive, large_tail = model(x_values)
        loss = context.torch.nn.functional.smooth_l1_loss(raw, raw_y)
        loss = loss + context.torch.nn.functional.smooth_l1_loss(stable, stable_y)
        loss = loss + POSITIVE_LOSS_WEIGHT * context.torch.nn.functional.binary_cross_entropy_with_logits(positive, positive_y)
        loss = loss + TAIL_LOSS_WEIGHT * context.torch.nn.functional.binary_cross_entropy_with_logits(large_tail, large_tail_y)
        loss.backward()
        context.torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        context.optimizer.step()


def predict(bundle: ModelBundle, x_values: np.ndarray) -> dict[str, np.ndarray]:
    torch, _, _, _ = require_torch()
    x_scaled = ((x_values - bundle.mean) / bundle.std).astype(np.float32)
    bundle.model.eval()
    with torch.no_grad():
        raw, stable, positive, large_tail = bundle.model(torch.from_numpy(x_scaled))
        return {
            "raw": raw.numpy(),
            "stable": stable.numpy(),
            "positive": torch.sigmoid(positive).numpy(),
            "large_tail": torch.sigmoid(large_tail).numpy(),
        }


def config_payload(config: ModelConfig) -> Mapping[str, Any]:
    return {
        "hidden": config.hidden,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "seed": config.seed,
    }
