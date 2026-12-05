"""TabPFN-style in-context table predictor for Keno8 sets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt_features import (
    STRUCTURAL_FEATURE_DIM,
    current_structural_feature_vector,
    structural_feature_vector,
)
from co_data_mingpan.models.lottery_gpt_tokens import require_torch, set_target_vector
from co_data_mingpan.models.torch_runtime import autocast as _autocast_impl, grad_scaler as _scaler_impl


@dataclass(frozen=True)
class InContextConfig:
    feature_dim: int = STRUCTURAL_FEATURE_DIM
    label_dim: int = KENO8_MAX_NUMBER
    support_size: int = 24
    min_history: int = 48
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.10
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 20260516
    early_stopping_patience: int = 6
    use_amp: bool = True


@dataclass(frozen=True)
class InContextDataset:
    periods: tuple[str, ...]
    support_features: np.ndarray
    support_labels: np.ndarray
    query_features: np.ndarray
    targets: np.ndarray
    actual_numbers: tuple[tuple[int, ...], ...]

    def __len__(self) -> int:
        return int(self.query_features.shape[0])


def build_in_context_dataset(
    rows: Sequence[Mapping[str, Any]],
    config: InContextConfig,
    *,
    feature_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
) -> InContextDataset:
    settled = settled_rows(rows)
    if len(settled) <= int(config.min_history):
        raise ValueError(f"need more than min_history={config.min_history} settled rows")
    source_map = feature_rankings_by_period or {}
    feature_by_index = _feature_map(settled, source_map)
    labels = {index: set_target_vector(row_numbers(settled[index])) for index in feature_by_index}
    builder = _InContextDatasetBuilder(config, settled, feature_by_index, labels)
    for target_index in range(int(config.min_history), len(settled)):
        builder.add(target_index)
    return builder.build()


def current_in_context_sample(
    rows: Sequence[Mapping[str, Any]],
    config: InContextConfig,
    *,
    feature_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
    current_source_rankings: Sequence[Sequence[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    settled = settled_rows(rows)
    source_map = feature_rankings_by_period or {}
    feature_by_index = _feature_map(settled, source_map)
    labels = {index: set_target_vector(row_numbers(settled[index])) for index in feature_by_index}
    query = current_structural_feature_vector(settled, source_rankings=current_source_rankings)
    support_indices = _support_indices(feature_by_index, len(settled), query, int(config.support_size))
    return _support_arrays(feature_by_index, labels, support_indices, int(config.support_size), config.feature_dim, config.label_dim) + (query,)


class _InContextDatasetBuilder:
    def __init__(
        self,
        config: InContextConfig,
        settled: Sequence[Mapping[str, Any]],
        feature_by_index: Mapping[int, np.ndarray],
        labels: Mapping[int, np.ndarray],
    ) -> None:
        self.config = config
        self.settled = settled
        self.feature_by_index = feature_by_index
        self.labels = labels
        self.periods: list[str] = []
        self.support_features: list[np.ndarray] = []
        self.support_labels: list[np.ndarray] = []
        self.query_features: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.actual_numbers: list[tuple[int, ...]] = []

    def add(self, target_index: int) -> None:
        query = self.feature_by_index[target_index]
        support = _support_indices(self.feature_by_index, target_index, query, int(self.config.support_size))
        support_x, support_y = _support_arrays(
            self.feature_by_index,
            self.labels,
            support,
            int(self.config.support_size),
            self.config.feature_dim,
            self.config.label_dim,
        )
        self.periods.append(str(self.settled[target_index].get("period")))
        self.support_features.append(support_x)
        self.support_labels.append(support_y)
        self.query_features.append(query.astype(np.float32))
        self.targets.append(self.labels[target_index].astype(np.float32))
        self.actual_numbers.append(tuple(sorted(row_numbers(self.settled[target_index]))))

    def build(self) -> InContextDataset:
        if not self.periods:
            raise ValueError("no in-context samples built")
        return InContextDataset(
            periods=tuple(self.periods),
            support_features=np.stack(self.support_features).astype(np.float32),
            support_labels=np.stack(self.support_labels).astype(np.float32),
            query_features=np.stack(self.query_features).astype(np.float32),
            targets=np.stack(self.targets).astype(np.float32),
            actual_numbers=tuple(self.actual_numbers),
        )


def _feature_map(
    settled: Sequence[Mapping[str, Any]],
    source_map: Mapping[str, Sequence[Sequence[int]]],
) -> dict[int, np.ndarray]:
    return {
        index: structural_feature_vector(
            settled,
            index,
            source_rankings=source_map.get(str(settled[index].get("period"))),
        )
        for index in range(1, len(settled))
    }


def _support_indices(
    feature_by_index: Mapping[int, np.ndarray],
    target_index: int,
    query: np.ndarray,
    support_size: int,
) -> tuple[int, ...]:
    candidates = [index for index in feature_by_index if index < int(target_index)]
    if not candidates:
        return ()
    query_norm = _normalize(query)
    scored = [(_cosine(_normalize(feature_by_index[index]), query_norm), index) for index in candidates]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(index for _score, index in scored[: max(0, int(support_size))])


def _support_arrays(
    feature_by_index: Mapping[int, np.ndarray],
    labels: Mapping[int, np.ndarray],
    support_indices: Sequence[int],
    support_size: int,
    feature_dim: int,
    label_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.zeros((support_size, feature_dim), dtype=np.float32)
    targets = np.zeros((support_size, label_dim), dtype=np.float32)
    for row, index in enumerate(tuple(support_indices)[:support_size]):
        features[row] = feature_by_index[index]
        targets[row] = labels[index]
    return features, targets


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


class InContextSetPredictor(require_torch()[1].Module):
    def __init__(self, config: InContextConfig) -> None:
        super().__init__()
        _torch, nn, _, _ = require_torch()
        self.config = config
        self.feature_encoder = nn.Sequential(
            nn.LayerNorm(config.feature_dim),
            nn.Linear(config.feature_dim, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.label_encoder = nn.Linear(config.label_dim, config.d_model, bias=False)
        self.row_type = nn.Embedding(2, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.label_dim)

    def forward(self, support_features, support_labels, query_features):
        torch, _, _, _ = require_torch()
        batch, support_size, _dim = support_features.shape
        support_type = torch.zeros((batch, support_size), dtype=torch.long, device=support_features.device)
        query_type = torch.ones((batch, 1), dtype=torch.long, device=support_features.device)
        support = self.feature_encoder(support_features) + self.label_encoder(support_labels) + self.row_type(support_type)
        query = self.feature_encoder(query_features).unsqueeze(1) + self.row_type(query_type)
        hidden = self.encoder(torch.cat([support, query], dim=1))
        return self.head(self.norm(hidden[:, -1, :]))


def train_in_context_model(
    dataset: InContextDataset,
    config: InContextConfig,
    *,
    validation_fraction: float = 0.2,
    device: str | None = None,
) -> tuple[InContextSetPredictor, dict[str, Any]]:
    torch, nn, DataLoader, TensorDataset = require_torch()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    resolved = _resolve_device(torch, device)
    model = InContextSetPredictor(config).to(resolved)
    train_size = _train_size(len(dataset), validation_fraction)
    train_loader = _loader(dataset, train_size, config, TensorDataset, DataLoader, torch)
    val_batch = _validation_batch(dataset, train_size, torch, resolved)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    amp_enabled = bool(config.use_amp and str(resolved).startswith("cuda"))
    scaler = _scaler(torch, amp_enabled)
    pos_weight = torch.full((config.label_dim,), 3.0, device=resolved)
    history = _history(config, resolved, train_size, len(dataset) - train_size)
    best_state = None
    best_val = float("inf")
    stale = 0
    for epoch in range(config.epochs):
        train_loss = _train_epoch(model, train_loader, optimizer, scaler, nn, pos_weight, resolved, amp_enabled)
        val_loss = _validation_loss(model, val_batch, pos_weight, amp_enabled)
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["epochs_ran"] = epoch + 1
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


def predict_in_context_probabilities(
    model: InContextSetPredictor,
    support_features: np.ndarray,
    support_labels: np.ndarray,
    query_features: np.ndarray,
) -> np.ndarray:
    torch, _, _, _ = require_torch()
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(support_features[None, :, :], dtype=torch.float32, device=device),
            torch.tensor(support_labels[None, :, :], dtype=torch.float32, device=device),
            torch.tensor(query_features[None, :], dtype=torch.float32, device=device),
        )
        return torch.sigmoid(logits)[0].detach().cpu().numpy().astype(float)


def save_in_context_checkpoint(path: Path | str, model: InContextSetPredictor, history: Mapping[str, Any]) -> None:
    torch, _, _, _ = require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_name": "InContextTableSetPredictor-v1", "config": model.config.__dict__, "history": dict(history), "state_dict": model.state_dict()}, path)


def load_in_context_checkpoint(path: Path | str, map_location: str | None = None) -> tuple[InContextSetPredictor, dict[str, Any]]:
    torch, _, _, _ = require_torch()
    target = map_location or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(path), map_location=target)
    model = InContextSetPredictor(InContextConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(target)
    return model, dict(payload.get("history") or {})


def _train_size(count: int, validation_fraction: float) -> int:
    if count < 2:
        raise ValueError("need at least two in-context samples")
    return max(1, count - max(1, int(round(count * float(validation_fraction)))))


def _resolve_device(torch, requested: str | None) -> str:
    resolved = requested or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(resolved).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch build cannot use CUDA")
    return str(resolved)


def _loader(dataset, train_size, config, TensorDataset, DataLoader, torch):
    tensors = TensorDataset(
        torch.from_numpy(dataset.support_features[:train_size]),
        torch.from_numpy(dataset.support_labels[:train_size]),
        torch.from_numpy(dataset.query_features[:train_size]),
        torch.from_numpy(dataset.targets[:train_size]),
    )
    return DataLoader(tensors, batch_size=config.batch_size, shuffle=True)


def _validation_batch(dataset, train_size, torch, device):
    return (
        torch.from_numpy(dataset.support_features[train_size:]).to(device),
        torch.from_numpy(dataset.support_labels[train_size:]).to(device),
        torch.from_numpy(dataset.query_features[train_size:]).to(device),
        torch.from_numpy(dataset.targets[train_size:]).to(device),
    )


def _history(config: InContextConfig, device: str, train_size: int, val_size: int) -> dict[str, Any]:
    return {"model": "InContextTableSetPredictor-v1", "train_loss": [], "val_loss": [], "device": device, "train_size": train_size, "val_size": val_size, **config.__dict__}


def _scaler(torch, amp_enabled: bool):
    return _scaler_impl(torch, amp_enabled=amp_enabled)


def _autocast(torch, amp_enabled: bool):
    return _autocast_impl(torch, amp_enabled=amp_enabled)


def _train_epoch(model, loader, optimizer, scaler, nn, pos_weight, device, amp_enabled: bool) -> float:
    torch, _, _, _ = require_torch()
    model.train()
    losses = []
    for batch in loader:
        support_x, support_y, query_x, target = [item.to(device) for item in batch]
        optimizer.zero_grad(set_to_none=True)
        with _autocast(torch, amp_enabled):
            loss = _loss(model, support_x, support_y, query_x, target, pos_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def _validation_loss(model, batch, pos_weight, amp_enabled: bool) -> float:
    torch, _, _, _ = require_torch()
    model.eval()
    with torch.no_grad():
        with _autocast(torch, amp_enabled):
            return float(_loss(model, *batch, pos_weight).detach().cpu())


def _loss(model, support_x, support_y, query_x, target, pos_weight):
    torch, _, _, _ = require_torch()
    logits = model(support_x, support_y, query_x)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
