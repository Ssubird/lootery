"""Stage137: high-capacity latent-space overfit for ge5-half and full-hit study."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from render import build_summary

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE136_DIR = ROOT / "experiments" / "stage136_overfit_ge5_pso_forensics"
STAGE136_PATH = STAGE136_DIR / "run.py"
RESULTS_PATH = DIR / "latent_space_ge5_results.json"
SUMMARY_PATH = DIR / "summary.md"

DIMS = (8, 16, 32)
EPOCHS = 800
LEARNING_RATE = 0.05
RNG_SEED = 20260613
BCE_WEIGHT = 0.2
WEIGHT_DECAY = 1e-5
SET_SIZE = 6
GE5_HALF_TARGET = 120


@dataclass(frozen=True)
class TensorPack:
    candidates: torch.Tensor
    features: torch.Tensor
    hits: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class TrainConfig:
    dim: int
    epochs: int
    learning_rate: float
    seed: int


@dataclass(frozen=True)
class ModelParams:
    period_embeddings: torch.nn.Parameter
    number_embeddings: torch.nn.Parameter
    feature_weights: torch.nn.Parameter
    number_bias: torch.nn.Parameter


def load_stage136_module():
    sys.path.insert(0, str(STAGE136_DIR))
    spec = importlib.util.spec_from_file_location("stage136_overfit", STAGE136_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE136_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage136 = load_stage136_module()


def build_tensors(datasets: list) -> TensorPack:
    period_count = len(datasets)
    max_candidates = max(len(dataset.candidates) for dataset in datasets)
    feature_count = len(stage136.FEATURE_NAMES)
    candidates = torch.zeros((period_count, max_candidates), dtype=torch.long)
    features = torch.zeros((period_count, max_candidates, feature_count), dtype=torch.float32)
    hits = torch.zeros((period_count, max_candidates), dtype=torch.float32)
    mask = torch.zeros((period_count, max_candidates), dtype=torch.bool)
    for index, dataset in enumerate(datasets):
        fill_tensors(TensorPack(candidates, features, hits, mask), dataset, index)
    return TensorPack(candidates, features, hits, mask)


def fill_tensors(tensors: TensorPack, dataset, index: int) -> None:
    size = len(dataset.candidates)
    tensors.candidates[index, :size] = torch.tensor(dataset.candidates, dtype=torch.long)
    tensors.features[index, :size] = torch.tensor(dataset.feature_matrix, dtype=torch.float32)
    tensors.hits[index, :size] = torch.tensor(dataset.hits, dtype=torch.float32)
    tensors.mask[index, :size] = True


def train_model(tensors: TensorPack, config: TrainConfig) -> ModelParams:
    set_seed(config.seed)
    params = init_params(tensors, config.dim)
    optimizer = torch.optim.AdamW(parameter_list(params), lr=config.learning_rate, weight_decay=WEIGHT_DECAY)
    target = tensors.hits / tensors.hits.sum(1, keepdim=True).clamp_min(1.0)
    for _epoch in range(config.epochs):
        optimizer.zero_grad()
        scores = score_tensor(tensors, params)
        loss = overfit_loss(tensors, scores, target)
        loss.backward()
        optimizer.step()
    return params


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def init_params(tensors: TensorPack, dim: int) -> ModelParams:
    period_count = tensors.candidates.shape[0]
    feature_count = tensors.features.shape[2]
    return ModelParams(
        period_embeddings=torch.nn.Parameter(torch.randn(period_count, dim) * 0.05),
        number_embeddings=torch.nn.Parameter(torch.randn(stage136.KENO_MAX + 1, dim) * 0.05),
        feature_weights=torch.nn.Parameter(torch.zeros(feature_count)),
        number_bias=torch.nn.Parameter(torch.zeros(stage136.KENO_MAX + 1)),
    )


def parameter_list(params: ModelParams) -> list[torch.nn.Parameter]:
    return [params.period_embeddings, params.number_embeddings, params.feature_weights, params.number_bias]


def score_tensor(tensors: TensorPack, params: ModelParams) -> torch.Tensor:
    latent_scores = (params.number_embeddings[tensors.candidates] * params.period_embeddings[:, None, :]).sum(-1)
    feature_scores = tensors.features @ params.feature_weights
    return latent_scores + feature_scores + params.number_bias[tensors.candidates]


def overfit_loss(tensors: TensorPack, scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    masked_scores = scores.masked_fill(~tensors.mask, -1e9)
    cross_entropy = -(target * torch.log_softmax(masked_scores, dim=1)).sum(1).mean()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(scores[tensors.mask], tensors.hits[tensors.mask])
    return cross_entropy + BCE_WEIGHT * bce


def evaluate_model(datasets: list, tensors: TensorPack, params: ModelParams) -> dict:
    tickets, overlaps = choose_tickets(datasets, tensors, params)
    metrics = stage136.metrics_from_overlaps(overlaps)
    return {
        "metrics": metrics,
        "parameters": serialize_params(params),
        "feature_weights": feature_weight_rows(params),
        "diagnostics": diagnostics(datasets, tickets),
    }


def choose_tickets(datasets: list, tensors: TensorPack, params: ModelParams) -> tuple[list[list[int]], list[int]]:
    scores = score_tensor(tensors, params).masked_fill(~tensors.mask, -1e9)
    top_indices = torch.argsort(scores, dim=1, descending=True)[:, :SET_SIZE].detach().cpu().numpy()
    tickets = []
    overlaps = []
    for dataset, indices in zip(datasets, top_indices):
        ticket = [dataset.candidates[int(index)] for index in indices]
        tickets.append(ticket)
        overlaps.append(len(set(ticket).intersection(dataset.draw)))
    return tickets, overlaps


def serialize_params(params: ModelParams) -> dict:
    return {
        "period_embeddings": rounded_nested(params.period_embeddings.detach().cpu().numpy()),
        "number_embeddings": rounded_nested(params.number_embeddings.detach().cpu().numpy()),
        "feature_weights": rounded_list(params.feature_weights.detach().cpu().numpy()),
        "number_bias": rounded_list(params.number_bias.detach().cpu().numpy()),
    }


def rounded_nested(values: np.ndarray) -> list[list[float]]:
    return [[round(float(item), 6) for item in row] for row in values.tolist()]


def rounded_list(values: np.ndarray) -> list[float]:
    return [round(float(item), 6) for item in values.tolist()]


def feature_weight_rows(params: ModelParams) -> list[dict]:
    rows = [
        {"feature": name, "weight": round(float(weight), 6)}
        for name, weight in zip(stage136.FEATURE_NAMES, params.feature_weights.detach().cpu().numpy())
    ]
    rows.sort(key=lambda row: abs(row["weight"]), reverse=True)
    return rows


def diagnostics(datasets: list, tickets: list[list[int]]) -> dict:
    selected_counts: Counter[str] = Counter()
    hit_counts: Counter[str] = Counter()
    for dataset, ticket in zip(datasets, tickets):
        for number in ticket:
            for family in stage136.number_families(dataset, number):
                selected_counts[family] += 1
                if number in dataset.draw:
                    hit_counts[family] += 1
    return {
        "selected_family_counts": dict(sorted(selected_counts.items())),
        "selected_hit_family_counts": dict(sorted(hit_counts.items())),
    }


def train_all_models(datasets: list) -> list[dict]:
    tensors = build_tensors(datasets)
    rows = []
    for dim in DIMS:
        config = TrainConfig(dim, EPOCHS, LEARNING_RATE, RNG_SEED)
        params = train_model(tensors, config)
        row = {"dim": dim, **evaluate_model(datasets, tensors, params)}
        rows.append(row)
    return rows


def pick_smallest(models: list[dict], target: int) -> dict:
    qualified = [model for model in models if model["metrics"]["ge5"] >= target]
    if not qualified:
        raise RuntimeError(f"no model reached ge5 target {target}")
    return min(qualified, key=lambda model: model["dim"])


def pick_best_exact(models: list[dict]) -> dict:
    return max(models, key=lambda model: (model["metrics"]["exact"], model["metrics"]["ge5"], -model["dim"]))


def build_payload() -> dict:
    prepared = stage136.stage134.prepare_contexts(stage136.stage134.chart.load_contexts())
    datasets = stage136.build_datasets(prepared)
    models = train_all_models(datasets)
    return {
        "meta": {
            "rule": "supervised overfit: period latent vector dot number latent vector plus candidate features",
            "dims": list(DIMS),
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "seed": RNG_SEED,
            "feature_names": list(stage136.FEATURE_NAMES),
        },
        "models": slim_models(models),
        "smallest_ge5_half": slim_model(pick_smallest(models, GE5_HALF_TARGET)),
        "smallest_ge5_all": slim_model(pick_smallest(models, len(datasets))),
        "best_exact_model": pick_best_exact(models),
    }


def slim_models(models: list[dict]) -> list[dict]:
    return [slim_model(model) for model in models]


def slim_model(model: dict) -> dict:
    return {
        "dim": model["dim"],
        "metrics": model["metrics"],
        "feature_weights": model["feature_weights"],
        "diagnostics": model["diagnostics"],
    }


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    exact = payload["best_exact_model"]["metrics"]
    print(f"best_exact ge5={exact['ge5']} ge4={exact['ge4']} exact={exact['exact']}")
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
