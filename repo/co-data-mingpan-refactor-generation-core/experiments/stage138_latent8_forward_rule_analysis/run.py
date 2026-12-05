"""Stage138: analyze latent8 overfit and derive forward-facing rules."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from report import build_summary

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE137_DIR = ROOT / "experiments" / "stage137_latent_space_ge5_overfit"
STAGE137_PATH = STAGE137_DIR / "run.py"
RESULTS_PATH = DIR / "latent8_forward_analysis.json"
SUMMARY_PATH = DIR / "summary.md"

DIM = 8
NEIGHBOR_COUNT = 3
TOP_NUMBER_COUNT = 8


@dataclass(frozen=True)
class AnalysisInput:
    datasets: list
    tensors: object
    params: object
    tickets: list[list[int]]
    overlaps: list[int]


@dataclass(frozen=True)
class EmbeddingView:
    period_embeddings: np.ndarray
    number_embeddings: np.ndarray


@dataclass(frozen=True)
class ProxyScoreInput:
    period_embedding: np.ndarray
    number_embeddings: np.ndarray
    feature_weights: np.ndarray
    number_bias: np.ndarray


def load_stage137_module():
    sys.path.insert(0, str(STAGE137_DIR))
    spec = importlib.util.spec_from_file_location("stage137_latent", STAGE137_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE137_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage137 = load_stage137_module()
stage136 = stage137.stage136


def build_analysis_input() -> AnalysisInput:
    prepared = stage136.stage134.prepare_contexts(stage136.stage134.chart.load_contexts())
    datasets = stage136.build_datasets(prepared)
    tensors = stage137.build_tensors(datasets)
    config = stage137.TrainConfig(DIM, stage137.EPOCHS, stage137.LEARNING_RATE, stage137.RNG_SEED)
    params = stage137.train_model(tensors, config)
    tickets, overlaps = stage137.choose_tickets(datasets, tensors, params)
    return AnalysisInput(datasets, tensors, params, tickets, overlaps)


def source_efficiency(data: AnalysisInput) -> list[dict]:
    selected: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for dataset, ticket in zip(data.datasets, data.tickets):
        for number in ticket:
            for source in stage136.number_families(dataset, number):
                selected[source] += 1
                if number in dataset.draw:
                    hits[source] += 1
    rows = [source_row(source, selected, hits) for source in sorted(selected)]
    rows.sort(key=lambda row: (-row["precision"], -row["hits"], row["source"]))
    return rows


def source_row(source: str, selected: Counter[str], hits: Counter[str]) -> dict:
    return {
        "source": source,
        "selected": selected[source],
        "hits": hits[source],
        "precision": round(hits[source] / selected[source], 6),
    }


def dimension_profiles(data: AnalysisInput) -> list[dict]:
    embeddings = EmbeddingView(
        period_embeddings=data.params.period_embeddings.detach().cpu().numpy(),
        number_embeddings=data.params.number_embeddings.detach().cpu().numpy(),
    )
    rows = []
    for dimension in range(DIM):
        rows.append(dimension_profile(data, embeddings, dimension))
    rows.sort(key=lambda row: -abs(row["hit_contribution"]))
    return rows


def dimension_profile(data: AnalysisInput, embeddings: EmbeddingView, dimension: int) -> dict:
    number_values = embeddings.number_embeddings[1:, dimension]
    return {
        "dimension": dimension,
        "strength": round(float(embeddings.period_embeddings[:, dimension].std() * number_values.std()), 6),
        "positive_numbers": top_numbers(number_values, reverse=True),
        "negative_numbers": top_numbers(number_values, reverse=False),
        "hit_contribution": round(hit_contribution(data, embeddings, dimension), 6),
    }


def top_numbers(values: np.ndarray, reverse: bool) -> list[int]:
    order = np.argsort(values)
    chosen = order[-TOP_NUMBER_COUNT:] if reverse else order[:TOP_NUMBER_COUNT]
    if reverse:
        chosen = chosen[::-1]
    return [int(index + 1) for index in chosen]


def hit_contribution(data: AnalysisInput, embeddings: EmbeddingView, dimension: int) -> float:
    total = 0.0
    for period_index, (dataset, ticket) in enumerate(zip(data.datasets, data.tickets)):
        for number in ticket:
            if number in dataset.draw:
                total += embeddings.period_embeddings[period_index, dimension] * embeddings.number_embeddings[number, dimension]
    return float(total)


def observable_feature_matrix(datasets: list) -> np.ndarray:
    rows = []
    for dataset in datasets:
        matrix = dataset.feature_matrix
        row = []
        row.extend(matrix.mean(axis=0))
        row.extend(matrix.std(axis=0))
        row.extend(matrix.max(axis=0))
        row.append(len(dataset.pool_numbers))
        for family in stage136.FAMILY_NAMES:
            row.append(len(dataset.family_sets[family]))
        rows.append(row)
    return StandardScaler().fit_transform(np.array(rows, dtype=float))


def forward_proxy(data: AnalysisInput) -> dict:
    period_embeddings = data.params.period_embeddings.detach().cpu().numpy()
    number_embeddings = data.params.number_embeddings.detach().cpu().numpy()
    feature_weights = data.params.feature_weights.detach().cpu().numpy()
    number_bias = data.params.number_bias.detach().cpu().numpy()
    distances = pairwise_distances(observable_feature_matrix(data.datasets))
    overlaps = []
    for period_index, dataset in enumerate(data.datasets):
        predicted_period = nearest_period_embedding(period_embeddings, distances, period_index)
        score_input = ProxyScoreInput(predicted_period, number_embeddings, feature_weights, number_bias)
        overlaps.append(proxy_overlap(dataset, score_input))
    return {"k": NEIGHBOR_COUNT, "metrics": stage136.metrics_from_overlaps(overlaps)}


def nearest_period_embedding(period_embeddings: np.ndarray, distances: np.ndarray, period_index: int) -> np.ndarray:
    order = np.argsort(distances[period_index])
    neighbors = [index for index in order if index != period_index][:NEIGHBOR_COUNT]
    return period_embeddings[neighbors].mean(axis=0)


def proxy_overlap(dataset, score_input: ProxyScoreInput) -> int:
    candidates = np.array(dataset.candidates)
    scores = (score_input.number_embeddings[candidates] * score_input.period_embedding).sum(axis=1)
    scores = scores + dataset.feature_matrix @ score_input.feature_weights + score_input.number_bias[candidates]
    ticket = [dataset.candidates[int(index)] for index in np.argsort(-scores)[:stage137.SET_SIZE]]
    return len(set(ticket).intersection(dataset.draw))


def miss_cases(data: AnalysisInput) -> list[dict]:
    rows = []
    for dataset, ticket, overlap in zip(data.datasets, data.tickets, data.overlaps):
        if overlap >= 5:
            continue
        rows.append({
            "period": dataset.period,
            "overlap": overlap,
            "ticket": ticket,
            "draw": sorted(dataset.draw),
            "missing": sorted(dataset.draw - set(ticket)),
        })
    return rows


def forward_rules(data: AnalysisInput, feature_rows: list[dict], sources: list[dict]) -> list[str]:
    top_sources = ", ".join(row["source"] for row in sources[:4])
    positive = sorted([row for row in feature_rows if row["weight"] > 0], key=lambda row: -row["weight"])
    negative = sorted([row for row in feature_rows if row["weight"] < 0], key=lambda row: row["weight"])
    top_positive = ", ".join(row["feature"] for row in positive[:6])
    top_negative = ", ".join(row["feature"] for row in negative[:6])
    return [
        f"小补池优先从 {top_sources} 取候选，每族取 1-2 个高分号，而不是固定补 4 个。",
        "原池号码仍保留，但不能只信原池；dim=8 里 original_pool 精度低于多个派生族。",
        f"全局正向加分来自 {top_positive}；全局扣分主要来自 {top_negative}。",
        "强负 tail_norm、num_norm、zone_norm、parity 表示基础层偏低号、低尾、低区、偶数；但 latent 通道可以覆盖这个基础偏置。",
        "run_body3_z 为负，继续支持之前的结论：近期连号段身体位要压，不要追。",
        "8 维期向量不是普通特征权重，它是状态通道；正向时要用最近相似期或走势图状态估计期向量，再让号码向量与其相吸。",
        "如果不估计期向量，只用固定特征权重，会退回 Stage136 那类低容量规则，ge5 很难过半。",
    ]


def build_payload() -> dict:
    data = build_analysis_input()
    metrics = stage136.metrics_from_overlaps(data.overlaps)
    feature_rows = stage137.feature_weight_rows(data.params)
    sources = source_efficiency(data)
    return {
        "meta": {"dim": DIM, "epochs": stage137.EPOCHS, "seed": stage137.RNG_SEED},
        "latent8": {
            "metrics": metrics,
            "feature_weights": feature_rows,
            "source_efficiency": sources,
            "parameters": stage137.serialize_params(data.params),
        },
        "dimension_profiles": dimension_profiles(data),
        "forward_proxy": forward_proxy(data),
        "miss_cases": miss_cases(data),
        "forward_rules": forward_rules(data, feature_rows, sources),
    }


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    metrics = payload["latent8"]["metrics"]
    print(f"latent8 ge5={metrics['ge5']} ge4={metrics['ge4']} exact={metrics['exact']}")
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
