"""Stage139: forensic analysis of latent16 and latent32 overfit parameters."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier, export_text

from report import build_summary

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE137_DIR = ROOT / "experiments" / "stage137_latent_space_ge5_overfit"
STAGE137_PATH = STAGE137_DIR / "run.py"
RESULTS_PATH = DIR / "latent16_32_rule_forensics.json"
SUMMARY_PATH = DIR / "summary.md"

DIMS = (16, 32)
TOP_AXIS_NUMBERS = 8
TREE_DEPTH = 4
TREE_MIN_LEAF = 30


@dataclass(frozen=True)
class AnalysisData:
    datasets: list
    tensors: object


@dataclass(frozen=True)
class ModelRun:
    dim: int
    params: object
    tickets: list[list[int]]
    overlaps: list[int]


@dataclass(frozen=True)
class EmbeddingView:
    period_embeddings: np.ndarray
    number_embeddings: np.ndarray


@dataclass(frozen=True)
class SourceCounters:
    selected: Counter[str]
    hits: Counter[str]
    total_hits: int


@dataclass(frozen=True)
class DimensionInput:
    datasets: list
    tickets: list[list[int]]
    embeddings: EmbeddingView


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


def build_analysis_data() -> AnalysisData:
    prepared = stage136.stage134.prepare_contexts(stage136.stage134.chart.load_contexts())
    datasets = stage136.build_datasets(prepared)
    return AnalysisData(datasets=datasets, tensors=stage137.build_tensors(datasets))


def train_model_run(data: AnalysisData, dim: int) -> ModelRun:
    config = stage137.TrainConfig(dim, stage137.EPOCHS, stage137.LEARNING_RATE, stage137.RNG_SEED)
    params = stage137.train_model(data.tensors, config)
    tickets, overlaps = stage137.choose_tickets(data.datasets, data.tensors, params)
    return ModelRun(dim=dim, params=params, tickets=tickets, overlaps=overlaps)


def model_payload(data: AnalysisData, run: ModelRun) -> dict:
    return {
        "dim": run.dim,
        "metrics": stage136.metrics_from_overlaps(run.overlaps),
        "feature_weights": stage137.feature_weight_rows(run.params),
        "source_efficiency": source_efficiency(data.datasets, run.tickets),
        "dimension_profiles": dimension_profiles(data.datasets, run),
        "tree_proxy": tree_proxy(data.datasets, run.tickets),
        "parameters": stage137.serialize_params(run.params),
    }


def source_efficiency(datasets: list, tickets: list[list[int]]) -> list[dict]:
    selected: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for dataset, ticket in zip(datasets, tickets):
        for number in ticket:
            for source in stage136.number_families(dataset, number):
                selected[source] += 1
                if number in dataset.draw:
                    hits[source] += 1
    total_hits = sum(hits.values()) or 1
    counters = SourceCounters(selected, hits, total_hits)
    rows = [source_row(source, counters) for source in sorted(selected)]
    rows.sort(key=lambda row: (-row["hits"], -row["precision"], row["source"]))
    return rows


def source_row(source: str, counters: SourceCounters) -> dict:
    return {
        "source": source,
        "selected": counters.selected[source],
        "hits": counters.hits[source],
        "hit_share": round(counters.hits[source] / counters.total_hits, 6),
        "precision": round(counters.hits[source] / counters.selected[source], 6),
    }


def dimension_profiles(datasets: list, run: ModelRun) -> list[dict]:
    embeddings = EmbeddingView(
        period_embeddings=run.params.period_embeddings.detach().cpu().numpy(),
        number_embeddings=run.params.number_embeddings.detach().cpu().numpy(),
    )
    data = DimensionInput(datasets, run.tickets, embeddings)
    rows = [dimension_profile(data, axis) for axis in range(run.dim)]
    rows.sort(key=lambda row: -abs(row["hit_contribution"]))
    return rows


def dimension_profile(data: DimensionInput, axis: int) -> dict:
    values = data.embeddings.number_embeddings[1:, axis]
    positive = top_numbers(values, reverse=True)
    negative = top_numbers(values, reverse=False)
    return {
        "dimension": axis,
        "strength": round(float(data.embeddings.period_embeddings[:, axis].std() * values.std()), 6),
        "positive_numbers": positive,
        "negative_numbers": negative,
        "positive_tails": tail_counts(positive),
        "negative_tails": tail_counts(negative),
        "hit_contribution": round(hit_contribution(data, axis), 6),
    }


def top_numbers(values: np.ndarray, reverse: bool) -> list[int]:
    order = np.argsort(values)
    chosen = order[-TOP_AXIS_NUMBERS:] if reverse else order[:TOP_AXIS_NUMBERS]
    if reverse:
        chosen = chosen[::-1]
    return [int(index + 1) for index in chosen]


def tail_counts(numbers: list[int]) -> dict[str, int]:
    counts: Counter[str] = Counter(str(number % 10) for number in numbers)
    return dict(sorted(counts.items()))


def hit_contribution(data: DimensionInput, axis: int) -> float:
    total = 0.0
    for period_index, (dataset, ticket) in enumerate(zip(data.datasets, data.tickets)):
        for number in ticket:
            if number in dataset.draw:
                total += data.embeddings.period_embeddings[period_index, axis] * data.embeddings.number_embeddings[number, axis]
    return float(total)


def tree_proxy(datasets: list, tickets: list[list[int]]) -> dict:
    features, labels = candidate_training_rows(datasets, tickets)
    tree = DecisionTreeClassifier(
        max_depth=TREE_DEPTH,
        min_samples_leaf=TREE_MIN_LEAF,
        class_weight="balanced",
        random_state=stage137.RNG_SEED,
    )
    tree.fit(features, labels)
    predicted = tree.predict(features)
    return {
        "precision": round(float(precision_score(labels, predicted, zero_division=0)), 6),
        "recall": round(float(recall_score(labels, predicted, zero_division=0)), 6),
        "predicted_selected": int(predicted.sum()),
        "rules": export_text(tree, feature_names=list(stage136.FEATURE_NAMES), max_depth=TREE_DEPTH),
    }


def candidate_training_rows(datasets: list, tickets: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    for dataset, ticket in zip(datasets, tickets):
        selected = set(ticket)
        for index, number in enumerate(dataset.candidates):
            features.append(dataset.feature_matrix[index])
            labels.append(1 if number in selected else 0)
    return np.array(features, dtype=float), np.array(labels, dtype=int)


def feature_consensus(models: list[dict]) -> list[dict]:
    by_dim = {model["dim"]: {row["feature"]: row["weight"] for row in model["feature_weights"]} for model in models}
    rows = []
    for feature in stage136.FEATURE_NAMES:
        left = by_dim[16][feature]
        right = by_dim[32][feature]
        if abs(left) < 0.05 and abs(right) < 0.05:
            continue
        rows.append({
            "feature": feature,
            "dim16": left,
            "dim32": right,
            "direction": direction(left, right),
        })
    rows.sort(key=lambda row: -(abs(row["dim16"]) + abs(row["dim32"])))
    return rows


def direction(left: float, right: float) -> str:
    if left > 0 and right > 0:
        return "both_positive"
    if left < 0 and right < 0:
        return "both_negative"
    return "split"


def forward_rules(models: list[dict], consensus: list[dict]) -> list[str]:
    dim16 = next(model for model in models if model["dim"] == 16)
    dim32 = next(model for model in models if model["dim"] == 32)
    dim16_sources = ", ".join(row["source"] for row in dim16["source_efficiency"][:5])
    dim32_sources = ", ".join(row["source"] for row in dim32["source_efficiency"][:5])
    positive = ", ".join(row["feature"] for row in consensus if row["direction"] == "both_positive") or "count_z/rank_line8_z"
    negative = ", ".join(row["feature"] for row in consensus if row["direction"] == "both_negative")
    return [
        f"16维全 ge5 的主结构是多源混合：{dim16_sources}，原池仍重要但不是唯一入口。",
        f"32维 exact6 进一步转向派生源记忆：{dim32_sources}，neighbor2/neighbor1/tail10 的覆盖要重点研究。",
        f"两种容量共同正向信号：{positive}。",
        f"共同负向或抑制信号集中在：{negative}。",
        "source flag 多数为负不代表该来源不用，而是不能因为属于某来源就加分；必须看该来源内部 z 分和期状态吸引。",
        "正向落地不要直接用 16/32 期向量；应把它们转译成状态分组：低号/低尾/低区基础层 + neighbor/tail/mirror 派生层 + rank/count 过滤层。",
        "小补池策略应从固定补 4 改成状态配额：稳态取原池+count/rank，波动态提高 neighbor2/mirror/tail10，桥接/端点只在分数和状态同向时入场。",
    ]


def build_payload() -> dict:
    data = build_analysis_data()
    models = [model_payload(data, train_model_run(data, dim)) for dim in DIMS]
    consensus = feature_consensus(models)
    return {
        "meta": {"dims": list(DIMS), "epochs": stage137.EPOCHS, "seed": stage137.RNG_SEED},
        "models": models,
        "feature_consensus": consensus,
        "forward_rules": forward_rules(models, consensus),
    }


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    for model in payload["models"]:
        metrics = model["metrics"]
        print(f"dim={model['dim']} ge5={metrics['ge5']} exact={metrics['exact']} avg={metrics['avg']}")
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
