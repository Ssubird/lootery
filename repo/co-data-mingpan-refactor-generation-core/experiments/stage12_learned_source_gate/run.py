"""Train a lightweight learned source gate over candidate rankings."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.models.regime_features import ALL_NUMBERS, rank_score
from co_data_mingpan.models.lottery_gpt_tokens import require_torch

STAGE11_PATH = ROOT / "experiments" / "stage11_source_gate" / "run.py"
DEFAULT_CANDIDATES = ("gpt_set", "gpt_data", "gpt_data_residual", "gpt_all_four", "table_source")
EXTRA_FEATURE_COUNT = 3


@dataclass(frozen=True)
class LearnedGateConfig:
    config_path: str
    gpt_checkpoint: Path
    in_context_checkpoint: Path
    output_dir: Path
    source_top_k: int
    history_limit: int
    eval_window: int
    temperature: float
    top_k: int
    top_p: float
    native_data_source_names: str
    d_hidden: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    source_dropout: float
    seed: int
    device: str | None


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def stage11_config(config: LearnedGateConfig):
    stage11 = load_experiment_module(STAGE11_PATH, "stage11_for_stage12")
    return stage11, stage11.GateConfig(
        config_path=config.config_path,
        gpt_checkpoint=config.gpt_checkpoint,
        in_context_checkpoint=config.in_context_checkpoint,
        output=config.output_dir / "_unused_source_gate.json",
        source_top_k=config.source_top_k,
        validation_tail_limit=config.history_limit,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        native_data_source_names=config.native_data_source_names,
        rolling_window=60,
        warmup_periods=30,
        grid_step=0.25,
        prior=(0.25, 0.45, 0.15, 0.05, 0.10),
    )


def candidate_periods(bundle: Any, candidates: Sequence[str]) -> tuple[str, ...]:
    period_sets = [{event.period for event in bundle.events_by_name[name]} for name in candidates]
    return tuple(sorted(set.intersection(*period_sets), key=int))


def normalize(values: np.ndarray) -> np.ndarray:
    low = float(values.min()) if values.size else 0.0
    high = float(values.max()) if values.size else 0.0
    if high <= low + 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - low) / (high - low)).astype(np.float32)


def period_features(events: Sequence[RankingEvent]) -> np.ndarray:
    scores = [normalize(rank_score(event.ranked)) for event in events]
    matrix = np.stack(scores, axis=1).astype(np.float32)
    extras = np.stack([matrix.mean(axis=1), matrix.max(axis=1), matrix.std(axis=1)], axis=1)
    return np.concatenate([matrix, extras.astype(np.float32)], axis=1)


def period_labels(actual: frozenset[int]) -> np.ndarray:
    labels = np.zeros((len(ALL_NUMBERS),), dtype=np.float32)
    for number in actual:
        labels[int(number) - 1] = 1.0
    return labels


def build_examples(bundle: Any, candidates: Sequence[str], periods: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    by_key = {(name, event.period): event for name in candidates for event in bundle.events_by_name[name]}
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for period in periods:
        events = [by_key[(name, period)] for name in candidates]
        xs.append(period_features(events))
        ys.append(period_labels(events[0].actual))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def build_period_rankings(model: Any, bundle: Any, candidates: Sequence[str], periods: Sequence[str], device: str) -> list[RankingEvent]:
    torch, _, _, _ = require_torch()
    by_key = {(name, event.period): event for name in candidates for event in bundle.events_by_name[name]}
    rows: list[RankingEvent] = []
    model.eval()
    for period in periods:
        events = [by_key[(name, period)] for name in candidates]
        features = torch.from_numpy(period_features(events)).to(device)
        with torch.no_grad():
            scores = model(features).detach().cpu().numpy().reshape(-1)
        ranking = tuple(int(index + 1) for index in np.argsort(-scores))
        rows.append(RankingEvent(period, "learned_source_gate", ranking, events[0].actual))
    return rows


def build_current_ranking(model: Any, bundle: Any, candidates: Sequence[str], device: str) -> tuple[int, ...]:
    torch, _, _, _ = require_torch()
    pseudo_events = [
        RankingEvent("current", name, tuple(bundle.current_by_name[name]), frozenset())
        for name in candidates
    ]
    model.eval()
    with torch.no_grad():
        features = torch.from_numpy(period_features(pseudo_events)).to(device)
        scores = model(features).detach().cpu().numpy().reshape(-1)
    return tuple(int(index + 1) for index in np.argsort(-scores))


class FeatureDropout:
    def __init__(self, candidate_count: int, probability: float, seed: int) -> None:
        self.candidate_count = int(candidate_count)
        self.probability = float(probability)
        self.rng = np.random.default_rng(int(seed))

    def apply(self, batch: np.ndarray) -> np.ndarray:
        if self.probability <= 0:
            return batch
        mask = self.rng.random((batch.shape[0], self.candidate_count)) >= self.probability
        dropped = batch.copy()
        dropped[:, : self.candidate_count] *= mask.astype(np.float32)
        dropped[:, self.candidate_count :] = summary_features(dropped[:, : self.candidate_count])
        return dropped


def summary_features(candidate_scores: np.ndarray) -> np.ndarray:
    return np.stack(
        [candidate_scores.mean(axis=1), candidate_scores.max(axis=1), candidate_scores.std(axis=1)],
        axis=1,
    ).astype(np.float32)


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    config: LearnedGateConfig,
    input_dim: int,
) -> tuple[Any, dict[str, Any], str]:
    torch, nn, DataLoader, TensorDataset = require_torch()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = resolve_device(torch, config.device)
    model = nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, config.d_hidden),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(config.d_hidden, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y[:, None])),
        batch_size=config.batch_size,
        shuffle=True,
    )
    dropout = FeatureDropout(input_dim - EXTRA_FEATURE_COUNT, config.source_dropout, config.seed)
    losses = []
    pos_weight = torch.tensor([(len(train_y) - float(train_y.sum())) / max(float(train_y.sum()), 1.0)], device=device)
    for _epoch in range(config.epochs):
        losses.append(train_epoch(model, loader, optimizer, dropout, pos_weight, device))
    history = {"train_loss": [round(value, 6) for value in losses], "device": device, "input_dim": input_dim}
    return model, history, device


def train_epoch(model: Any, loader: Any, optimizer: Any, dropout: FeatureDropout, pos_weight: Any, device: str) -> float:
    torch, _, _, _ = require_torch()
    model.train()
    losses: list[float] = []
    for batch_x, batch_y in loader:
        values = dropout.apply(batch_x.numpy())
        x = torch.from_numpy(values).to(device)
        y = batch_y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def resolve_device(torch, requested: str | None) -> str:
    if requested:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_periods(periods: Sequence[str], eval_window: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(periods) <= eval_window:
        raise ValueError(f"need more periods than eval_window={eval_window}, got {len(periods)}")
    return tuple(periods[:-eval_window]), tuple(periods[-eval_window:])


def base_events(bundle: Any, candidates: Sequence[str], periods: Sequence[str]) -> list[RankingEvent]:
    rows = []
    for name in candidates:
        rows.extend(event for event in bundle.events_by_name[name] if event.period in set(periods))
    return rows


def run(config: LearnedGateConfig) -> dict[str, Any]:
    stage11, gate_config = stage11_config(config)
    bundle = stage11.build_candidates(gate_config)
    candidates = tuple(name for name in DEFAULT_CANDIDATES if name in bundle.events_by_name)
    periods = candidate_periods(bundle, candidates)
    train_periods, eval_periods = split_periods(periods, config.eval_window)
    train_x, train_y = build_examples(bundle, candidates, train_periods)
    model, history, device = train_model(train_x, train_y, config, len(candidates) + EXTRA_FEATURE_COUNT)
    learned_events = build_period_rankings(model, bundle, candidates, eval_periods, device)
    events = [*base_events(bundle, candidates, eval_periods), *learned_events]
    current = {name: list(bundle.current_by_name[name][:20]) for name in candidates}
    current["learned_source_gate"] = list(build_current_ranking(model, bundle, candidates, device)[:20])
    payload = {
        "config": report_config(config),
        "history": history,
        "split": {"train_period_count": len(train_periods), "eval_period_count": len(eval_periods)},
        "reports": {
            "full": ranking_report(events, cuts=(5, 8, 12, 20), baseline_name="gpt_data"),
            "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name="gpt_data"),
            "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name="gpt_data"),
            "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name="gpt_data"),
        },
        "current_prediction": current,
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.output_dir / "stage12_learned_source_gate_report.json", payload)
    (config.output_dir / "stage12_learned_source_gate_summary.md").write_text(markdown_report(payload), encoding="utf-8")
    return payload


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage12 Learned Source Gate", ""]
    lines.append(f"train_period_count: {payload['split']['train_period_count']}")
    lines.append(f"eval_period_count: {payload['split']['eval_period_count']}")
    lines.append("")
    lines.append("| model | top5 | top8 | top12 | top20 |")
    lines.append("|---|---:|---:|---:|---:|")
    summary = payload["reports"]["last240"]["summary"]
    rows = sorted(summary.items(), key=lambda item: item[1]["top20"]["avg"], reverse=True)
    for name, metrics in rows:
        lines.append(
            f"| {name} | {metrics['top5']['avg']} | {metrics['top8']['avg']} | {metrics['top12']['avg']} | {metrics['top20']['avg']} |"
        )
    lines.append("")
    return "\n".join(lines)


def report_config(config: LearnedGateConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "gpt_checkpoint": str(config.gpt_checkpoint),
        "in_context_checkpoint": str(config.in_context_checkpoint),
        "history_limit": config.history_limit,
        "eval_window": config.eval_window,
        "source_dropout": config.source_dropout,
        "seed": config.seed,
    }


def parse_args(argv: list[str] | None = None) -> LearnedGateConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--gpt-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v8_native_token_retrieval_20260516_train" / "t5_struct_native_ret_sorted_s20260516" / "stage1_lottery_gpt_model.pt")
    parser.add_argument("--in-context-checkpoint", type=Path, default=ROOT / "reports" / "experiments" / "v12_in_context_table_20260516" / "t11_support64_e12" / "stage8_in_context_model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "v20_learned_source_gate_20260516")
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--history-limit", type=int, default=480)
    parser.add_argument("--eval-window", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--native-data-source-names", default="short_frequency,medium_frequency,omission,repeat_neighbor")
    parser.add_argument("--d-hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--source-dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args(argv)
    return LearnedGateConfig(
        config_path=args.config,
        gpt_checkpoint=args.gpt_checkpoint,
        in_context_checkpoint=args.in_context_checkpoint,
        output_dir=args.output_dir,
        source_top_k=args.source_top_k,
        history_limit=args.history_limit,
        eval_window=args.eval_window,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        native_data_source_names=args.native_data_source_names,
        d_hidden=args.d_hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        source_dropout=args.source_dropout,
        seed=args.seed,
        device=args.device,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
