"""Evaluate LotteryGPT AR, set-head, and hybrid decode from a trained checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.models.lottery_gpt import build_gpt_dataset, load_checkpoint, validation_report
from experiments.stage1_lottery_gpt import run as stage1


@dataclass(frozen=True)
class EvalContext:
    model: object
    history: dict[str, object]
    rows: list[object]
    dataset: object
    source_context: object
    retrieval_context: object
    options: stage1.Stage1Options
    output_dir: Path
    max_examples: int


def main() -> None:
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir)
    metadata = read_metadata(checkpoint_dir)
    model, history = load_checkpoint(checkpoint_dir / "stage1_lottery_gpt_model.pt", map_location=args.map_location)
    config = load_config(args.config)
    rows = read_rows(config)
    outputs = []
    for mode, weight in decode_jobs(args.modes, args.hybrid_weights):
        options = build_options(args, metadata, mode=mode, weight=weight)
        source_context = stage1.build_source_context(config, options)
        retrieval_context = stage1.build_retrieval_context(rows, options)
        dataset = build_dataset(rows=rows, model_config=model.config, source_context=source_context, retrieval_context=retrieval_context, options=options)
        output_dir = output_path(Path(args.output_root), mode, weight)
        eval_context = EvalContext(model, history, rows, dataset, source_context, retrieval_context, options, output_dir, int(args.max_examples))
        result = evaluate_decode(eval_context)
        outputs.append(result)
        print(json.dumps(result, ensure_ascii=False))
    write_json(Path(args.output_root) / "stage33_decode_summary.json", {"checkpoint_dir": str(checkpoint_dir), "runs": outputs})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, help="Stage1 output directory containing model, prediction and report files.")
    parser.add_argument("--config", default="config/keno8.yaml")
    parser.add_argument("--output-root", default="reports/experiments/v41_stage33_decode_20260517")
    parser.add_argument("--modes", nargs="+", default=["ar", "set", "hybrid"], choices=["ar", "set", "hybrid"])
    parser.add_argument("--hybrid-weights", nargs="+", type=float, default=[0.55])
    parser.add_argument("--map-location", default="cuda")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--max-examples", type=int, default=1000000)
    return parser.parse_args()


def read_metadata(checkpoint_dir: Path) -> dict[str, object]:
    path = checkpoint_dir / "stage1_lottery_gpt_prediction.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload["metadata"])


def read_rows(config):
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    return rows


def decode_jobs(modes: list[str], weights: list[float]) -> list[tuple[str, float]]:
    jobs: list[tuple[str, float]] = []
    for mode in modes:
        if mode == "hybrid":
            jobs.extend(("hybrid", float(weight)) for weight in weights)
            continue
        jobs.append((mode, 0.0))
    return jobs


def build_options(args, metadata: dict[str, object], *, mode: str, weight: float) -> stage1.Stage1Options:
    return stage1.Stage1Options(
        config_path=str(args.config),
        context_draws=int(metadata["context_draws"]),
        epochs=0,
        profile=str(metadata["profile"]),
        output_dir=output_path(Path(args.output_root), mode, weight),
        validation_fraction=float(args.validation_fraction),
        multiplier=int(args.multiplier),
        temperature=float(metadata["temperature"]),
        top_k=int(metadata["top_k"]),
        top_p=float(metadata["top_p"]),
        decode_mode=mode,
        hybrid_set_weight=float(weight),
        device=str(args.map_location),
        ffn_type=str(metadata["ffn_type"]),
        moe_num_experts=int(metadata["moe_num_experts"]),
        moe_top_k=int(metadata["moe_top_k"]),
        moe_load_balance_weight=float(metadata["moe_load_balance_weight"]),
        target_order=str(metadata["target_order"]),
        set_loss_weight=float(metadata["set_loss_weight"]),
        contrastive_loss_weight=float(metadata["contrastive_loss_weight"]),
        contrastive_margin=float(metadata["contrastive_margin"]),
        position_encoding=str(metadata["position_encoding"]),
        use_source_tokens=bool(metadata["use_source_tokens"]),
        use_structural_features=bool(metadata["use_structural_features"]),
        use_structural_tokens=bool(metadata["use_structural_tokens"]),
        use_native_data_tokens=bool(metadata["use_native_data_tokens"]),
        use_number_covariates=bool(metadata["use_number_covariates"]),
        number_feature_weight=float(metadata["number_feature_weight"]),
        use_draw_patch=bool(metadata["use_draw_patch"]),
        native_data_source_names_raw=",".join(metadata["native_data_source_names"]),
        retrieval_count=int(metadata["retrieval_count"]),
        retrieval_top_k=int(metadata["retrieval_top_k"]),
        source_names_raw=",".join(metadata["source_names"]),
        source_top_k=int(metadata["source_top_k"]),
        use_experiment_memory_tokens=bool(metadata.get("use_experiment_memory_tokens", False)),
        experiment_memory_path=metadata.get("experiment_memory_path"),
        experiment_memory_top_k=int(metadata.get("experiment_memory_top_k", 12)),
        seed=20260513,
    )


def output_path(output_root: Path, mode: str, weight: float) -> Path:
    if mode != "hybrid":
        return output_root / mode
    return output_root / f"hybrid_w{int(round(float(weight) * 100)):03d}"


def build_dataset(**kwargs):
    return build_gpt_dataset(
        kwargs["rows"],
        kwargs["model_config"],
        source_rankings_by_period=stage1.source_token_mapping(kwargs["source_context"], kwargs["options"]),
        feature_rankings_by_period=stage1.feature_mapping(kwargs["source_context"], kwargs["options"]),
        number_feature_rankings_by_period=stage1.number_feature_mapping(kwargs["source_context"], kwargs["options"]),
        retrieval_rankings_by_period=kwargs["retrieval_context"].mapping,
    )


def evaluate_decode(context: EvalContext) -> dict[str, object]:
    context.output_dir.mkdir(parents=True, exist_ok=True)
    stage_context = stage1.PredictionContext(
        context.rows,
        context.model,
        context.history,
        context.model.config,
        context.source_context,
        context.retrieval_context,
        context.options,
    )
    payload = stage1.build_prediction_payload(stage_context)
    report = validation_report(
        context.model,
        context.rows,
        context.dataset,
        history=context.history,
        max_examples=context.max_examples,
        temperature=context.options.temperature,
        top_k=context.options.top_k,
        top_p=context.options.top_p,
        decode_mode=context.options.decode_mode,
        hybrid_set_weight=context.options.hybrid_set_weight,
        source_rankings_by_period=stage1.source_token_mapping(context.source_context, context.options),
        retrieval_rankings_by_period=context.retrieval_context.mapping,
    )
    write_json(context.output_dir / "stage1_lottery_gpt_prediction.json", payload)
    write_json(context.output_dir / "stage1_lottery_gpt_validation_report.json", report)
    return summarize_run(context=context, payload=payload, report=report)


def summarize_run(**kwargs) -> dict[str, object]:
    context = kwargs["context"]
    payload = kwargs["payload"]
    report = kwargs["report"]
    options = context.options
    return {
        "decode_mode": options.decode_mode,
        "hybrid_set_weight": options.hybrid_set_weight,
        "output_dir": str(context.output_dir),
        "top20": payload["top20"],
        "summary": report["summary"],
        "prefix5": report["prefix_summary"]["5"],
        "prefix8": report["prefix_summary"]["8"],
        "prefix12": report["prefix_summary"]["12"],
        "prefix20": report["prefix_summary"]["20"],
    }


if __name__ == "__main__":
    main()
