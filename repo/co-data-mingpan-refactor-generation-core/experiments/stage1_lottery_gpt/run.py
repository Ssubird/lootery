"""Train a decoder-only causal LotteryGPT model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.input_output import format_model_output
from co_data_mingpan.models.lottery_gpt import (
    DEFAULT_CONTRASTIVE_MARGIN,
    DEFAULT_NATIVE_DATA_SOURCES,
    DRAW_PATCH_DIM,
    LotteryGPTConfig,
    NUMBER_COVARIATE_DIM,
    STRUCTURAL_FEATURE_DIM,
    STRUCTURAL_PROMPT_TOKEN_COUNT,
    build_gpt_dataset,
    current_native_data_rankings,
    current_number_covariate_matrix,
    current_retrieval_rankings,
    current_structural_feature_vector,
    decode_ranking,
    draw_patch_prompt_matrix,
    encode_prompt,
    generate_next_draw,
    load_experiment_memory_rankings,
    native_data_rankings_by_period,
    parse_native_data_source_names,
    predict_set_probabilities,
    ranking_from_set_probabilities,
    retrieval_rankings_by_period,
    save_checkpoint,
    train_lottery_gpt,
    validation_report,
)
from co_data_mingpan.models.source_conditioning import (
    DEFAULT_CONDITIONING_SOURCES,
    current_source_rankings,
    source_coverage_report,
    source_rankings_by_period,
)
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan
from co_data_mingpan.sampler.ticket_sampler import probabilities_from_ranking
from co_data_mingpan.fusion.source_set import build_runtime_source_set


@dataclass(frozen=True)
class Stage1Options:
    config_path: str
    context_draws: int
    epochs: int
    profile: str
    output_dir: Path
    validation_fraction: float
    multiplier: int
    temperature: float
    top_k: int
    top_p: float
    decode_mode: str
    hybrid_set_weight: float
    device: str | None
    ffn_type: str
    moe_num_experts: int
    moe_top_k: int
    moe_load_balance_weight: float
    target_order: str
    set_loss_weight: float
    contrastive_loss_weight: float
    contrastive_margin: float
    position_encoding: str
    use_source_tokens: bool
    use_structural_features: bool
    use_structural_tokens: bool
    use_native_data_tokens: bool
    use_number_covariates: bool
    number_feature_weight: float
    use_draw_patch: bool
    native_data_source_names_raw: str | None
    retrieval_count: int
    retrieval_top_k: int
    source_names_raw: str | None
    source_top_k: int
    use_experiment_memory_tokens: bool
    experiment_memory_path: str | None
    experiment_memory_top_k: int
    seed: int


@dataclass(frozen=True)
class SourceContext:
    names: tuple[str, ...]
    native_names: tuple[str, ...]
    mapping: dict[str, tuple[tuple[int, ...], ...]]
    feature_mapping: dict[str, tuple[tuple[int, ...], ...]]
    current_rankings: tuple[tuple[int, ...], ...] | None
    token_source_count: int
    experiment_memory_metadata: dict[str, object] | None
    experiment_memory_source_count: int


@dataclass(frozen=True)
class RetrievalContext:
    mapping: dict[str, tuple[tuple[int, ...], ...]]
    current_rankings: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class PredictionContext:
    rows: list[object]
    model: object
    history: dict[str, object]
    model_config: LotteryGPTConfig
    source_context: SourceContext
    retrieval_context: RetrievalContext
    options: Stage1Options


def profile_config(options: Stage1Options, source_count: int) -> LotteryGPTConfig:
    structural_tokens = STRUCTURAL_PROMPT_TOKEN_COUNT if options.use_structural_tokens else 0
    retrieval_tokens = max(0, options.retrieval_count) * (max(0, options.retrieval_top_k) + 2)
    block_size = 1 + options.context_draws * (22 + structural_tokens) + source_count * (options.source_top_k + 2)
    block_size = block_size + retrieval_tokens + 1 + 20 + 1
    common = {
        "context_draws": options.context_draws,
        "block_size": block_size,
        "epochs": options.epochs,
        "ffn_type": options.ffn_type,
        "moe_num_experts": options.moe_num_experts,
        "moe_top_k": options.moe_top_k,
        "moe_load_balance_weight": options.moe_load_balance_weight,
        "target_order": options.target_order,
        "source_top_k": options.source_top_k,
        "set_loss_weight": options.set_loss_weight,
        "contrastive_loss_weight": options.contrastive_loss_weight,
        "contrastive_margin": options.contrastive_margin,
        "feature_dim": STRUCTURAL_FEATURE_DIM if options.use_structural_features else 0,
        "number_feature_dim": NUMBER_COVARIATE_DIM if options.use_number_covariates else 0,
        "number_feature_weight": options.number_feature_weight,
        "draw_patch_dim": DRAW_PATCH_DIM if options.use_draw_patch else 0,
        "use_structural_tokens": options.use_structural_tokens,
        "native_data_source_names": native_data_names(options),
        "retrieval_count": options.retrieval_count,
        "retrieval_top_k": options.retrieval_top_k,
        "position_encoding": options.position_encoding,
        "seed": options.seed,
    }
    profile = options.profile.lower().strip()
    if profile == "tiny":
        return LotteryGPTConfig(d_model=96, n_layers=3, n_heads=4, dim_feedforward=256, **common)
    if profile == "large":
        return LotteryGPTConfig(d_model=192, n_layers=6, n_heads=6, dim_feedforward=768, batch_size=24, **common)
    if profile != "balanced":
        raise ValueError("profile must be tiny, balanced, or large")
    return LotteryGPTConfig(d_model=128, n_layers=4, n_heads=4, dim_feedforward=512, **common)


def run(options: Stage1Options) -> dict[str, object]:
    config = load_config(options.config_path)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    source_context = build_source_context(config, options)
    retrieval_context = build_retrieval_context(rows, options)
    model_config = profile_config(options, source_context.token_source_count)
    dataset = build_gpt_dataset(
        rows,
        model_config,
        source_rankings_by_period=source_token_mapping(source_context, options),
        feature_rankings_by_period=feature_mapping(source_context, options),
        number_feature_rankings_by_period=number_feature_mapping(source_context, options),
        retrieval_rankings_by_period=retrieval_context.mapping,
    )
    options.output_dir.mkdir(parents=True, exist_ok=True)
    model, history = train_lottery_gpt(
        dataset,
        model_config,
        validation_fraction=options.validation_fraction,
        device=options.device,
    )
    history["source_conditioning"] = _source_coverage(source_context, dataset.periods)
    history["source_token_conditioning"] = bool(options.use_source_tokens)
    history["structural_feature_conditioning"] = bool(options.use_structural_features)
    history["structural_token_conditioning"] = bool(options.use_structural_tokens)
    history["number_covariate_conditioning"] = bool(options.use_number_covariates)
    history["draw_patch_conditioning"] = bool(options.use_draw_patch)
    history["retrieval_conditioning"] = retrieval_coverage(retrieval_context, dataset.periods)
    prediction_context = PredictionContext(rows, model, history, model_config, source_context, retrieval_context, options)
    payload = build_prediction_payload(prediction_context)
    report = validation_report(
        model,
        rows,
        dataset,
        history=history,
        temperature=options.temperature,
        top_k=options.top_k,
        top_p=options.top_p,
        decode_mode=options.decode_mode,
        hybrid_set_weight=options.hybrid_set_weight,
        source_rankings_by_period=source_token_mapping(source_context, options),
        retrieval_rankings_by_period=retrieval_context.mapping,
    )
    return write_outputs(prediction_context, payload, report)


def build_source_context(config, options: Stage1Options) -> SourceContext:
    names = parse_source_names(options.source_names_raw)
    native_names = native_data_names(options)
    external_mapping, external_current = external_source_context(config, options, names)
    native_mapping, native_current = native_source_context(options, native_names)
    memory_mapping, memory_current, memory_metadata, memory_source_count = experiment_memory_context(options)
    prompt_mapping = merge_period_rankings(external_mapping if options.use_source_tokens else {}, native_mapping, memory_mapping)
    prompt_current = tuple([*(external_current if options.use_source_tokens else ()), *native_current, *memory_current])
    feature_map = external_mapping if options.use_structural_features else {}
    token_count = (len(names) if options.use_source_tokens else 0) + len(native_names) + int(memory_source_count)
    return SourceContext(
        names,
        native_names,
        prompt_mapping,
        feature_map,
        prompt_current or None,
        token_count,
        memory_metadata,
        memory_source_count,
    )


def native_data_names(options: Stage1Options) -> tuple[str, ...]:
    if not options.use_native_data_tokens:
        return ()
    return parse_native_data_source_names(options.native_data_source_names_raw)


def external_source_context(config, options: Stage1Options, names: Sequence[str]):
    if not options.use_source_tokens and not options.use_structural_features:
        return {}, ()
    source_set = build_runtime_source_set(config)
    mapping = source_rankings_by_period(source_set.historical, names, top_k=options.source_top_k)
    current = current_source_rankings(source_set, names, top_k=options.source_top_k)
    return mapping, current


def native_source_context(options: Stage1Options, names: Sequence[str]):
    if not names:
        return {}, ()
    rows = read_json(load_config(options.config_path).paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    mapping = native_data_rankings_by_period(rows, names, top_k=options.source_top_k)
    current = current_native_data_rankings(rows, names, top_k=options.source_top_k)
    return mapping, current


def experiment_memory_context(options: Stage1Options):
    if not options.use_experiment_memory_tokens:
        return {}, (), None, 0
    if not options.experiment_memory_path:
        raise ValueError("--experiment-memory-path is required when --use-experiment-memory-tokens is set")
    mapping, current, metadata = load_experiment_memory_rankings(
        Path(options.experiment_memory_path),
        top_k=options.experiment_memory_top_k,
    )
    source_count = int(metadata.get("source_count", 0))
    if source_count <= 0:
        raise ValueError("experiment memory must contain at least one source")
    return mapping, current, metadata, source_count


def merge_period_rankings(*mappings) -> dict[str, tuple[tuple[int, ...], ...]]:
    periods = sorted({period for mapping in mappings for period in mapping}, key=str)
    return {period: tuple(row for mapping in mappings for row in mapping.get(period, ())) for period in periods}


def source_token_mapping(source_context: SourceContext, options: Stage1Options) -> dict[str, tuple[tuple[int, ...], ...]]:
    _ = options
    return source_context.mapping if source_context.token_source_count > 0 else {}


def feature_mapping(source_context: SourceContext, options: Stage1Options) -> dict[str, tuple[tuple[int, ...], ...]]:
    return source_context.feature_mapping if options.use_structural_features else {}


def number_feature_mapping(source_context: SourceContext, options: Stage1Options) -> dict[str, tuple[tuple[int, ...], ...]]:
    return source_context.mapping if options.use_number_covariates else {}


def build_retrieval_context(rows: Sequence[object], options: Stage1Options) -> RetrievalContext:
    if options.retrieval_count <= 0:
        return RetrievalContext(mapping={}, current_rankings=())
    mapping = retrieval_rankings_by_period(
        rows,
        context_draws=options.context_draws,
        retrieval_count=options.retrieval_count,
        retrieval_top_k=options.retrieval_top_k,
    )
    current = current_retrieval_rankings(
        rows,
        context_draws=options.context_draws,
        retrieval_count=options.retrieval_count,
        retrieval_top_k=options.retrieval_top_k,
    )
    return RetrievalContext(mapping=mapping, current_rankings=current)


def retrieval_coverage(context: RetrievalContext, periods: Sequence[str]) -> dict[str, object] | None:
    if not context.mapping:
        return None
    return source_coverage_report(context.mapping, periods)


def parse_source_names(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_CONDITIONING_SOURCES
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _source_coverage(source_context: SourceContext, periods: Sequence[str]) -> dict[str, object] | None:
    if source_context.token_source_count <= 0 and not source_context.mapping:
        return None
    mapping = source_context.mapping or source_context.feature_mapping
    return source_coverage_report(mapping, periods)


def build_prediction_payload(context: PredictionContext) -> dict[str, object]:
    settled = settled_rows(context.rows)
    prompt_rows = settled[-context.options.context_draws :]
    prompt = encode_prompt(
        [row_numbers(row) for row in prompt_rows],
        source_rankings=context.source_context.current_rankings,
        source_top_k=context.model_config.source_top_k,
        use_structural_tokens=context.model_config.use_structural_tokens,
        retrieval_rankings=context.retrieval_context.current_rankings,
        retrieval_top_k=context.model_config.retrieval_top_k,
    )
    feature_vector = current_feature_vector(context)
    patch_features = current_draw_patch_features(context, prompt, prompt_rows)
    generated = generate_next_draw(
        context.model,
        prompt,
        feature_vector=feature_vector,
        draw_patch_features=patch_features,
        seed=context.model_config.seed,
        temperature=context.options.temperature,
        top_k=context.options.top_k,
        top_p=context.options.top_p,
    )
    number_features = current_number_features(context)
    set_probabilities = predict_set_probabilities(
        context.model,
        prompt,
        feature_vector=feature_vector,
        draw_patch_features=patch_features,
        number_features=number_features,
    )
    ar_ranking = list(generated["generated_order"])
    set_ranking = ranking_from_set_probabilities(set_probabilities)
    ranking = decode_ranking(
        ar_ranking,
        set_ranking,
        set_probabilities,
        decode_mode=context.options.decode_mode,
        hybrid_set_weight=context.options.hybrid_set_weight,
    )
    probabilities = probabilities_from_ranking(ranking)
    play_plan = build_default_play_plan(
        probabilities,
        config=PlayPlanConfig(multiplier=context.options.multiplier, single_count=10, candidate_count=2500),
    )
    payload = format_model_output(
        probabilities,
        ranking,
        tickets=play_plan,
        metadata=metadata(context, prompt_rows, generated),
    )
    payload["lottery_gpt_decode"] = {
        "decode_mode": context.options.decode_mode,
        "hybrid_set_weight": context.options.hybrid_set_weight,
        "ar_top20": list(ar_ranking[:20]),
        "set_top20": list(set_ranking[:20]),
        "final_top20": list(ranking[:20]),
        "set_prob_top20": [
            {"number": int(number), "probability": round(float(set_probabilities[int(number) - 1]), 8)}
            for number in set_ranking[:20]
        ],
    }
    payload["history"] = context.history
    return payload


def metadata(context: PredictionContext, prompt_rows, generated) -> dict[str, object]:
    options = context.options
    return {
        "model": context.history.get("model", "LotteryGPT-Causal-v1-set-source"),
        "profile": options.profile,
        "context_draws": options.context_draws,
        "ffn_type": options.ffn_type,
        "moe_num_experts": options.moe_num_experts,
        "moe_top_k": options.moe_top_k,
        "moe_load_balance_weight": options.moe_load_balance_weight,
        "target_order": options.target_order,
        "set_loss_weight": options.set_loss_weight,
        "contrastive_loss_weight": options.contrastive_loss_weight,
        "contrastive_margin": options.contrastive_margin,
        "position_encoding": options.position_encoding,
        "use_source_tokens": options.use_source_tokens,
        "use_structural_features": options.use_structural_features,
        "use_structural_tokens": options.use_structural_tokens,
        "use_native_data_tokens": options.use_native_data_tokens,
        "use_number_covariates": options.use_number_covariates,
        "number_feature_weight": options.number_feature_weight,
        "use_draw_patch": options.use_draw_patch,
        "native_data_source_names": list(context.source_context.native_names),
        "retrieval_count": options.retrieval_count,
        "retrieval_top_k": options.retrieval_top_k,
        "source_names": list(context.source_context.names),
        "source_top_k": options.source_top_k,
        "use_experiment_memory_tokens": options.use_experiment_memory_tokens,
        "experiment_memory_path": options.experiment_memory_path,
        "experiment_memory_top_k": options.experiment_memory_top_k,
        "experiment_memory_metadata": context.source_context.experiment_memory_metadata,
        "input_periods": [str(row.get("period")) for row in prompt_rows],
        "input_draws": [list(row_numbers(row)) for row in prompt_rows],
        "generated_order": list(generated["generated_order"]),
        "history_best_val_loss": context.history.get("best_val_loss"),
        "temperature": options.temperature,
        "top_k": options.top_k,
        "top_p": options.top_p,
        "decode_mode": options.decode_mode,
        "hybrid_set_weight": options.hybrid_set_weight,
    }


def current_feature_vector(context: PredictionContext):
    if int(context.model_config.feature_dim) <= 0:
        return None
    return current_structural_feature_vector(
        context.rows,
        source_rankings=context.source_context.current_rankings,
    )


def current_number_features(context: PredictionContext):
    if int(context.model_config.number_feature_dim) <= 0:
        return None
    return current_number_covariate_matrix(
        context.rows,
        source_rankings=context.source_context.current_rankings,
    )


def current_draw_patch_features(context: PredictionContext, prompt, prompt_rows):
    if int(context.model_config.draw_patch_dim) <= 0:
        return None
    return draw_patch_prompt_matrix(
        prompt,
        [row_numbers(row) for row in prompt_rows],
        block_size=context.model_config.block_size,
    )


def write_outputs(context: PredictionContext, payload, report) -> dict[str, object]:
    json_path = context.options.output_dir / "stage1_lottery_gpt_prediction.json"
    validation_path = context.options.output_dir / "stage1_lottery_gpt_validation_report.json"
    ckpt_path = context.options.output_dir / "stage1_lottery_gpt_model.pt"
    write_json(json_path, payload)
    write_json(validation_path, report)
    save_checkpoint(ckpt_path, context.model, context.history)
    return {
        "json": str(json_path),
        "validation_report": str(validation_path),
        "checkpoint": str(ckpt_path),
        "top20": payload["top20"],
        "validation_summary": report["summary"],
    }


def options_from_args(args: argparse.Namespace) -> Stage1Options:
    return Stage1Options(
        config_path=args.config,
        context_draws=args.context_draws,
        epochs=args.epochs,
        profile=args.profile,
        output_dir=args.output_dir,
        validation_fraction=args.validation_fraction,
        multiplier=args.multiplier,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        decode_mode=args.decode_mode,
        hybrid_set_weight=args.hybrid_set_weight,
        device=args.device,
        ffn_type=args.ffn_type,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_load_balance_weight=args.moe_load_balance_weight,
        target_order=args.target_order,
        set_loss_weight=args.set_loss_weight,
        contrastive_loss_weight=args.contrastive_loss_weight,
        contrastive_margin=args.contrastive_margin,
        position_encoding=args.position_encoding,
        use_source_tokens=args.use_source_tokens,
        use_structural_features=args.use_structural_features,
        use_structural_tokens=args.use_structural_tokens,
        use_native_data_tokens=args.use_native_data_tokens,
        use_number_covariates=args.use_number_covariates,
        number_feature_weight=args.number_feature_weight,
        use_draw_patch=args.use_draw_patch,
        native_data_source_names_raw=args.native_data_source_names,
        retrieval_count=args.retrieval_count,
        retrieval_top_k=args.retrieval_top_k,
        source_names_raw=args.source_names,
        source_top_k=args.source_top_k,
        use_experiment_memory_tokens=args.use_experiment_memory_tokens,
        experiment_memory_path=args.experiment_memory_path,
        experiment_memory_top_k=args.experiment_memory_top_k,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--context-draws", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--profile", choices=["tiny", "balanced", "large"], default="balanced")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--decode-mode", choices=["ar", "set", "hybrid"], default="ar")
    parser.add_argument("--hybrid-set-weight", type=float, default=0.55)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--ffn-type", choices=["transformer", "dense", "dense_modern", "moe"], default="transformer")
    parser.add_argument("--moe-num-experts", type=int, default=4)
    parser.add_argument("--moe-top-k", type=int, default=2)
    parser.add_argument("--moe-load-balance-weight", type=float, default=0.0)
    parser.add_argument("--target-order", choices=["sorted", "random", "zone_shuffle", "recent_first"], default="sorted")
    parser.add_argument("--set-loss-weight", type=float, default=0.0)
    parser.add_argument("--contrastive-loss-weight", type=float, default=0.0)
    parser.add_argument("--contrastive-margin", type=float, default=DEFAULT_CONTRASTIVE_MARGIN)
    parser.add_argument("--position-encoding", choices=["learned", "rope"], default="learned")
    parser.add_argument("--use-source-tokens", action="store_true")
    parser.add_argument("--use-structural-features", action="store_true")
    parser.add_argument("--use-structural-tokens", action="store_true")
    parser.add_argument("--use-native-data-tokens", action="store_true")
    parser.add_argument("--use-number-covariates", action="store_true")
    parser.add_argument("--number-feature-weight", type=float, default=1.0)
    parser.add_argument("--use-draw-patch", action="store_true")
    parser.add_argument("--native-data-source-names", default=",".join(DEFAULT_NATIVE_DATA_SOURCES))
    parser.add_argument("--retrieval-count", type=int, default=0)
    parser.add_argument("--retrieval-top-k", type=int, default=20)
    parser.add_argument("--source-names", default=",".join(DEFAULT_CONDITIONING_SOURCES))
    parser.add_argument("--source-top-k", type=int, default=20)
    parser.add_argument("--use-experiment-memory-tokens", action="store_true")
    parser.add_argument("--experiment-memory-path", default=None)
    parser.add_argument("--experiment-memory-top-k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage1_lottery_gpt")
    args = parser.parse_args(argv)
    print(json.dumps(run(options_from_args(args)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
