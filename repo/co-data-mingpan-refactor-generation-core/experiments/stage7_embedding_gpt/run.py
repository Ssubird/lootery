"""Evaluate embedding/set-head LotteryGPT decoding variants."""

from __future__ import annotations

import argparse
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

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt import (
    build_gpt_dataset,
    current_native_data_rankings,
    current_number_covariate_matrix,
    current_retrieval_rankings,
    current_structural_feature_vector,
    draw_patch_prompt_matrix,
    encode_prompt,
    generate_next_draw,
    load_checkpoint,
    native_data_rankings_by_period,
    number_covariate_matrix,
    predict_set_probabilities,
    retrieval_rankings_by_period,
    structural_feature_vector,
)
from co_data_mingpan.models.regime_features import ALL_NUMBERS, RegimeFeatureConfig, RegimeRerankWeights, rank_score, regime_rerank
from co_data_mingpan.models.source_conditioning import DEFAULT_CONDITIONING_SOURCES, current_source_rankings, source_coverage_report, source_rankings_by_period
from co_data_mingpan.sources.source_set import build_source_set


DEFAULT_BLEND_WEIGHTS = (0.25, 0.5, 0.75)


@dataclass(frozen=True)
class EvalConfig:
    source_top_k: int
    temperature: float
    top_k: int
    top_p: float
    validation_fraction: float
    validation_tail_limit: int | None
    blend_weights: tuple[float, ...]


@dataclass(frozen=True)
class RetrievalMaps:
    historical: dict[str, tuple[tuple[int, ...], ...]]
    current: tuple[tuple[int, ...], ...]


def parse_source_names(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_CONDITIONING_SOURCES
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_floats(raw: str | None) -> tuple[float, ...]:
    if not raw:
        return DEFAULT_BLEND_WEIGHTS
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("blend weights must not be empty")
    return values


def checkpoint_prompt_sources(
    model: Any,
    history: Mapping[str, Any],
    source_rankings: Sequence[Sequence[int]] | None,
    *,
    source_top_k: int,
) -> Sequence[Sequence[int]] | None:
    if not source_rankings or not history.get("source_conditioning"):
        return None
    required = 1 + model.config.context_draws * 22 + len(source_rankings) * (source_top_k + 2) + 1 + model.config.target_size + 1
    if not bool(history.get("source_token_conditioning", model.config.block_size >= required)):
        return None
    if model.config.block_size < required:
        raise RuntimeError(f"source-conditioned checkpoint block_size={model.config.block_size} is smaller than required={required}")
    return source_rankings


def set_probability_ranking(probabilities: Sequence[float]) -> tuple[int, ...]:
    values = np.asarray(probabilities, dtype=np.float64)
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-float(values[number - 1]), number)))


def blend_ranking(generated: Sequence[int], set_probabilities: Sequence[float], *, set_weight: float) -> tuple[int, ...]:
    set_scores = normalize(np.asarray(set_probabilities, dtype=np.float64))
    gen_scores = normalize(rank_score(generated))
    weight = float(set_weight)
    final = (1.0 - weight) * gen_scores + weight * set_scores
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-float(final[number - 1]), number)))


def normalize(values: np.ndarray) -> np.ndarray:
    low = float(values.min()) if values.size else 0.0
    high = float(values.max()) if values.size else 0.0
    if high <= low + 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / (high - low)


def base_rankings(generated: Sequence[int], set_probs: Sequence[float], blend_weights: Sequence[float]) -> dict[str, tuple[int, ...]]:
    rows = {
        "generated": tuple(int(number) for number in generated),
        "set_head": set_probability_ranking(set_probs),
    }
    for weight in blend_weights:
        label = f"blend_set_{int(round(float(weight) * 100)):02d}"
        rows[label] = blend_ranking(generated, set_probs, set_weight=float(weight))
    return rows


def add_source_reranks(
    rankings: Mapping[str, tuple[int, ...]],
    *,
    history_draws: Sequence[Sequence[int]],
    source_rankings: Sequence[Sequence[int]] | None,
    regime_config: RegimeFeatureConfig,
) -> dict[str, tuple[int, ...]]:
    result = dict(rankings)
    weights = RegimeRerankWeights(
        base=1.0,
        source=1.25,
        short_momentum=0.0,
        mean_reversion=0.0,
        omission=0.0,
        zone_balance=0.0,
        last_draw_neighbor=0.0,
    )
    for name, ranking in rankings.items():
        reranked, _diag = regime_rerank(
            ranking,
            history_draws,
            source_rankings=source_rankings,
            config=regime_config,
            weights=weights,
        )
        result[f"{name}_source"] = reranked
    result.update(hybrid_rankings(result))
    return result


def hybrid_rankings(rankings: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    generated = rankings.get("generated_source")
    if not generated:
        return {}
    result: dict[str, tuple[int, ...]] = {}
    candidates = {
        "set": rankings.get("set_head_source"),
        "blend50": rankings.get("blend_set_50_source"),
        "blend75": rankings.get("blend_set_75_source"),
    }
    for label, ranking in candidates.items():
        if not ranking:
            continue
        result[f"hybrid5_{label}_generated"] = merge_front(ranking, generated, front_size=5)
        result[f"hybrid8_{label}_generated"] = merge_front(ranking, generated, front_size=8)
    return result


def merge_front(front: Sequence[int], back: Sequence[int], *, front_size: int) -> tuple[int, ...]:
    values: list[int] = []
    seen: set[int] = set()
    for number in [*front[:front_size], *back, *ALL_NUMBERS]:
        value = int(number)
        if value not in seen:
            values.append(value)
            seen.add(value)
    return tuple(values)


def build_events(
    *,
    rows: Sequence[Mapping[str, Any]],
    checkpoint: Path,
    source_mapping: Mapping[str, Sequence[Sequence[int]]],
    config: EvalConfig,
    regime_config: RegimeFeatureConfig,
) -> tuple[list[RankingEvent], dict[str, Any], Mapping[str, Sequence[Sequence[int]]]]:
    model, history = load_checkpoint(checkpoint)
    retrieval_maps = build_retrieval_maps(rows, model)
    prompt_sources = combined_source_mapping(rows, source_mapping, model, history, source_top_k=config.source_top_k)
    dataset_sources = prompt_sources if checkpoint_uses_prompt_sources(model, history) else {}
    dataset = build_gpt_dataset(
        rows,
        model.config,
        feature_rankings_by_period=source_mapping,
        number_feature_rankings_by_period=prompt_sources,
        source_rankings_by_period=dataset_sources,
        retrieval_rankings_by_period=retrieval_maps.historical,
    )
    start_index = validation_start(
        dataset=dataset,
        history=history,
        validation_fraction=config.validation_fraction,
        tail_limit=config.validation_tail_limit,
    )
    settled = settled_rows(rows)
    events: list[RankingEvent] = []
    for sample_index in range(start_index, len(dataset)):
        events.extend(
            sample_events(
                model=model,
                history=history,
                settled=settled,
                prompt_source_mapping=prompt_sources,
                source_mapping=source_mapping,
                config=config,
                regime_config=regime_config,
                retrieval_mapping=retrieval_maps.historical,
                sample_index=sample_index,
            )
        )
    split = {"train_size": int(history.get("train_size") or 0), "validation_start": start_index, "dataset_size": len(dataset)}
    return events, split, prompt_sources


def checkpoint_uses_prompt_sources(model: Any, history: Mapping[str, Any]) -> bool:
    if tuple(getattr(model.config, "native_data_source_names", ()) or ()):
        return True
    return bool(history.get("source_token_conditioning", False))


def combined_source_mapping(
    rows: Sequence[Mapping[str, Any]],
    external_mapping: Mapping[str, Sequence[Sequence[int]]],
    model: Any,
    history: Mapping[str, Any],
    *,
    source_top_k: int,
) -> dict[str, tuple[tuple[int, ...], ...]]:
    native_names = tuple(getattr(model.config, "native_data_source_names", ()) or ())
    native_mapping = native_data_rankings_by_period(rows, native_names, top_k=source_top_k) if native_names else {}
    external = external_mapping if bool(history.get("source_token_conditioning", False)) else {}
    return merge_period_rankings(external, native_mapping)


def merge_period_rankings(*mappings) -> dict[str, tuple[tuple[int, ...], ...]]:
    periods = sorted({period for mapping in mappings for period in mapping}, key=str)
    return {period: tuple(row for mapping in mappings for row in mapping.get(period, ())) for period in periods}


def build_retrieval_maps(rows: Sequence[Mapping[str, Any]], model: Any) -> RetrievalMaps:
    if int(model.config.retrieval_count) <= 0:
        return RetrievalMaps(historical={}, current=())
    historical = retrieval_rankings_by_period(
        rows,
        context_draws=model.config.context_draws,
        retrieval_count=model.config.retrieval_count,
        retrieval_top_k=model.config.retrieval_top_k,
    )
    current = current_retrieval_rankings(
        rows,
        context_draws=model.config.context_draws,
        retrieval_count=model.config.retrieval_count,
        retrieval_top_k=model.config.retrieval_top_k,
    )
    return RetrievalMaps(historical=historical, current=current)


def validation_start(
    *,
    dataset: Any,
    history: Mapping[str, Any],
    validation_fraction: float,
    tail_limit: int | None,
) -> int:
    train_size = int(history.get("train_size") or len(dataset) - max(1, int(round(len(dataset) * validation_fraction))))
    if tail_limit is None:
        return train_size
    return max(train_size, len(dataset) - int(tail_limit))


def sample_events(
    *,
    model: Any,
    history: Mapping[str, Any],
    settled: Sequence[Mapping[str, Any]],
    prompt_source_mapping: Mapping[str, Sequence[Sequence[int]]],
    source_mapping: Mapping[str, Sequence[Sequence[int]]],
    config: EvalConfig,
    regime_config: RegimeFeatureConfig,
    retrieval_mapping: Mapping[str, Sequence[Sequence[int]]],
    sample_index: int,
) -> list[RankingEvent]:
    target_index = model.config.context_draws + sample_index
    period = str(settled[target_index].get("period"))
    context_rows = settled[target_index - model.config.context_draws : target_index]
    history_draws = [row_numbers(row) for row in settled[:target_index]]
    source_rankings = source_mapping.get(period)
    prompt_rankings = prompt_source_mapping.get(period)
    retrieval_rankings = retrieval_mapping.get(period)
    prompt = encode_prompt(
        [row_numbers(row) for row in context_rows],
        source_rankings=checkpoint_prompt_sources(model, history, prompt_rankings, source_top_k=config.source_top_k),
        source_top_k=config.source_top_k,
        use_structural_tokens=model.config.use_structural_tokens,
        retrieval_rankings=retrieval_rankings,
        retrieval_top_k=model.config.retrieval_top_k,
    )
    generated = generate_next_draw(
        model,
        prompt,
        feature_vector=feature_vector(model, settled, target_index, source_rankings),
        draw_patch_features=draw_patch_features(model, prompt, context_rows),
        seed=model.config.seed + sample_index,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
    )
    set_probs = predict_set_probabilities(
        model,
        prompt,
        feature_vector=feature_vector(model, settled, target_index, source_rankings),
        draw_patch_features=draw_patch_features(model, prompt, context_rows),
        number_features=number_features(model, settled, target_index, prompt_rankings),
    )
    rankings = base_rankings(generated["generated_order"], set_probs, config.blend_weights)
    ranked = add_source_reranks(rankings, history_draws=history_draws, source_rankings=source_rankings, regime_config=regime_config)
    actual = frozenset(row_numbers(settled[target_index]))
    return [RankingEvent(period, name, tuple(values), actual) for name, values in ranked.items()]


def current_prediction(
    *,
    rows: Sequence[Mapping[str, Any]],
    checkpoint: Path,
    current_sources: Sequence[Sequence[int]] | None,
    config: EvalConfig,
    regime_config: RegimeFeatureConfig,
) -> dict[str, Any]:
    model, history = load_checkpoint(checkpoint)
    retrieval_maps = build_retrieval_maps(rows, model)
    prompt_sources = combined_current_sources(rows, current_sources, model, history, source_top_k=config.source_top_k)
    settled = settled_rows(rows)
    context_rows = settled[-model.config.context_draws :]
    prompt = encode_prompt(
        [row_numbers(row) for row in context_rows],
        source_rankings=checkpoint_prompt_sources(model, history, prompt_sources, source_top_k=config.source_top_k),
        source_top_k=config.source_top_k,
        use_structural_tokens=model.config.use_structural_tokens,
        retrieval_rankings=retrieval_maps.current,
        retrieval_top_k=model.config.retrieval_top_k,
    )
    current_features = current_feature_vector(model, rows, current_sources)
    current_number_features = current_number_feature_vector(model, rows, prompt_sources)
    current_patches = draw_patch_features(model, prompt, context_rows)
    generated = generate_next_draw(
        model,
        prompt,
        feature_vector=current_features,
        draw_patch_features=current_patches,
        seed=model.config.seed,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
    )
    set_probs = predict_set_probabilities(
        model,
        prompt,
        feature_vector=current_features,
        draw_patch_features=current_patches,
        number_features=current_number_features,
    )
    rankings = base_rankings(generated["generated_order"], set_probs, config.blend_weights)
    ranked = add_source_reranks(
        rankings,
        history_draws=[row_numbers(row) for row in settled],
        source_rankings=current_sources,
        regime_config=regime_config,
    )
    return {name: list(values[:20]) for name, values in sorted(ranked.items())}


def combined_current_sources(
    rows: Sequence[Mapping[str, Any]],
    external_sources: Sequence[Sequence[int]] | None,
    model: Any,
    history: Mapping[str, Any],
    *,
    source_top_k: int,
) -> tuple[tuple[int, ...], ...]:
    native_names = tuple(getattr(model.config, "native_data_source_names", ()) or ())
    native = current_native_data_rankings(rows, native_names, top_k=source_top_k) if native_names else ()
    external = external_sources if bool(history.get("source_token_conditioning", False)) else ()
    return tuple([*(external or ()), *native])


def feature_vector(
    model: Any,
    settled: Sequence[Mapping[str, Any]],
    target_index: int,
    source_rankings: Sequence[Sequence[int]] | None,
):
    if int(model.config.feature_dim) <= 0:
        return None
    return structural_feature_vector(settled, target_index, source_rankings=source_rankings)


def number_features(
    model: Any,
    settled: Sequence[Mapping[str, Any]],
    target_index: int,
    source_rankings: Sequence[Sequence[int]] | None,
):
    if int(model.config.number_feature_dim) <= 0:
        return None
    return number_covariate_matrix(settled, target_index, source_rankings=source_rankings)


def draw_patch_features(model: Any, prompt, context_rows: Sequence[Mapping[str, Any]]):
    if int(model.config.draw_patch_dim) <= 0:
        return None
    return draw_patch_prompt_matrix(
        prompt,
        [row_numbers(row) for row in context_rows],
        block_size=model.config.block_size,
    )


def current_feature_vector(model: Any, rows: Sequence[Mapping[str, Any]], current_sources: Sequence[Sequence[int]] | None):
    if int(model.config.feature_dim) <= 0:
        return None
    return current_structural_feature_vector(rows, source_rankings=current_sources)


def current_number_feature_vector(model: Any, rows: Sequence[Mapping[str, Any]], current_sources: Sequence[Sequence[int]] | None):
    if int(model.config.number_feature_dim) <= 0:
        return None
    return current_number_covariate_matrix(rows, source_rankings=current_sources)


def run(args: argparse.Namespace) -> dict[str, Any]:
    app_config = load_config(args.config)
    rows = read_json(app_config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    source_names = parse_source_names(args.source_names)
    source_set = build_source_set(app_config)
    source_mapping = source_rankings_by_period(source_set.historical, source_names, top_k=args.source_top_k)
    eval_config = EvalConfig(
        source_top_k=args.source_top_k,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        validation_fraction=args.validation_fraction,
        validation_tail_limit=args.validation_tail_limit,
        blend_weights=parse_floats(args.blend_weights),
    )
    regime_config = RegimeFeatureConfig(source_cut=args.source_top_k)
    events, split, coverage_mapping = build_events(
        rows=rows,
        checkpoint=args.checkpoint,
        source_mapping=source_mapping,
        config=eval_config,
        regime_config=regime_config,
    )
    periods = sorted({event.period for event in events}, key=int)
    payload = {
        "config": {**eval_config.__dict__, "checkpoint": str(args.checkpoint), "source_names": list(source_names)},
        "split": split,
        "source_coverage": source_coverage_report(coverage_mapping, periods),
        "reports": {
            "full": ranking_report(events, cuts=(5, 8, 12, 20), baseline_name="generated"),
            "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name="generated"),
            "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name="generated"),
            "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name="generated"),
        },
        "current_prediction": current_prediction(
            rows=rows,
            checkpoint=args.checkpoint,
            current_sources=current_source_rankings(source_set, source_names, top_k=args.source_top_k),
            config=eval_config,
            regime_config=regime_config,
        ),
    }
    write_json(args.output, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--source-names", default=",".join(DEFAULT_CONDITIONING_SOURCES))
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--blend-weights", default="0.25,0.5,0.75")
    args = parser.parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
