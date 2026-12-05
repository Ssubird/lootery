"""Generation, validation and checkpoint IO for LotteryGPT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt_model import LotteryGPT
from co_data_mingpan.models.lottery_gpt_tokens import (
    DEFAULT_PREFIX_CUTS,
    NUMBER_TOKENS,
    LotteryGPTConfig,
    encode_prompt,
    number_to_token,
    require_torch,
    token_to_number,
)
from co_data_mingpan.models.torch_runtime import (
    default_device,
    load_checkpoint_payload,
    save_checkpoint_payload,
)


def generate_next_draw(
    model: LotteryGPT,
    prompt_tokens: Sequence[int],
    *,
    feature_vector: Sequence[float] | None = None,
    draw_patch_features: Sequence[Sequence[float]] | None = None,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 1.0,
    max_new_tokens: int = 40,
    seed: int = 20260513,
) -> dict[str, Any]:
    torch, _, _, _ = require_torch()
    rng = torch.Generator(device=next(model.parameters()).device)
    rng.manual_seed(int(seed))
    device = next(model.parameters()).device
    generated = list(int(token) for token in prompt_tokens)
    selected: list[int] = []
    steps: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if len(selected) >= model.config.target_size:
                break
            token, probability = _sample_number_token(
                model,
                generated,
                selected,
                feature_vector=feature_vector,
                draw_patch_features=draw_patch_features,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rng=rng,
            )
            number = token_to_number(token)
            selected.append(number)
            generated.append(token)
            steps.append({"token": token, "number": number, "probability": round(probability, 6)})
    return {
        "numbers": tuple(sorted(selected)),
        "generated_order": tuple(selected),
        "tokens": tuple(generated),
        "steps": steps,
    }


def _sample_number_token(
    model: LotteryGPT,
    generated: Sequence[int],
    selected: Sequence[int],
    *,
    feature_vector: Sequence[float] | None,
    draw_patch_features: Sequence[Sequence[float]] | None,
    temperature: float,
    top_k: int,
    top_p: float,
    rng,
) -> tuple[int, float]:
    torch, _, _, _ = require_torch()
    device = next(model.parameters()).device
    input_ids = torch.tensor([list(generated)[-model.config.block_size :]], dtype=torch.long, device=device)
    features = _feature_tensor(model, feature_vector, torch, device)
    patches = _draw_patch_tensor(model, draw_patch_features, torch, device, generated_length=len(generated))
    logits = model(input_ids, feature_vectors=features, draw_patch_features=patches)[0, -1, :].float()
    allowed = _allowed_tokens(selected)
    if not allowed:
        raise RuntimeError("no available Keno8 number tokens remain for generation")
    scores = torch.full_like(logits, float("-inf"))
    scores[allowed] = logits[allowed]
    scores = _apply_top_k(scores, allowed, top_k)
    probs = torch.softmax(scores / max(float(temperature), 1e-6), dim=-1)
    if 0.0 < float(top_p) < 1.0:
        probs = apply_top_p_filter(probs, float(top_p), allowed)
    token = int(torch.multinomial(probs, num_samples=1, generator=rng).item())
    return token, float(probs[token].detach().cpu())


def _allowed_tokens(selected: Sequence[int]) -> list[int]:
    banned = {number_to_token(number) for number in selected}
    return [token for token in NUMBER_TOKENS if token not in banned]


def _apply_top_k(scores, allowed: Sequence[int], top_k: int):
    torch, _, _, _ = require_torch()
    if top_k <= 0 or top_k >= len(allowed):
        return scores
    top_values, top_indices = torch.topk(scores, k=top_k)
    filtered = torch.full_like(scores, float("-inf"))
    filtered[top_indices] = top_values
    return filtered


def apply_top_p_filter(probs, top_p: float, allowed_tokens: Sequence[int]):
    torch, _, _, _ = require_torch()
    allowed = torch.tensor(list(allowed_tokens), dtype=torch.long, device=probs.device)
    allowed_probs = probs[allowed]
    values, indices = torch.sort(allowed_probs, descending=True)
    cumulative = torch.cumsum(values, dim=0)
    keep = cumulative <= top_p
    if keep.numel() > 0:
        keep[0] = True
        above = torch.nonzero(cumulative > top_p, as_tuple=False)
        if above.numel() > 0:
            keep[int(above[0].item())] = True
    kept_tokens = allowed[indices[keep]]
    filtered = torch.zeros_like(probs)
    filtered[kept_tokens] = probs[kept_tokens]
    return filtered / filtered.sum().clamp_min(1e-12)


def predict_set_probabilities(
    model: LotteryGPT,
    prompt_tokens: Sequence[int],
    *,
    feature_vector: Sequence[float] | None = None,
    draw_patch_features: Sequence[Sequence[float]] | None = None,
    number_features: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    torch, _, _, _ = require_torch()
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        input_ids = torch.tensor([list(prompt_tokens)[-model.config.block_size :]], dtype=torch.long, device=device)
        features = _feature_tensor(model, feature_vector, torch, device)
        patches = _draw_patch_tensor(model, draw_patch_features, torch, device, generated_length=len(prompt_tokens))
        number_tensor = _number_feature_tensor(model, number_features, torch, device)
        _, hidden = model(input_ids, feature_vectors=features, draw_patch_features=patches, return_hidden=True)
        prompt_lengths = torch.tensor([input_ids.shape[1]], dtype=torch.long, device=device)
        logits = model.set_logits_from_hidden(hidden, prompt_lengths, number_features=number_tensor)
        return torch.sigmoid(logits)[0].detach().cpu().numpy().astype(float)


def ranking_from_set_probabilities(values: Sequence[float]) -> list[int]:
    return sorted(range(1, len(values) + 1), key=lambda number: (-float(values[number - 1]), number))


def decode_ranking(
    ar_ranking: Sequence[int],
    set_ranking: Sequence[int],
    set_probabilities: Sequence[float],
    *,
    decode_mode: str = "ar",
    hybrid_set_weight: float = 0.55,
) -> list[int]:
    mode = str(decode_mode or "ar").lower().strip()
    if mode == "ar":
        return unique_rank([*ar_ranking, *set_ranking])
    if mode == "set":
        return unique_rank([*set_ranking, *ar_ranking])
    if mode != "hybrid":
        raise ValueError("decode_mode must be ar, set, or hybrid")
    set_weight = float(hybrid_set_weight)
    if set_weight < 0.0 or set_weight > 1.0:
        raise ValueError("hybrid_set_weight must be between 0.0 and 1.0")
    ar_scores = reciprocal_rank_scores(ar_ranking)
    set_scores = normalized_probability_scores(set_probabilities)
    numbers = sorted(
        set(range(1, len(set_probabilities) + 1))
        | set(int(n) for n in ar_ranking)
        | set(int(n) for n in set_ranking)
    )
    return sorted(
        numbers,
        key=lambda number: (
            -(1.0 - set_weight) * ar_scores.get(number, 0.0) - set_weight * set_scores.get(number, 0.0),
            number,
        ),
    )


def unique_rank(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        number = int(value)
        if number in seen:
            continue
        seen.add(number)
        result.append(number)
    return result


def reciprocal_rank_scores(values: Sequence[int]) -> dict[int, float]:
    return {int(number): 1.0 / float(index + 1) for index, number in enumerate(unique_rank(values))}


def normalized_probability_scores(values: Sequence[float]) -> dict[int, float]:
    maximum = max(float(value) for value in values) if len(values) else 0.0
    if maximum <= 0.0:
        return {index + 1: 0.0 for index in range(len(values))}
    return {index + 1: float(value) / maximum for index, value in enumerate(values)}


def _feature_tensor(model: LotteryGPT, feature_vector: Sequence[float] | None, torch, device):
    if int(model.config.feature_dim) <= 0:
        return None
    if feature_vector is None:
        raise ValueError("feature_vector is required for feature-conditioned LotteryGPT generation")
    return torch.tensor([list(feature_vector)], dtype=torch.float32, device=device)


def _number_feature_tensor(model: LotteryGPT, number_features: Sequence[Sequence[float]] | None, torch, device):
    if int(model.config.number_feature_dim) <= 0:
        return None
    if number_features is None:
        raise ValueError("number_features are required for number-covariate LotteryGPT set scoring")
    values = np.asarray(number_features, dtype=np.float32)
    return torch.tensor(values[None, :, :], dtype=torch.float32, device=device)


def _draw_patch_tensor(model: LotteryGPT, draw_patch_features, torch, device, *, generated_length: int):
    if int(model.config.draw_patch_dim) <= 0:
        return None
    if draw_patch_features is None:
        raise ValueError("draw_patch_features are required when config.draw_patch_dim > 0")
    values = np.asarray(draw_patch_features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != int(model.config.draw_patch_dim):
        raise ValueError(f"expected draw_patch_features second dimension {model.config.draw_patch_dim}, got {values.shape}")
    needed = int(generated_length)
    if values.shape[0] < needed:
        pad = np.zeros((needed - values.shape[0], values.shape[1]), dtype=np.float32)
        values = np.concatenate([values, pad], axis=0)
    clipped = values[:needed][-model.config.block_size :]
    return torch.tensor(clipped[None, :, :], dtype=torch.float32, device=device)


def validation_report(
    model: LotteryGPT,
    rows: Sequence[Mapping[str, Any]],
    dataset,
    *,
    history: Mapping[str, Any],
    max_examples: int = 20,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 1.0,
    decode_mode: str = "ar",
    hybrid_set_weight: float = 0.55,
    prefix_cuts: Sequence[int] = DEFAULT_PREFIX_CUTS,
    validation_tail_limit: int | None = None,
    source_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
    retrieval_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
) -> dict[str, Any]:
    train_size = int(history["train_size"])
    settled = settled_rows(rows)
    events = _validation_events(
        model=model,
        settled=settled,
        dataset=dataset,
        start_index=_validation_start(train_size, len(dataset), validation_tail_limit),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        decode_mode=decode_mode,
        hybrid_set_weight=hybrid_set_weight,
        prefix_cuts=prefix_cuts,
        source_rankings_by_period=source_rankings_by_period or {},
        retrieval_rankings_by_period=retrieval_rankings_by_period or {},
    )
    return {
        "split": _split_report(
            train_size=train_size,
            dataset_size=len(dataset),
            event_count=len(events),
            validation_tail_limit=validation_tail_limit,
            context_draws=model.config.context_draws,
        ),
        "generation": {
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "decode_mode": str(decode_mode),
            "hybrid_set_weight": float(hybrid_set_weight),
            "prefix_cuts": [int(cut) for cut in prefix_cuts],
        },
        "summary": summarize_hit_values([int(event["hits"]) for event in events]),
        "prefix_summary": summarize_prefix_hits(events, prefix_cuts),
        "recent_examples": events[-max(0, int(max_examples)) :],
    }


def _validation_events(**kwargs) -> list[dict[str, Any]]:
    model = kwargs["model"]
    settled = kwargs["settled"]
    events = []
    for sample_index in range(kwargs["start_index"], len(kwargs["dataset"])):
        target_index = model.config.context_draws + sample_index
        period = str(settled[target_index].get("period"))
        context_rows = settled[target_index - model.config.context_draws : target_index]
        target_numbers = row_numbers(settled[target_index])
        prompt = encode_prompt(
            [row_numbers(row) for row in context_rows],
            source_rankings=kwargs["source_rankings_by_period"].get(period),
            source_top_k=model.config.source_top_k,
            use_structural_tokens=model.config.use_structural_tokens,
            retrieval_rankings=kwargs["retrieval_rankings_by_period"].get(period),
            retrieval_top_k=model.config.retrieval_top_k,
        )
        generated = generate_next_draw(
            model,
            prompt,
            feature_vector=kwargs["dataset"].feature_vectors[sample_index],
            draw_patch_features=kwargs["dataset"].draw_patch_features[sample_index],
            seed=model.config.seed + sample_index,
            temperature=kwargs["temperature"],
            top_k=kwargs["top_k"],
            top_p=kwargs["top_p"],
        )
        decoded = _decoded_prediction(
            model=model,
            dataset=kwargs["dataset"],
            sample_index=sample_index,
            prompt=prompt,
            generated=generated,
            decode_mode=kwargs["decode_mode"],
            hybrid_set_weight=kwargs["hybrid_set_weight"],
        )
        events.append(
            _event(
                period,
                context_rows,
                target_numbers,
                predicted_numbers=decoded["predicted_numbers"],
                generated_order=decoded["generated_order"],
                prefix_cuts=kwargs["prefix_cuts"],
                decode_details=decoded["decode_details"],
            )
        )
    return events


def _decoded_prediction(**kwargs) -> dict[str, Any]:
    generated = kwargs["generated"]
    mode = str(kwargs["decode_mode"] or "ar").lower().strip()
    ar_ranking = tuple(generated["generated_order"])
    if mode == "ar":
        ranking = unique_rank(ar_ranking)
        return _decoded_payload(ranking=ranking, ar_ranking=ar_ranking, set_ranking=(), set_probabilities=(), mode=mode, target_size=len(ar_ranking))
    dataset = kwargs["dataset"]
    set_probabilities = predict_set_probabilities(
        kwargs["model"],
        kwargs["prompt"],
        feature_vector=dataset.feature_vectors[kwargs["sample_index"]],
        draw_patch_features=dataset.draw_patch_features[kwargs["sample_index"]],
        number_features=dataset.number_features[kwargs["sample_index"]],
    )
    set_ranking = tuple(ranking_from_set_probabilities(set_probabilities))
    ranking = decode_ranking(
        ar_ranking,
        set_ranking,
        set_probabilities,
        decode_mode=mode,
        hybrid_set_weight=kwargs["hybrid_set_weight"],
    )
    return _decoded_payload(
        ranking=ranking,
        ar_ranking=ar_ranking,
        set_ranking=set_ranking,
        set_probabilities=set_probabilities,
        mode=mode,
        target_size=len(ar_ranking),
    )


def _decoded_payload(**kwargs) -> dict[str, Any]:
    ranking = kwargs["ranking"]
    ar_ranking = kwargs["ar_ranking"]
    set_ranking = kwargs["set_ranking"]
    set_probabilities = kwargs["set_probabilities"]
    target_size = int(kwargs["target_size"])
    predicted = tuple(sorted(int(number) for number in ranking[:target_size]))
    details = {"decode_mode": kwargs["mode"], "ar_top20": list(ar_ranking[:20]), "final_top20": list(ranking[:20])}
    if len(set_ranking):
        details["set_top20"] = list(set_ranking[:20])
        details["set_prob_top20"] = [
            {"number": int(number), "probability": round(float(set_probabilities[int(number) - 1]), 8)}
            for number in set_ranking[:20]
        ]
    return {"predicted_numbers": predicted, "generated_order": tuple(ranking), "decode_details": details}


def _event(period, context_rows, target_numbers, *, predicted_numbers, generated_order, prefix_cuts, decode_details) -> dict[str, Any]:
    predicted = tuple(predicted_numbers)
    generated_order = tuple(generated_order)
    return {
        "period": period,
        "input_periods": [str(row.get("period")) for row in context_rows],
        "input_draws": [list(row_numbers(row)) for row in context_rows],
        "predicted_numbers": list(predicted),
        "generated_order": list(generated_order),
        "decode": decode_details,
        "actual_numbers": list(target_numbers),
        "hits": len(set(predicted) & set(target_numbers)),
        "prefix_hits": prefix_hit_counts(generated_order, target_numbers, prefix_cuts),
    }


def _validation_start(train_size: int, dataset_size: int, validation_tail_limit: int | None) -> int:
    if validation_tail_limit is None:
        return train_size
    return max(train_size, dataset_size - int(validation_tail_limit))


def _split_report(
    *,
    train_size: int,
    dataset_size: int,
    event_count: int,
    validation_tail_limit: int | None,
    context_draws: int,
) -> dict[str, Any]:
    return {
        "train_size": train_size,
        "validation_size": event_count,
        "full_validation_size": dataset_size - train_size,
        "validation_tail_limit": validation_tail_limit,
        "context_draws": context_draws,
        "validation_is_contiguous_tail": True,
    }


def prefix_hit_counts(
    generated_order: Sequence[int],
    actual_numbers: Sequence[int],
    cuts: Sequence[int] = DEFAULT_PREFIX_CUTS,
) -> dict[str, int]:
    actual = set(int(number) for number in actual_numbers)
    return {
        str(int(cut)): len(set(int(number) for number in generated_order[: int(cut)]) & actual)
        for cut in cuts
    }


def summarize_prefix_hits(
    events: Sequence[Mapping[str, Any]],
    cuts: Sequence[int] = DEFAULT_PREFIX_CUTS,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for cut in cuts:
        key = str(int(cut))
        values = [int(event["prefix_hits"][key]) for event in events]
        summary[key] = summarize_hit_values(values)
    return summary


def summarize_hit_values(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"avg": 0.0, "ge3": 0, "ge4": 0, "ge5": 0, "zero": 0, "min": 0, "max": 0, "exact": {}}
    return {
        "avg": round(float(np.mean(values)), 4),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "zero": sum(value == 0 for value in values),
        "min": min(values),
        "max": max(values),
        "exact": {str(value): values.count(value) for value in sorted(set(values))},
    }


def save_checkpoint(path: Path | str, model: LotteryGPT, history: Mapping[str, Any]) -> None:
    save_checkpoint_payload(
        path,
        schema_label="LotteryGPT-Causal-v1-set-source",
        state_dict=model.state_dict(),
        config=dict(model.config.__dict__),
        history=dict(history),
    )


def load_checkpoint(path: Path | str, map_location: str | None = None) -> tuple[LotteryGPT, dict[str, Any]]:
    target_device = map_location or default_device()
    payload = load_checkpoint_payload(path, map_location=target_device)
    config = LotteryGPTConfig(**payload["config"])
    model = LotteryGPT(config)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    history = dict(payload.get("history") or {})
    _validate_checkpoint_keys(missing, unexpected)
    if missing:
        history["checkpoint_compatibility"] = {"missing_keys": list(missing), "unexpected_keys": []}
    model.to(target_device)
    return model, history


def _validate_checkpoint_keys(missing: Sequence[str], unexpected: Sequence[str]) -> None:
    allowed_missing = {"set_head.weight", "set_head.bias"}
    disallowed_missing = sorted(set(missing) - allowed_missing)
    if disallowed_missing or unexpected:
        raise RuntimeError(
            "checkpoint state_dict is incompatible with LotteryGPT v3: "
            f"missing={disallowed_missing}, unexpected={list(unexpected)}"
        )
