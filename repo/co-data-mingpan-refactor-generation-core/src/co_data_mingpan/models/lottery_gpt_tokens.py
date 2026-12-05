"""Tokenization and dataset construction for LotteryGPT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt_features import (
    STRUCTURAL_FEATURE_DIM,
    ac_value,
    big_ratio,
    consecutive_ratio,
    odd_ratio,
    repeat_ratio,
    span,
    structural_feature_vector,
    tail_entropy,
    zone_entropy,
)
from co_data_mingpan.models.lottery_gpt_number_features import NUMBER_COVARIATE_DIM, number_covariate_matrix
from co_data_mingpan.models.lottery_gpt_draw_patch import DRAW_PATCH_DIM, draw_patch_prompt_matrix
from co_data_mingpan.models.torch_runtime import configure_thread_budget, require_torch as _require_torch

PAD = 0
BOS = 1
DRAW = 2
SEP = 3
EOS = 4
SRC = 5
NUMBER_OFFSET = 5
BASE_VOCAB_SIZE = NUMBER_OFFSET + KENO8_MAX_NUMBER + 1
STAT = BASE_VOCAB_SIZE
RET = BASE_VOCAB_SIZE + 1
FEATURE_BUCKET_COUNT = 8
STRUCTURAL_TOKEN_TYPES = ("ac", "span", "repeat", "odd", "big", "zone", "tail", "consecutive")
STRUCTURAL_PROMPT_TOKEN_COUNT = len(STRUCTURAL_TOKEN_TYPES)
FEATURE_TOKEN_OFFSET = RET + 1
VOCAB_SIZE = FEATURE_TOKEN_OFFSET + len(STRUCTURAL_TOKEN_TYPES) * FEATURE_BUCKET_COUNT
NUMBER_TOKENS = tuple(range(NUMBER_OFFSET + KENO8_MIN_NUMBER, NUMBER_OFFSET + KENO8_MAX_NUMBER + 1))
ALL_NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
DEFAULT_PREFIX_CUTS = (5, 8, 12, 20)
DEFAULT_CONTRASTIVE_MARGIN = 0.2


def require_torch():
    runtime = _require_torch()
    configure_thread_budget()
    return runtime


@dataclass(frozen=True)
class LotteryGPTConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = 256
    context_draws: int = 7
    target_size: int = 20
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.10
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 20260513
    early_stopping_patience: int = 8
    use_amp: bool = True
    ffn_type: str = "transformer"
    moe_num_experts: int = 4
    moe_top_k: int = 2
    moe_load_balance_weight: float = 0.0
    target_order: str = "sorted"
    source_top_k: int = 20
    # The set head is the *only* branch that emits a per-number probability, and
    # generation reads it (``set_logits_from_hidden``).  With weight 0 it receives
    # no gradient and stays at its xavier initialisation, so the model would rank
    # numbers by noise.  It must default on.
    set_loss_weight: float = 1.0
    # pos_weight reweights positives in the BCE.  Any value != 1 makes the optimal
    # sigmoid *not* a probability: with pos_weight=3 and a 25% base rate the head
    # correctly converges to p=0.5 (since p/(1-p) = 3 * 0.25/0.75), so Brier skill
    # against the 0.25 null stays strongly negative (-0.34) even though the fit is
    # right for its objective.  1.0 keeps log-loss proper, so the head's output is
    # a calibrated probability and can be consumed directly.
    set_pos_weight: float = 1.0
    # Weight on the autoregressive head.  Its target order is "sorted", a
    # deterministic function of the set, so most of its capacity goes into learning
    # ascending order rather than set membership.  Lower it (e.g. 0.1) when the set
    # head is the one being used.
    ce_loss_weight: float = 1.0
    contrastive_loss_weight: float = 0.0
    contrastive_margin: float = DEFAULT_CONTRASTIVE_MARGIN
    feature_dim: int = 0
    number_feature_dim: int = 0
    number_feature_weight: float = 1.0
    draw_patch_dim: int = 0
    use_structural_tokens: bool = False
    native_data_source_names: tuple[str, ...] = ()
    retrieval_count: int = 0
    retrieval_top_k: int = 20
    position_encoding: str = "learned"


@dataclass(frozen=True)
class GPTTokenDataset:
    periods: tuple[str, ...]
    inputs: np.ndarray
    targets: np.ndarray
    prompt_lengths: tuple[int, ...]
    actual_numbers: tuple[tuple[int, ...], ...]
    set_targets: np.ndarray
    feature_vectors: np.ndarray
    number_features: np.ndarray
    draw_patch_features: np.ndarray

    def __len__(self) -> int:
        return int(self.inputs.shape[0])


def number_to_token(number: int) -> int:
    value = int(number)
    if value < KENO8_MIN_NUMBER or value > KENO8_MAX_NUMBER:
        raise ValueError(f"Keno8 number out of range: {number}")
    return NUMBER_OFFSET + value


def token_to_number(token: int) -> int:
    value = int(token) - NUMBER_OFFSET
    if value < KENO8_MIN_NUMBER or value > KENO8_MAX_NUMBER:
        raise ValueError(f"not a number token: {token}")
    return value


def unique_valid_numbers(numbers: Sequence[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    result: list[int] = []
    for number in numbers:
        value = int(number)
        if value < KENO8_MIN_NUMBER or value > KENO8_MAX_NUMBER:
            raise ValueError(f"Keno8 number out of range: {number}")
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def encode_draw(
    numbers: Sequence[int],
    *,
    structural_tokens: Sequence[int] | None = None,
) -> tuple[int, ...]:
    values = sorted(set(int(number) for number in numbers))
    if len(values) != len(tuple(numbers)):
        raise ValueError(f"draw contains duplicate numbers: {numbers}")
    return (DRAW, *(number_to_token(number) for number in values), *(structural_tokens or ()), SEP)


def encode_structural_tokens(
    numbers: Sequence[int],
    previous_numbers: Sequence[int] | None = None,
) -> tuple[int, ...]:
    repeat = repeat_ratio(previous_numbers or (), numbers) if previous_numbers else 0.0
    values = (
        ac_value(numbers),
        span(numbers),
        repeat,
        odd_ratio(numbers),
        big_ratio(numbers),
        zone_entropy(numbers),
        tail_entropy(numbers),
        consecutive_ratio(numbers),
    )
    return tuple(feature_token(index, value) for index, value in enumerate(values))


def feature_token(feature_index: int, value: float) -> int:
    if feature_index < 0 or feature_index >= len(STRUCTURAL_TOKEN_TYPES):
        raise ValueError(f"feature_index out of range: {feature_index}")
    return FEATURE_TOKEN_OFFSET + feature_index * FEATURE_BUCKET_COUNT + bucket_index(value)


def bucket_index(value: float) -> int:
    clipped = min(1.0, max(0.0, float(value)))
    return min(FEATURE_BUCKET_COUNT - 1, int(clipped * FEATURE_BUCKET_COUNT))


def encode_source_rankings(
    source_rankings: Sequence[Sequence[int]] | None = None,
    source_top_k: int = 20,
) -> tuple[int, ...]:
    if not source_rankings:
        return ()
    tokens: list[int] = []
    for ranking in source_rankings:
        values = unique_valid_numbers(ranking)[: max(0, int(source_top_k))]
        if values:
            tokens.append(SRC)
            tokens.extend(number_to_token(number) for number in values)
            tokens.append(SEP)
    return tuple(tokens)


def encode_retrieval_rankings(
    retrieval_rankings: Sequence[Sequence[int]] | None = None,
    retrieval_top_k: int = 20,
) -> tuple[int, ...]:
    if not retrieval_rankings:
        return ()
    tokens: list[int] = []
    for ranking in retrieval_rankings:
        values = unique_valid_numbers(ranking)[: max(0, int(retrieval_top_k))]
        if values:
            tokens.append(RET)
            tokens.extend(number_to_token(number) for number in values)
            tokens.append(SEP)
    return tuple(tokens)


def encode_prompt(
    draws: Sequence[Sequence[int]],
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
    source_top_k: int = 20,
    use_structural_tokens: bool = False,
    retrieval_rankings: Sequence[Sequence[int]] | None = None,
    retrieval_top_k: int = 20,
) -> tuple[int, ...]:
    if not draws:
        raise ValueError("at least one draw is required")
    tokens: list[int] = [BOS]
    previous: Sequence[int] | None = None
    for draw in draws:
        structural = encode_structural_tokens(draw, previous) if use_structural_tokens else None
        tokens.extend(encode_draw(draw, structural_tokens=structural))
        previous = draw
    tokens.extend(encode_source_rankings(source_rankings, source_top_k=source_top_k))
    tokens.extend(encode_retrieval_rankings(retrieval_rankings, retrieval_top_k=retrieval_top_k))
    tokens.append(DRAW)
    return tuple(tokens)


def order_target_numbers(
    target: Sequence[int],
    *,
    mode: str = "sorted",
    rng: np.random.Generator | None = None,
    context: Sequence[Sequence[int]] | None = None,
) -> tuple[int, ...]:
    values = unique_valid_numbers(target)
    mode = str(mode or "sorted").lower().strip()
    if mode == "sorted":
        return tuple(sorted(values))
    rng = rng or np.random.default_rng(0)
    if mode == "random":
        shuffled = list(values)
        rng.shuffle(shuffled)
        return tuple(shuffled)
    if mode == "zone_shuffle":
        return _zone_shuffled(values, rng)
    if mode == "recent_first":
        return _recent_first(values, context)
    raise ValueError("target_order must be sorted, random, zone_shuffle, or recent_first")


def _zone_shuffled(values: Sequence[int], rng: np.random.Generator) -> tuple[int, ...]:
    zones: dict[int, list[int]] = {}
    for number in values:
        zones.setdefault((number - 1) // 10, []).append(number)
    zone_ids = sorted(zones)
    rng.shuffle(zone_ids)
    ordered: list[int] = []
    for zone in zone_ids:
        bucket = zones[zone]
        rng.shuffle(bucket)
        ordered.extend(bucket)
    return tuple(ordered)


def _recent_first(
    values: Sequence[int],
    context: Sequence[Sequence[int]] | None,
) -> tuple[int, ...]:
    counts = {number: 0 for number in values}
    if context:
        for draw in context:
            for number in draw:
                if int(number) in counts:
                    counts[int(number)] += 1
    return tuple(sorted(values, key=lambda number: (-counts[number], number)))


def encode_training_sequence(
    context: Sequence[Sequence[int]],
    target: Sequence[int],
    *,
    target_order: str = "sorted",
    rng: np.random.Generator | None = None,
    source_rankings: Sequence[Sequence[int]] | None = None,
    source_top_k: int = 20,
    use_structural_tokens: bool = False,
    retrieval_rankings: Sequence[Sequence[int]] | None = None,
    retrieval_top_k: int = 20,
) -> tuple[int, ...]:
    ordered = order_target_numbers(target, mode=target_order, rng=rng, context=context)
    return (
        *encode_prompt(
            context,
            source_rankings=source_rankings,
            source_top_k=source_top_k,
            use_structural_tokens=use_structural_tokens,
            retrieval_rankings=retrieval_rankings,
            retrieval_top_k=retrieval_top_k,
        ),
        *(number_to_token(number) for number in ordered),
        EOS,
    )


def set_target_vector(numbers: Sequence[int]) -> np.ndarray:
    vector = np.zeros((KENO8_MAX_NUMBER,), dtype=np.float32)
    for number in unique_valid_numbers(numbers):
        vector[number - 1] = 1.0
    return vector


def build_gpt_dataset(
    rows: Sequence[Mapping[str, Any]],
    config: LotteryGPTConfig,
    *,
    source_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
    feature_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
    number_feature_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
    retrieval_rankings_by_period: Mapping[str, Sequence[Sequence[int]]] | None = None,
) -> GPTTokenDataset:
    settled = settled_rows(rows)
    builder = _DatasetBuilder(
        config,
        source_rankings_by_period or {},
        feature_rankings_by_period or {},
        number_feature_rankings_by_period or {},
        retrieval_rankings_by_period or {},
    )
    for index in range(config.context_draws, len(settled)):
        builder.add(index, settled)
    return builder.build()


class _DatasetBuilder:
    def __init__(
        self,
        config: LotteryGPTConfig,
        source_rankings_by_period: Mapping[str, Sequence[Sequence[int]]],
        feature_rankings_by_period: Mapping[str, Sequence[Sequence[int]]],
        number_feature_rankings_by_period: Mapping[str, Sequence[Sequence[int]]],
        retrieval_rankings_by_period: Mapping[str, Sequence[Sequence[int]]],
    ) -> None:
        self.config = config
        self.source_rankings_by_period = source_rankings_by_period
        self.feature_rankings_by_period = feature_rankings_by_period
        self.number_feature_rankings_by_period = number_feature_rankings_by_period
        self.retrieval_rankings_by_period = retrieval_rankings_by_period
        self.sequences: list[tuple[int, ...]] = []
        self.periods: list[str] = []
        self.prompt_lengths: list[int] = []
        self.actual_numbers: list[tuple[int, ...]] = []
        self.set_targets: list[np.ndarray] = []
        self.feature_vectors: list[np.ndarray] = []
        self.number_features: list[np.ndarray] = []
        self.draw_patch_features: list[np.ndarray] = []

    def add(self, index: int, settled: Sequence[Mapping[str, Any]]) -> None:
        context_rows = settled[index - self.config.context_draws : index]
        context_draws = [row_numbers(row) for row in context_rows]
        target_numbers = row_numbers(settled[index])
        period = str(settled[index].get("period"))
        source_rankings = self.source_rankings_by_period.get(period)
        retrieval_rankings = self.retrieval_rankings_by_period.get(period)
        rng = np.random.default_rng(int(self.config.seed) + index)
        prompt = encode_prompt(
            context_draws,
            source_rankings=source_rankings,
            source_top_k=self.config.source_top_k,
            use_structural_tokens=self.config.use_structural_tokens,
            retrieval_rankings=retrieval_rankings,
            retrieval_top_k=self.config.retrieval_top_k,
        )
        sequence = encode_training_sequence(
            context_draws,
            target_numbers,
            target_order=self.config.target_order,
            rng=rng,
            source_rankings=source_rankings,
            source_top_k=self.config.source_top_k,
            use_structural_tokens=self.config.use_structural_tokens,
            retrieval_rankings=retrieval_rankings,
            retrieval_top_k=self.config.retrieval_top_k,
        )
        if len(sequence) > self.config.block_size:
            raise ValueError(f"block_size={self.config.block_size} too small for sequence length={len(sequence)}")
        self.sequences.append(sequence)
        self.periods.append(period)
        self.prompt_lengths.append(len(prompt))
        self.actual_numbers.append(tuple(sorted(target_numbers)))
        self.set_targets.append(set_target_vector(target_numbers))
        self.feature_vectors.append(self._feature_vector(settled, index, period))
        self.number_features.append(self._number_features(settled, index, period))
        self.draw_patch_features.append(self._draw_patch_features(prompt, context_draws))

    def _feature_vector(
        self,
        settled: Sequence[Mapping[str, Any]],
        index: int,
        period: str,
    ) -> np.ndarray:
        if int(self.config.feature_dim) <= 0:
            return np.zeros((0,), dtype=np.float32)
        if int(self.config.feature_dim) != STRUCTURAL_FEATURE_DIM:
            raise ValueError(f"feature_dim must be {STRUCTURAL_FEATURE_DIM}, got {self.config.feature_dim}")
        return structural_feature_vector(
            settled,
            index,
            source_rankings=self.feature_rankings_by_period.get(period),
        )

    def _number_features(
        self,
        settled: Sequence[Mapping[str, Any]],
        index: int,
        period: str,
    ) -> np.ndarray:
        if int(self.config.number_feature_dim) <= 0:
            return np.zeros((KENO8_MAX_NUMBER, 0), dtype=np.float32)
        if int(self.config.number_feature_dim) != NUMBER_COVARIATE_DIM:
            raise ValueError(f"number_feature_dim must be {NUMBER_COVARIATE_DIM}, got {self.config.number_feature_dim}")
        return number_covariate_matrix(
            settled,
            index,
            source_rankings=self.number_feature_rankings_by_period.get(period),
        )

    def _draw_patch_features(
        self,
        prompt: Sequence[int],
        context_draws: Sequence[Sequence[int]],
    ) -> np.ndarray:
        if int(self.config.draw_patch_dim) <= 0:
            return np.zeros((int(self.config.block_size), 0), dtype=np.float32)
        if int(self.config.draw_patch_dim) != DRAW_PATCH_DIM:
            raise ValueError(f"draw_patch_dim must be {DRAW_PATCH_DIM}, got {self.config.draw_patch_dim}")
        return draw_patch_prompt_matrix(prompt, context_draws, block_size=self.config.block_size)

    def build(self) -> GPTTokenDataset:
        if not self.sequences:
            raise ValueError("no GPT samples built")
        inputs = np.full((len(self.sequences), self.config.block_size), PAD, dtype=np.int64)
        targets = np.full((len(self.sequences), self.config.block_size), -100, dtype=np.int64)
        for row_index, sequence in enumerate(self.sequences):
            source = sequence[:-1]
            target = sequence[1:]
            inputs[row_index, : len(source)] = source
            targets[row_index, : len(target)] = target
        return GPTTokenDataset(
            periods=tuple(self.periods),
            inputs=inputs,
            targets=targets,
            prompt_lengths=tuple(self.prompt_lengths),
            actual_numbers=tuple(self.actual_numbers),
            set_targets=np.stack(self.set_targets).astype(np.float32),
            feature_vectors=np.stack(self.feature_vectors).astype(np.float32),
            number_features=np.stack(self.number_features).astype(np.float32),
            draw_patch_features=np.stack(self.draw_patch_features).astype(np.float32),
        )
