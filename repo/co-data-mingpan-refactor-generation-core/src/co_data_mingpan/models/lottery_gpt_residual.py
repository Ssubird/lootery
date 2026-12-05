"""Bounded residual ranking adapter for LotteryGPT set outputs.

Provides two complementary paths:

1. Pure-Python ranking adapter (no PyTorch dependency) used by experiments and
   reports for walk-forward residual correction.
2. ``ResidualAdapter`` ``nn.Module`` that learns add/suppress/hit weights via
   BCE so the residual feedback becomes a differentiable head, not a manually
   tuned grid-search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER, KENO8_NUMBERS
from co_data_mingpan.number_utils import unique_numbers

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch
    from torch import nn

NUMBER_COUNT = len(KENO8_NUMBERS)


@dataclass(frozen=True)
class ResidualAdapterConfig:
    top_k: int = 20
    decay: float = 0.98
    add_weight: float = 0.03
    suppress_weight: float = 0.0
    hit_weight: float = 0.05


@dataclass(frozen=True)
class ResidualFeedbackState:
    under_score: Mapping[int, float]
    over_score: Mapping[int, float]
    hit_score: Mapping[int, float]


def empty_residual_state() -> ResidualFeedbackState:
    zeros = {number: 0.0 for number in KENO8_NUMBERS}
    return ResidualFeedbackState(under_score=zeros, over_score=zeros, hit_score=zeros)


def residual_adapted_ranking(
    base_ranking: Sequence[int],
    state: ResidualFeedbackState,
    config: ResidualAdapterConfig,
) -> list[int]:
    base = reciprocal_rank_scores(base_ranking)
    return sorted(KENO8_NUMBERS, key=lambda number: (-residual_adapted_score(number, base, state, config), number))


def residual_adapted_score(
    number: int,
    base_scores: Mapping[int, float],
    state: ResidualFeedbackState,
    config: ResidualAdapterConfig,
) -> float:
    return (
        float(base_scores.get(number, 0.0))
        + float(config.add_weight) * float(state.under_score.get(number, 0.0))
        - float(config.suppress_weight) * float(state.over_score.get(number, 0.0))
        + float(config.hit_weight) * float(state.hit_score.get(number, 0.0))
    )


def update_residual_state(
    base_ranking: Sequence[int],
    actual_numbers: set[int] | frozenset[int],
    state: ResidualFeedbackState,
    config: ResidualAdapterConfig,
) -> ResidualFeedbackState:
    predicted = set(valid_full_ranking(base_ranking)[: int(config.top_k)])
    actual = {int(number) for number in actual_numbers}
    return ResidualFeedbackState(
        under_score=updated_scores(state.under_score, actual - predicted, config.decay),
        over_score=updated_scores(state.over_score, predicted - actual, config.decay),
        hit_score=updated_scores(state.hit_score, predicted & actual, config.decay),
    )


def updated_scores(current: Mapping[int, float], active_numbers: set[int], decay: float) -> dict[int, float]:
    if not 0.0 <= float(decay) < 1.0:
        raise ValueError("residual decay must be in [0, 1)")
    active = {int(number) for number in active_numbers}
    return {
        number: float(decay) * float(current.get(number, 0.0)) + (1.0 - float(decay)) * float(number in active)
        for number in KENO8_NUMBERS
    }


def reciprocal_rank_scores(ranking: Sequence[int]) -> dict[int, float]:
    return {number: 1.0 / float(index + 1) for index, number in enumerate(valid_full_ranking(ranking))}


def valid_full_ranking(ranking: Sequence[int]) -> tuple[int, ...]:
    values = unique_numbers(ranking)
    for number in values:
        if number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER:
            raise ValueError(f"Keno8 number out of range: {number}")
    missing = tuple(number for number in KENO8_NUMBERS if number not in set(values))
    return (*values, *missing)


def state_to_vector(scores: Mapping[int, float]) -> list[float]:
    return [float(scores.get(number, 0.0)) for number in KENO8_NUMBERS]


def base_rank_vector(ranking: Sequence[int]) -> list[float]:
    scores = reciprocal_rank_scores(ranking)
    return [float(scores.get(number, 0.0)) for number in KENO8_NUMBERS]


def actual_label_vector(actual: set[int] | frozenset[int]) -> list[float]:
    actual_set = {int(number) for number in actual}
    return [1.0 if number in actual_set else 0.0 for number in KENO8_NUMBERS]


@dataclass(frozen=True)
class ResidualTrainingSample:
    base: tuple[float, ...]
    under: tuple[float, ...]
    over: tuple[float, ...]
    hit: tuple[float, ...]
    actual: tuple[float, ...]


def build_training_samples(
    events: Sequence[tuple[Sequence[int], set[int] | frozenset[int]]],
    *,
    config: ResidualAdapterConfig,
) -> list[ResidualTrainingSample]:
    state = empty_residual_state()
    samples: list[ResidualTrainingSample] = []
    for ranking, actual in events:
        samples.append(
            ResidualTrainingSample(
                base=tuple(base_rank_vector(ranking)),
                under=tuple(state_to_vector(state.under_score)),
                over=tuple(state_to_vector(state.over_score)),
                hit=tuple(state_to_vector(state.hit_score)),
                actual=tuple(actual_label_vector(actual)),
            )
        )
        state = update_residual_state(ranking, actual, state, config)
    return samples


def _require_torch() -> tuple["torch", "nn"]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - exercised when torch missing
        raise ImportError("ResidualAdapter requires the optional 'deep' extra: pip install -e .[deep]") from exc
    return torch, nn


def _build_adapter(config: ResidualAdapterConfig):
    torch, nn = _require_torch()

    class ResidualAdapter(nn.Module):
        def __init__(self, base_config: ResidualAdapterConfig) -> None:
            super().__init__()
            self.add_weight = nn.Parameter(torch.tensor(float(base_config.add_weight)))
            self.suppress_weight = nn.Parameter(torch.tensor(float(base_config.suppress_weight)))
            self.hit_weight = nn.Parameter(torch.tensor(float(base_config.hit_weight)))
            self.log_temperature = nn.Parameter(torch.tensor(0.0))

        def forward(
            self,
            base: "torch.Tensor",
            under: "torch.Tensor",
            over: "torch.Tensor",
            hit: "torch.Tensor",
        ) -> "torch.Tensor":
            adjusted = base + self.add_weight * under - self.suppress_weight * over + self.hit_weight * hit
            return adjusted * torch.exp(self.log_temperature)

    return ResidualAdapter(config)


@dataclass(frozen=True)
class ResidualAdapterFit:
    config: ResidualAdapterConfig
    final_loss: float
    epochs: int
    samples: int


def fit_residual_adapter(
    events: Sequence[tuple[Sequence[int], set[int] | frozenset[int]]],
    *,
    base_config: ResidualAdapterConfig | None = None,
    epochs: int = 200,
    learning_rate: float = 0.05,
    seed: int = 0,
) -> ResidualAdapterFit:
    config = base_config or ResidualAdapterConfig()
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    samples = build_training_samples(events, config=config)
    if len(samples) < 2:
        raise ValueError("fit_residual_adapter requires at least 2 events")
    torch, _ = _require_torch()
    torch.manual_seed(int(seed))
    base = torch.tensor([sample.base for sample in samples], dtype=torch.float32)
    under = torch.tensor([sample.under for sample in samples], dtype=torch.float32)
    over = torch.tensor([sample.over for sample in samples], dtype=torch.float32)
    hit = torch.tensor([sample.hit for sample in samples], dtype=torch.float32)
    target = torch.tensor([sample.actual for sample in samples], dtype=torch.float32)
    adapter = _build_adapter(config)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=float(learning_rate))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    final_loss = 0.0
    for _ in range(int(epochs)):
        optimizer.zero_grad()
        logits = adapter(base, under, over, hit)
        loss = loss_fn(logits, target)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().item())
    return ResidualAdapterFit(
        config=ResidualAdapterConfig(
            top_k=config.top_k,
            decay=config.decay,
            add_weight=float(adapter.add_weight.detach().item()),
            suppress_weight=float(adapter.suppress_weight.detach().item()),
            hit_weight=float(adapter.hit_weight.detach().item()),
        ),
        final_loss=final_loss,
        epochs=int(epochs),
        samples=len(samples),
    )
