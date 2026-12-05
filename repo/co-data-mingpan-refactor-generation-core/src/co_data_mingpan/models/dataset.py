"""Dataset builders for multi-label Keno8 sequence models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.models.tokenizer import DEFAULT_TOKENIZER, KenoTokenizer


@dataclass(frozen=True)
class KenoSequenceSample:
    period: str
    context: np.ndarray
    target: np.ndarray
    future_targets: np.ndarray


@dataclass(frozen=True)
class KenoArrayDataset:
    periods: tuple[str, ...]
    contexts: np.ndarray
    targets: np.ndarray
    future_targets: np.ndarray

    def __len__(self) -> int:
        return int(self.contexts.shape[0])


def row_numbers(row: Mapping[str, Any]) -> tuple[int, ...]:
    return tuple(int(number) for number in (row.get("numbers") or ()))


def settled_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row_numbers(row)]


def load_predict_rows(path: Path | str) -> list[Mapping[str, Any]]:
    rows = read_json(Path(path))
    if not isinstance(rows, list):
        raise TypeError(f"predict data must be list: {path}")
    return rows


def build_sequence_samples(
    rows: Sequence[Mapping[str, Any]],
    context_window: int = 50,
    mtp_steps: int = 1,
    tokenizer: KenoTokenizer = DEFAULT_TOKENIZER,
) -> list[KenoSequenceSample]:
    """Build samples using only previous settled draws as context.

    For sample i, context is rows[i-context_window:i], target is row i, and
    future_targets contains row i..i+mtp_steps-1 when available.  Missing future
    steps are padded with the last available target so that training code can
    keep a fixed tensor shape; the first head is always the next draw target.
    """
    if context_window <= 0:
        raise ValueError("context_window must be positive")
    if mtp_steps <= 0:
        raise ValueError("mtp_steps must be positive")
    rows = settled_rows(rows)
    vectors = [tokenizer.multi_hot(row_numbers(row)) for row in rows]
    samples: list[KenoSequenceSample] = []
    for index in range(context_window, len(rows)):
        context = np.stack(vectors[index - context_window : index]).astype(np.float32)
        futures = []
        for step in range(mtp_steps):
            future_index = min(index + step, len(vectors) - 1)
            futures.append(vectors[future_index])
        future_targets = np.stack(futures).astype(np.float32)
        samples.append(
            KenoSequenceSample(
                period=str(rows[index].get("period")),
                context=context,
                target=vectors[index].astype(np.float32),
                future_targets=future_targets,
            )
        )
    return samples


def samples_to_arrays(samples: Sequence[KenoSequenceSample]) -> KenoArrayDataset:
    if not samples:
        raise ValueError("no samples to convert")
    return KenoArrayDataset(
        periods=tuple(sample.period for sample in samples),
        contexts=np.stack([sample.context for sample in samples]).astype(np.float32),
        targets=np.stack([sample.target for sample in samples]).astype(np.float32),
        future_targets=np.stack([sample.future_targets for sample in samples]).astype(np.float32),
    )


def latest_context(
    rows: Sequence[Mapping[str, Any]],
    context_window: int = 50,
    tokenizer: KenoTokenizer = DEFAULT_TOKENIZER,
) -> np.ndarray:
    settled = settled_rows(rows)
    if len(settled) < context_window:
        raise ValueError(f"need at least {context_window} settled rows, got {len(settled)}")
    vectors = [tokenizer.multi_hot(row_numbers(row)) for row in settled[-context_window:]]
    return np.stack(vectors).astype(np.float32)


def try_torch_dataset(array_dataset: KenoArrayDataset):
    """Return a torch TensorDataset when torch is installed."""
    try:
        import torch
        from torch.utils.data import TensorDataset
    except Exception as exc:  # pragma: no cover - depends on optional torch
        raise RuntimeError("PyTorch is required for the MTP transformer dataset") from exc
    return TensorDataset(
        torch.from_numpy(array_dataset.contexts),
        torch.from_numpy(array_dataset.future_targets),
    )
