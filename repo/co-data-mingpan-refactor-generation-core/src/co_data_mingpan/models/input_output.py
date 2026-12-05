"""Input/output formatting helpers for model inference."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.models.tokenizer import DEFAULT_TOKENIZER, KenoTokenizer


def parse_draw_sequence(text: str) -> list[tuple[int, ...]]:
    """Parse draws from JSON or a compact string.

    Accepted examples:
      "1,2,3,...,20"
      "1 2 3 ... 20; 4 5 6 ... 23"
      "[[1,2,...,20], [4,5,...,23]]"
    """
    text = str(text).strip()
    if not text:
        raise ValueError("empty draw input")
    if text.startswith("["):
        payload = json.loads(text)
        if payload and isinstance(payload[0], int):
            payload = [payload]
        return [tuple(int(number) for number in row) for row in payload]
    rows: list[tuple[int, ...]] = []
    for raw_row in text.replace("\n", ";").split(";"):
        raw_row = raw_row.strip()
        if not raw_row:
            continue
        parts = raw_row.replace(",", " ").replace("，", " ").split()
        rows.append(tuple(int(part) for part in parts))
    if not rows:
        raise ValueError("no draw rows parsed")
    return rows


def context_from_draw_sequence(
    draws: Sequence[Sequence[int]],
    *,
    context_window: int,
    tokenizer: KenoTokenizer = DEFAULT_TOKENIZER,
    pad_mode: str = "repeat",
) -> np.ndarray:
    if context_window <= 0:
        raise ValueError("context_window must be positive")
    rows = [tuple(int(number) for number in row) for row in draws]
    if not rows:
        raise ValueError("at least one draw is required")
    vectors = [tokenizer.multi_hot(row) for row in rows]
    if len(vectors) < context_window:
        need = context_window - len(vectors)
        if pad_mode == "repeat":
            vectors = [vectors[0].copy() for _ in range(need)] + vectors
        elif pad_mode == "zero":
            vectors = [np.zeros(tokenizer.number_count, dtype=np.float32) for _ in range(need)] + vectors
        else:
            raise ValueError("pad_mode must be repeat or zero")
    else:
        vectors = vectors[-context_window:]
    return np.stack(vectors).astype(np.float32)


def probability_dict(probabilities: Sequence[float], ndigits: int = 6) -> dict[str, float]:
    return {str(index + 1): round(float(value), ndigits) for index, value in enumerate(probabilities)}


def format_model_output(
    probabilities: Sequence[float],
    ranking: Sequence[int],
    *,
    tickets: MappingLike | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ranking = [int(number) for number in ranking]
    return {
        "top5": ranking[:5],
        "top8": ranking[:8],
        "top12": ranking[:12],
        "top20": ranking[:20],
        "ranking": ranking,
        "probabilities": probability_dict(probabilities),
        "tickets": tickets or {},
        "metadata": metadata or {},
    }


# Simple structural alias without importing typing_extensions.
MappingLike = Mapping[str, Any]
