"""Tokenizer/label helpers for Keno8 numbers.

The model is not a text GPT.  It represents each draw as an 80-dimensional
multi-hot vector and can also expose stable integer tokens for future sequence
experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER

PAD_TOKEN = 0
NUMBER_OFFSET = 1
VOCAB_SIZE = KENO8_MAX_NUMBER + NUMBER_OFFSET


@dataclass(frozen=True)
class KenoTokenizer:
    min_number: int = KENO8_MIN_NUMBER
    max_number: int = KENO8_MAX_NUMBER

    @property
    def number_count(self) -> int:
        return self.max_number - self.min_number + 1

    @property
    def vocab_size(self) -> int:
        return self.number_count + 1

    def number_to_token(self, number: int) -> int:
        self.validate_number(number)
        return int(number - self.min_number + NUMBER_OFFSET)

    def token_to_number(self, token: int) -> int:
        if token == PAD_TOKEN:
            raise ValueError("PAD token has no Keno number")
        number = int(token + self.min_number - NUMBER_OFFSET)
        self.validate_number(number)
        return number

    def encode_numbers(self, numbers: Sequence[int], *, sorted_unique: bool = True) -> tuple[int, ...]:
        values = sorted(set(int(number) for number in numbers)) if sorted_unique else [int(number) for number in numbers]
        return tuple(self.number_to_token(number) for number in values)

    def decode_tokens(self, tokens: Sequence[int]) -> tuple[int, ...]:
        return tuple(self.token_to_number(token) for token in tokens if int(token) != PAD_TOKEN)

    def multi_hot(self, numbers: Sequence[int], dtype: type = np.float32) -> np.ndarray:
        vector = np.zeros(self.number_count, dtype=dtype)
        for number in numbers:
            self.validate_number(int(number))
            vector[int(number) - self.min_number] = 1
        return vector

    def numbers_from_multi_hot(self, vector: Sequence[float], threshold: float = 0.5) -> tuple[int, ...]:
        arr = np.asarray(vector)
        if arr.shape[-1] != self.number_count:
            raise ValueError(f"expected last dimension {self.number_count}, got {arr.shape}")
        return tuple(self.min_number + int(index) for index, value in enumerate(arr) if float(value) >= threshold)

    def top_numbers(self, scores: Sequence[float], top_k: int = 20) -> tuple[int, ...]:
        arr = np.asarray(scores, dtype=np.float64)
        if arr.shape[-1] != self.number_count:
            raise ValueError(f"expected {self.number_count} scores, got {arr.shape}")
        indices = sorted(range(self.number_count), key=lambda idx: (-arr[idx], idx))[:top_k]
        return tuple(self.min_number + index for index in indices)

    def validate_number(self, number: int) -> None:
        if number < self.min_number or number > self.max_number:
            raise ValueError(f"Keno8 number out of range: {number}")


DEFAULT_TOKENIZER = KenoTokenizer()
