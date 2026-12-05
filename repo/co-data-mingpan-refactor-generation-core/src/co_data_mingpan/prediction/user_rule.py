"""The user's own selection rule, implemented literally.

The rule
--------
    fusion line a few  +  cold numbers a few  +  residual line a few  +  fill the rest
    -> 6 numbers -> 选五复式 (all C(6,5) = 6 tickets)

Why it is implemented even though the audit says the sources are at the null: it is
the operator's strategy and it is *not dishonest* — it is a deterministic, auditable
ranking rule. What matters is that it gets measured with the same rigour as every
other selector, so the number attached to it is real. ``analysis/a10_user_rule.py``
backtests it over the full history.

The split is explicit and configurable because "挑几个" is the only free parameter
in the rule; everything else is fixed by which line you read.
"""

from __future__ import annotations

import numpy as np

POOL_SIZE = 80
DRAW_SIZE = 20
DEFAULT_TOTAL = 6
DEFAULT_SPLIT = {"fusion": 3, "cold": 2, "residual": 1}
COLD_LOOKBACK = 80


def cold_ranking(history: list[list[int]] | tuple[tuple[int, ...], ...], *, lookback: int = COLD_LOOKBACK) -> tuple[int, ...]:
    """Numbers ordered coldest first: longest current absence from the draw.

    "Cold" means the number has not appeared for the most consecutive periods. A
    number that never appears inside ``lookback`` gets the maximum gap. Ties break on
    the number itself so the rule is deterministic.
    """
    gaps = {number: lookback for number in range(1, POOL_SIZE + 1)}
    window = list(history)[-lookback:]
    seen: dict[int, int] = {}
    for offset, draw in enumerate(reversed(window), start=1):
        for number in draw:
            value = int(number)
            if 1 <= value <= POOL_SIZE and value not in seen:
                seen[value] = offset - 1
    for number, age in seen.items():
        gaps[number] = age
    return tuple(sorted(gaps, key=lambda number: (-gaps[number], number)))


def select_user_rule(
    *,
    fusion_ranking: tuple[int, ...],
    residual_ranking: tuple[int, ...],
    history: list[list[int]] | tuple[tuple[int, ...], ...],
    total: int = DEFAULT_TOTAL,
    split: dict[str, int] | None = None,
    fill_seed: int | None = None,
) -> tuple[int, ...]:
    """Apply 融合 + 冷号 + 残差 and fill whatever is left.

    ``fill_seed=None`` fills deterministically from the fusion ranking (which is what
    "随便选" costs nothing to do reproducibly); pass a seed to fill randomly instead.
    Either way the fill carries no information, so the expected hit count is identical
    — the choice only affects reproducibility.
    """
    split = dict(DEFAULT_SPLIT if split is None else split)
    quota_total = sum(split.values())
    if quota_total > total:
        raise ValueError("split asks for more numbers than total")
    if total > POOL_SIZE:
        raise ValueError("total exceeds the pool")

    chosen: list[int] = []
    used: set[int] = set()

    def take(ranking: tuple[int, ...], count: int) -> None:
        added = 0
        for number in ranking:
            if added >= count:
                break
            value = int(number)
            if not 1 <= value <= POOL_SIZE or value in used:
                continue
            used.add(value)
            chosen.append(value)
            added += 1

    take(tuple(fusion_ranking), int(split.get("fusion", 0)))
    take(cold_ranking(history), int(split.get("cold", 0)))
    take(tuple(residual_ranking), int(split.get("residual", 0)))

    remaining = total - len(chosen)
    if remaining > 0:
        pool = [number for number in range(1, POOL_SIZE + 1) if number not in used]
        if fill_seed is None:
            ordered = [number for number in fusion_ranking if number in set(pool)] + pool
            filler = []
            for number in ordered:
                value = int(number)
                if value in pool and value not in filler:
                    filler.append(value)
                if len(filler) >= remaining:
                    break
        else:
            rng = np.random.default_rng(fill_seed)
            filler = [int(value) for value in rng.choice(pool, size=remaining, replace=False)]
        for value in filler[:remaining]:
            if value not in used:
                used.add(value)
                chosen.append(value)

    return tuple(sorted(chosen[:total]))


def describe_split(total: int = DEFAULT_TOTAL, split: dict[str, int] | None = None) -> dict[str, object]:
    split = dict(DEFAULT_SPLIT if split is None else split)
    return {
        "total": total,
        "fusion": int(split.get("fusion", 0)),
        "cold": int(split.get("cold", 0)),
        "residual": int(split.get("residual", 0)),
        "fill": total - sum(split.values()),
    }


__all__ = [
    "COLD_LOOKBACK",
    "DEFAULT_SPLIT",
    "DEFAULT_TOTAL",
    "cold_ranking",
    "describe_split",
    "select_user_rule",
]
