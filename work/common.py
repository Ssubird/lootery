"""Shared loaders for the 17500 text exports (kl8 / ssq)."""
from __future__ import annotations

from itertools import product
from math import comb
from pathlib import Path

import numpy as np

RAW = Path(r"D:\lootery\rawdata")

# kl8 tier layout after the 20 numbers + sales + pool: (play, [hit counts in file order])
KL8_TIERS = [
    (10, [10, 9, 8, 7, 6, 5, 0]),
    (9, [9, 8, 7, 6, 5, 4, 0]),
    (8, [8, 7, 6, 5, 4, 0]),
    (7, [7, 6, 5, 4, 0]),
    (6, [6, 5, 4, 3]),
    (5, [5, 4, 3]),
    (4, [4, 3, 2]),
    (3, [3, 2]),
    (2, [2]),
    (1, [1]),
]


def num(text: str) -> float:
    return float(text.replace(",", ""))


def load_kl8() -> list[dict]:
    rows = []
    for line in (RAW / "kl8_asc.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split()
        if len(f) < 24 or not f[0].isdigit():
            continue
        numbers = sorted(int(v) for v in f[2:22])
        if len(set(numbers)) != 20 or numbers[0] < 1 or numbers[-1] > 80:
            raise ValueError(f"bad draw {f[0]}")
        row = {"period": f[0], "date": f[1], "numbers": numbers, "sales": num(f[22]), "pool": num(f[23]), "tiers": {}}
        rest = f[24:]
        need = 2 * sum(len(h) for _, h in KL8_TIERS)
        if len(rest) >= need:
            i = 0
            for play, hits in KL8_TIERS:
                for h in hits:
                    row["tiers"][(play, h)] = (num(rest[i]), num(rest[i + 1]))
                    i += 2
        rows.append(row)
    rows.sort(key=lambda r: int(r["period"]))
    return rows


def kl8_matrix(rows: list[dict]) -> np.ndarray:
    mat = np.zeros((len(rows), 80), dtype=np.int8)
    for i, r in enumerate(rows):
        mat[i, np.array(r["numbers"]) - 1] = 1
    return mat


def load_ssq() -> list[dict]:
    rows = []
    for line in (RAW / "ssq_asc.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split()
        if len(f) != 31 or not f[0].isdigit():
            continue
        rows.append({
            "period": f[0], "date": f[1],
            "reds": sorted(int(v) for v in f[2:8]), "blue": int(f[8]),
            "sales": num(f[15]), "pool": num(f[16]),
            "tiers": [(num(f[17 + 2 * i]), num(f[18 + 2 * i])) for i in range(6)],
            "tail": (f[29], f[30]),
        })
    rows.sort(key=lambda r: int(r["period"]))
    return rows


def hyper_pmf(k: int, pool: int = 80, drawn: int = 20) -> list[float]:
    """P(exactly h of k picked numbers are drawn), h = 0..k."""
    total = comb(pool, k)
    return [comb(drawn, h) * comb(pool - drawn, k - h) / total for h in range(k + 1)]


def law_groups(groups, payout) -> dict[float, float]:
    """Exact payout law of tickets built on DISJOINT number groups (multivariate hypergeometric).

    groups: sizes of the groups; payout(hit_vector) -> yuan.  Returns {yuan: probability}.
    """
    used = sum(groups)
    total = comb(80, 20)
    law: dict[float, float] = {}
    for hv in product(*[range(g + 1) for g in groups]):
        s = sum(hv)
        if s > 20 or 20 - s > 80 - used:
            continue
        w = comb(80 - used, 20 - s)
        for g, h in zip(groups, hv):
            w *= comb(g, h)
        v = payout(hv)
        law[v] = law.get(v, 0.0) + w / total
    return law
