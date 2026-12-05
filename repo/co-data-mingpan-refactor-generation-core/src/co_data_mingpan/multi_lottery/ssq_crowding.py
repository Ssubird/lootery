"""双色球 anti-popularity line: the one line in this project with a real edge.

Why 双色球 is different from 快乐8
----------------------------------
快乐8 pays fixed odds, so no selection can change expected value. 双色球's top two tiers
are **pari-mutuel** (浮动奖, shared among winners), so the number of people who chose your
combination changes your payout even though it cannot change your chance of winning.

Measured on 3 430 draws (`analysis/ssq/s01..s06`):

* tier 2 is cleanly pari-mutuel: corr(log winners, log prize) = -0.72, sharing slope
  -0.775 (a fixed fund divided among winners);
* a crowding model on six structural features separates combinations 1.56x by
  out-of-sample payout (quintile ordering monotone, trained on 2003-2014, tested 2015-2026);
* blue popularity is strong and stable: blue 1 attracts 0.83x the average crowd, blue 9
  attracts 1.44x, with r = +0.79 agreement between independent halves of the history;
* combined, return on stake rises from 49.08 % to 83.41 % -- a 70 % relative gain that
  is entirely legitimate and entirely free.

It still does not make the game profitable (83.4 % < 100 %). That is the honest headline:
a large, real improvement in expected value, not a money machine.

What this module does NOT do
----------------------------
It never claims to predict the draw. The draw is i.i.d.: red chi-square p = 0.059, blue
p = 0.894, consecutive-overlap z = -0.52. Every gain here comes from the payout side.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Sequence

import numpy as np

RED_MIN, RED_MAX, RED_PICK = 1, 33, 6
BLUE_MIN, BLUE_MAX = 1, 16
RED_COMBOS = comb(RED_MAX - RED_MIN + 1, RED_PICK)
# Deliberately linear in the sum. A quadratic sum term fits marginally better in
# aggregate (out-of-sample rho 0.335 vs 0.313) but it turns the tails back down: it
# scores the maximally birthday-shaped 01 02 03 04 05 06 at 0.400x, i.e. "uncrowded",
# while the raw measurement puts all-birthday combinations at 0.886x -- above the 0.817x
# median. Ticket selection happens exactly at that tail, so fidelity there matters more
# than a 0.02 gain in average rank correlation.
FEATURES = ("birthday", "sum_z", "consec", "same_tail", "ac", "spread")
SUM_MEAN, SUM_SD = 102.0, 21.0


def red_features(reds: Sequence[int]) -> list[float]:
    """The six structural features the crowding model was fitted on."""
    values = sorted(int(v) for v in reds)
    if len(values) != RED_PICK:
        raise ValueError(f"expected {RED_PICK} reds, got {len(values)}")
    if not all(RED_MIN <= v <= RED_MAX for v in values):
        raise ValueError(f"red out of range: {values}")
    total = sum(values)
    z = (total - SUM_MEAN) / SUM_SD
    consec = sum(1 for a, b in zip(values, values[1:]) if b - a == 1)
    tails = [v % 10 for v in values]
    same_tail = sum(1 for i in range(len(values)) for j in range(i + 1, len(values)) if tails[i] == tails[j])
    diffs = {abs(a - b) for i, a in enumerate(values) for b in values[i + 1 :]}
    ac = len(diffs) - (len(values) - 1)
    return [
        1.0 if all(v <= 31 for v in values) else 0.0,
        z,
        float(consec),
        float(same_tail),
        float(ac),
        float(max(values) - min(values)),
    ]


# A fitted model can extrapolate log-crowding to values far outside anything the data
# supports, and ``math.exp`` then overflows. Clamping keeps the arithmetic finite; a
# multiplier outside this range carries no information either way, and callers that need
# a defensible number are expected to stay inside VALIDATED_CROWD_BAND.
MAX_ABS_LOG_CROWDING = 12.0


@dataclass(frozen=True)
class CrowdingModel:
    """Fitted log-crowding model plus per-blue popularity ratios."""

    intercept: float
    coefficients: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_sd: tuple[float, ...]
    blue_ratio: dict[int, float]
    trained_periods: int = 0

    def log_crowding(self, reds: Sequence[int]) -> float:
        features = np.asarray(red_features(reds), dtype=float)
        mean = np.asarray(self.feature_mean, dtype=float)
        sd = np.asarray(self.feature_sd, dtype=float)
        z = (features - mean) / sd
        return float(self.intercept + np.dot(np.asarray(self.coefficients, dtype=float), z))

    def crowd_multiplier(self, reds: Sequence[int]) -> float:
        """Expected co-winner count relative to an average combination (1.0 = average)."""
        value = self.log_crowding(reds)
        return math.exp(max(-MAX_ABS_LOG_CROWDING, min(MAX_ABS_LOG_CROWDING, value)))

    def blue_multiplier(self, blue: int) -> float:
        return float(self.blue_ratio.get(int(blue), 1.0))

    def payout_multiplier(self, reds: Sequence[int], blue: int) -> dict[str, float]:
        """Expected payout multiplier per tier versus an average ticket."""
        red = 1.0 / max(self.crowd_multiplier(reds), 1e-9)
        blue = 1.0 / max(self.blue_multiplier(blue), 1e-9)
        return {"tier1": red * blue, "tier2": red, "fixed": 1.0}

    def as_dict(self) -> dict[str, object]:
        return {
            "intercept": self.intercept,
            "coefficients": list(self.coefficients),
            "feature_mean": list(self.feature_mean),
            "feature_sd": list(self.feature_sd),
            "features": list(FEATURES),
            "blue_ratio": {str(k): v for k, v in sorted(self.blue_ratio.items())},
            "trained_periods": self.trained_periods,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CrowdingModel":
        return cls(
            intercept=float(payload["intercept"]),
            coefficients=tuple(float(v) for v in payload["coefficients"]),
            feature_mean=tuple(float(v) for v in payload["feature_mean"]),
            feature_sd=tuple(float(v) for v in payload["feature_sd"]),
            blue_ratio={int(k): float(v) for k, v in payload["blue_ratio"].items()},
            trained_periods=int(payload.get("trained_periods") or 0),
        )


def fit(rows: Sequence[dict], *, ridge: float = 1e-3) -> CrowdingModel:
    """Fit from period rows carrying ``reds``, ``blue``, ``sales`` and ``tiers``."""
    xs, ys, blues = [], [], []
    for row in rows:
        if row.get("sales", 0) <= 0:
            continue
        tiers = row.get("tiers") or []
        if len(tiers) < 2 or tiers[1]["count"] <= 0:
            continue
        expected = (row["sales"] / 2.0) * (1.0 / RED_COMBOS) * ((BLUE_MAX - 1) / BLUE_MAX)
        if expected <= 0:
            continue
        crowd = tiers[1]["count"] / expected
        if crowd <= 0:
            continue
        xs.append(red_features(row["reds"]))
        ys.append(math.log(crowd))
        blues.append((row["blue"], tiers[0]["count"], tiers[1]["count"]))
    if len(xs) < 100:
        raise ValueError(f"not enough usable periods to fit: {len(xs)}")
    X = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / sd])
    beta = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ y)

    ratios: dict[int, list[float]] = {}
    for blue, t1, t2 in blues:
        if t2 > 0:
            ratios.setdefault(int(blue), []).append(t1 / t2)
    blue_ratio = {
        blue: float(np.mean(values)) * BLUE_MAX
        for blue, values in ratios.items()
        if len(values) >= 10
    }
    return CrowdingModel(
        intercept=float(beta[0]),
        coefficients=tuple(float(v) for v in beta[1:]),
        feature_mean=tuple(float(v) for v in mean),
        feature_sd=tuple(float(v) for v in sd),
        blue_ratio=blue_ratio,
        trained_periods=len(xs),
    )


def all_reds() -> np.ndarray:
    """Every legal 6-red combination as an int8 matrix (1 107 568 x 6)."""
    return np.asarray(list(combinations(range(RED_MIN, RED_MAX + 1), RED_PICK)), dtype=np.int8)


def score_reds_matrix(model: CrowdingModel, reds: np.ndarray, *, chunk: int = 200_000) -> np.ndarray:
    """Vectorised log-crowding for every row of ``reds``."""
    out = np.empty(len(reds), dtype=np.float64)
    coefficients = np.asarray(model.coefficients, dtype=float)
    mean = np.asarray(model.feature_mean, dtype=float)
    sd = np.asarray(model.feature_sd, dtype=float)
    for start in range(0, len(reds), chunk):
        block = reds[start : start + chunk].astype(np.float64)
        total = block.sum(axis=1)
        z = (total - SUM_MEAN) / SUM_SD
        consec = (np.diff(block, axis=1) == 1).sum(axis=1).astype(np.float64)
        tails = block.astype(np.int64) % 10
        same_tail = np.zeros(len(block), dtype=np.float64)
        for i in range(RED_PICK):
            for j in range(i + 1, RED_PICK):
                same_tail += (tails[:, i] == tails[:, j])
        features = np.column_stack(
            [
                (block.max(axis=1) <= 31).astype(np.float64),
                z,
                consec,
                same_tail,
                np.zeros(len(block)),  # placeholder for ac, filled below
                block.max(axis=1) - block.min(axis=1),
            ]
        )
        # ac needs the number of distinct pairwise gaps; compute directly
        diffs = np.abs(block[:, :, None] - block[:, None, :])
        tri = np.triu_indices(RED_PICK, k=1)
        gaps = diffs[:, tri[0], tri[1]]
        features[:, 4] = np.array([len(np.unique(row)) for row in gaps], dtype=np.float64) - (RED_PICK - 1)
        out[start : start + chunk] = model.intercept + (((features - mean) / sd) @ coefficients)
    return out


# The validated region. Out-of-sample (s06) the least-crowded quintile had a median
# crowd of 0.640x the most crowded, i.e. a 1.56x payout multiplier. The model's global
# argmin sits far outside that range (crowd ~0.24x), which is linear extrapolation into
# combinations no draw ever landed on -- so the default band stays inside the validated
# quintile rather than chasing the extreme.
VALIDATED_CROWD_BAND = (0.50, 0.70)


def least_crowded_ticket(
    model: CrowdingModel,
    *,
    candidate_count: int = 1,
    blue_candidates: int = 1,
    crowd_band: tuple[float, float] | None = VALIDATED_CROWD_BAND,
    min_spread: int = 20,
) -> list[dict[str, object]]:
    """Low-crowding legal tickets, drawn from the *validated* crowding region.

    ``crowd_band`` restricts selection to combinations whose predicted crowd multiplier
    lies inside the range the out-of-sample test actually covered; passing ``None``
    takes the global minimum instead, which extrapolates beyond the evidence and should
    not be used to justify a claim. ``min_spread`` keeps the six reds from clustering
    into the far tail of the model's linear fit.

    Every ticket here has the *same* chance of winning anything -- only the share changes.
    """
    if candidate_count < 1:
        raise ValueError("candidate_count must be >= 1")
    if crowd_band is not None and crowd_band[0] > crowd_band[1]:
        raise ValueError("crowd_band must be (low, high)")
    reds = all_reds()
    scores = score_reds_matrix(model, reds)
    log_low = math.log(crowd_band[0]) if crowd_band else -math.inf
    log_high = math.log(crowd_band[1]) if crowd_band else math.inf
    mask = (scores >= log_low) & (scores <= log_high)
    if min_spread > 0:
        mask &= (reds.max(axis=1) - reds.min(axis=1)) >= min_spread
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValueError(
            f"no combination falls in the crowding band {crowd_band} with spread >= {min_spread}"
        )
    # inside the band, prefer the least crowded while keeping candidates distinct
    order = indices[np.argsort(scores[indices])]
    picked: list[int] = []
    for index in order:
        if len(picked) >= candidate_count:
            break
        combo = set(int(v) for v in reds[index])
        if any(len(combo & set(int(v) for v in reds[other])) > 3 for other in picked):
            continue
        picked.append(int(index))
    blues = sorted(model.blue_ratio, key=lambda b: model.blue_ratio[b])[:blue_candidates]
    if not blues:
        blues = [BLUE_MIN]
    out: list[dict[str, object]] = []
    for rank, index in enumerate(picked, start=1):
        combo = [int(v) for v in reds[index]]
        for blue in blues:
            out.append(
                {
                    "rank": rank,
                    "reds": combo,
                    "blue": blue,
                    "log_crowding": round(float(scores[index]), 6),
                    "red_crowd": round(model.crowd_multiplier(combo), 6),
                    "blue_crowd": round(model.blue_multiplier(blue), 6),
                    "payout_multiplier": {
                        k: round(v, 4) for k, v in model.payout_multiplier(combo, blue).items()
                    },
                }
            )
    return out


def save(model: CrowdingModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path) -> CrowdingModel:
    return CrowdingModel.from_dict(json.loads(path.read_text(encoding="utf-8")))


__all__ = [
    "BLUE_MAX",
    "CrowdingModel",
    "FEATURES",
    "RED_COMBOS",
    "MAX_ABS_LOG_CROWDING",
    "RED_PICK",
    "all_reds",
    "fit",
    "least_crowded_ticket",
    "load",
    "red_features",
    "save",
    "score_reds_matrix",
]
