"""双色球 daily plan and drift tracking.

The anti-popularity model is only worth using while it keeps predicting crowding
correctly, so this module does three things and keeps them together:

1. **Daily plan** -- fit or load the crowding model, produce the least-crowded legal
   tickets inside the validated band, and record them.
2. **Walk-forward validation** -- refit on everything before a block of periods, then
   score that block. Never fit on data it is about to score. This is the only honest
   measure of whether the edge still exists.
3. **Drift monitor** -- the rank correlation between predicted and realised crowding on
   a rolling window. If it decays toward zero the edge is gone and the plan must say so
   rather than keep printing confident multipliers.

Realised crowding for a period is the tier-2 (中6红) winner count divided by the number
of tickets that would have won it if players picked uniformly. That isolates red
combination popularity, with no blue confound.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from . import ssq_crowding

RED_MAX, RED_PICK, BLUE_MAX = 33, 6, 16
RED_COMBOS = math.comb(RED_MAX, RED_PICK)
P_BLUE_MISS = (BLUE_MAX - 1) / BLUE_MAX
# A correlation below this means the model has stopped separating crowded from
# uncrowded combinations and the plan should stop claiming a multiplier.
MIN_USABLE_CORRELATION = 0.05


def realised_crowding(row: dict) -> float | None:
    """Tier-2 winners divided by the uniform-player expectation."""
    if row.get("sales", 0) <= 0:
        return None
    tiers = row.get("tiers") or []
    if len(tiers) < 2 or tiers[1]["count"] <= 0:
        return None
    expected = (row["sales"] / 2.0) * (1.0 / RED_COMBOS) * P_BLUE_MISS
    if expected <= 0:
        return None
    return tiers[1]["count"] / expected


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 3:
        return float("nan")
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    x -= x.mean()
    y -= y.mean()
    denom = float(np.sqrt((x**2).sum() * (y**2).sum()))
    return float((x * y).sum() / denom) if denom else float("nan")


@dataclass(frozen=True)
class WalkForwardPoint:
    period: str
    predicted: float
    realised: float


def walk_forward(
    rows: Sequence[dict],
    *,
    refit_every: int = 200,
    min_train: int = 400,
) -> dict[str, object]:
    """Refit on the past, score the future, in blocks.

    Returns the per-period predicted and realised log-crowding plus correlations over
    the whole out-of-sample span and over the most recent window. A model fitted on all
    the data and scored on all the data would report a meaningless number here.
    """
    if refit_every < 10:
        raise ValueError("refit_every must be >= 10")
    ordered = sorted(rows, key=lambda row: int(row["period"]))
    points: list[WalkForwardPoint] = []
    model = None
    last_fit_index = 0
    for index, row in enumerate(ordered):
        if index < min_train:
            continue
        if model is None or index - last_fit_index >= refit_every:
            model = ssq_crowding.fit(ordered[:index])
            last_fit_index = index
        realised = realised_crowding(row)
        if realised is None or realised <= 0:
            continue
        try:
            predicted_log = model.log_crowding(row["reds"])
        except (ValueError, KeyError):
            continue
        points.append(
            WalkForwardPoint(
                period=str(row["period"]),
                predicted=predicted_log,
                realised=math.log(realised),
            )
        )
    if not points:
        return {"points": 0, "note": "not enough settled periods for walk-forward"}
    predicted = [p.predicted for p in points]
    realised = [p.realised for p in points]
    overall = spearman(predicted, realised)
    recent_n = min(500, len(points))
    recent = spearman(predicted[-recent_n:], realised[-recent_n:])
    usable = bool(recent == recent and recent > MIN_USABLE_CORRELATION)
    return {
        "points": len(points),
        "first_period": points[0].period,
        "last_period": points[-1].period,
        "rho_all": overall,
        "rho_recent": recent,
        "recent_window": recent_n,
        "usable": usable,
        "min_usable_correlation": MIN_USABLE_CORRELATION,
        "series": [
            {"period": p.period, "predicted": round(p.predicted, 6), "realised": round(p.realised, 6)}
            for p in points[-120:]
        ],
    }


def build_plan(
    rows: Sequence[dict],
    *,
    candidate_count: int = 3,
    blue_candidates: int = 2,
    model: ssq_crowding.CrowdingModel | None = None,
) -> dict[str, object]:
    """Fit (or accept) the model and produce the tickets plus the honesty envelope.

    If the fitted model has no combination inside the validated crowding band -- which a
    degenerate refit can do -- the plan falls back to the model's own minimum and says so
    rather than failing the daily refresh or silently presenting extrapolation as
    validated.
    """
    ordered = sorted(rows, key=lambda row: int(row["period"]))
    if model is None:
        model = ssq_crowding.fit(ordered)
    band_fallback = False
    try:
        tickets = ssq_crowding.least_crowded_ticket(
            model,
            candidate_count=candidate_count,
            blue_candidates=blue_candidates,
        )
    except ValueError:
        band_fallback = True
        tickets = ssq_crowding.least_crowded_ticket(
            model,
            candidate_count=candidate_count,
            blue_candidates=blue_candidates,
            crowd_band=None,
        )
    validation = walk_forward(ordered)
    last = ordered[-1] if ordered else {}
    return {
        "game": "ssq",
        "last_period": str(last.get("period") or ""),
        "last_date": str(last.get("date") or ""),
        "model": {
            "trained_periods": model.trained_periods,
            "features": list(ssq_crowding.FEATURES),
            "coefficients": [round(v, 6) for v in model.coefficients],
            "blue_ratio": {str(k): round(v, 4) for k, v in sorted(model.blue_ratio.items())},
        },
        "band": list(ssq_crowding.VALIDATED_CROWD_BAND),
        "band_fallback": band_fallback,
        "band_note": (
            "没有任何组合落在已验证拥挤区间内，已退化为模型最小值（外推，仅供参考）。"
            if band_fallback
            else "号码取自已验证拥挤区间，未外推。"
        ),
        "tickets": tickets,
        "validation": {k: v for k, v in validation.items() if k != "series"},
        "validation_series": validation.get("series", []),
        "claim": _claim(validation),
    }


def _claim(validation: dict[str, object]) -> dict[str, object]:
    """What the plan is allowed to assert, given the drift check."""
    usable = bool(validation.get("usable"))
    rho = validation.get("rho_recent")
    if not validation.get("points"):
        return {
            "status": "unverified",
            "text": "样本外样本不足，暂不声称任何倍数优势。",
        }
    if not usable:
        return {
            "status": "decayed",
            "text": (
                f"最近样本外秩相关 rho={rho:.3f} 低于门槛 {MIN_USABLE_CORRELATION}，"
                "模型已失去区分拥挤度的能力，倍数不可信。"
            ),
        }
    return {
        "status": "active",
        "text": (
            f"最近样本外秩相关 rho={rho:.3f}（门槛 {MIN_USABLE_CORRELATION}），"
            "模型仍在区分拥挤度；倍数按已验证区间给出，不外推极值。"
        ),
    }


def write_plan(plan: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")


def read_plan(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "MIN_USABLE_CORRELATION",
    "WalkForwardPoint",
    "build_plan",
    "read_plan",
    "realised_crowding",
    "spearman",
    "walk_forward",
    "write_plan",
]
