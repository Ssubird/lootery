"""Preference labels for the pairwise ticket verifier."""

from __future__ import annotations

from typing import Mapping

PREF_WEIGHTS = {
    "hit4_plus": 0.50,
    "hits_ratio": 0.25,
    "roi_no5_normalized": 0.20,
    "drawdown_proxy": -0.05,
}
PAIR_MARGIN = 0.05


def preference_score(ticket_eval: Mapping[str, float | int], *, roi_mean: float, roi_std: float) -> float:
    hits = int(ticket_eval["hits"])
    hit4_plus = 1.0 if hits >= 4 else 0.0
    hits_ratio = hits / 5.0
    if hits == 5:
        roi_norm = 0.0
        drawdown = 0.0
    else:
        net_no5 = float(ticket_eval["net_profit_no_hit5"])
        roi_norm = (net_no5 - float(roi_mean)) / max(float(roi_std), 1e-6)
        drawdown = 0.5 if hits == 0 else (0.2 if hits == 1 else 0.0)
    return float(
        PREF_WEIGHTS["hit4_plus"] * hit4_plus
        + PREF_WEIGHTS["hits_ratio"] * hits_ratio
        + PREF_WEIGHTS["roi_no5_normalized"] * roi_norm
        + PREF_WEIGHTS["drawdown_proxy"] * drawdown
    )
