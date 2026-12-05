"""Stage126: build per-period dataset for main-arch 6-code fushi (xuan5) study.

For every walk-forward OOS period this reconstructs:
  - the authoritative 20-number draw (from raw history),
  - the candidate pool (union of the 11 policy tickets),
  - a per-number main-arch strength signal (consensus weighted by per-policy
    score, scaled so wildly different policy score ranges are comparable),
  - the raw per-policy ticket/hits.

A row-vs-history sanity recompute is recorded; mismatches are reported, never
hidden.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from typing import Any

DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(DIR, exist_ok=True)

ROOT = os.path.abspath(os.path.join(DIR, "..", ".."))
ROWS_PATH = os.path.join(
    ROOT, "reports", "experiments", "v83_stage39_topk30_20260521", "stage39_verifier_rows.json"
)
HISTORY_PATH = os.path.join(ROOT, "data", "raw", "keno8_history.json")
OUTPUT_PATH = os.path.join(DIR, "dataset.json")

# Per-policy scores live on incompatible scales (consensus_ticket ~27 vs
# ml_verifier <1 vs raw_top5/front8_top5 ==0). Min-max scaling each policy to a
# unit weight before pooling stops the high-magnitude policies from drowning the
# rest, and gives every number at least its raw consensus count.
SCORE_FLOOR_WEIGHT = 1.0


def _load(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _draw_lookup(history: list[dict]) -> dict[str, list[int]]:
    return {h["period"]: sorted(h["numbers"]) for h in history}


def _scale_scores(period_rows: list[dict]) -> dict[str, float]:
    """Map each policy -> unit weight in [SCORE_FLOOR_WEIGHT, 2.0].

    Within a single period, normalise across the 11 policies so a high-scoring
    policy contributes ~2x weight and the lowest ~1x. All-equal (e.g. all-zero)
    scores collapse to the floor weight for every policy.
    """
    scores = {r["policy"]: float(r["score"]) for r in period_rows}
    lo, hi = min(scores.values()), max(scores.values())
    span = hi - lo
    if span <= 0:
        return {policy: SCORE_FLOOR_WEIGHT for policy in scores}
    return {
        policy: SCORE_FLOOR_WEIGHT + (value - lo) / span
        for policy, value in scores.items()
    }


def _pool_scored(period_rows: list[dict], policy_weight: dict[str, float]) -> dict[str, float]:
    """Weighted appearance strength per number across the 11 tickets."""
    strength: dict[int, float] = defaultdict(float)
    for row in period_rows:
        weight = policy_weight[row["policy"]]
        for number in row["ticket"]:
            strength[int(number)] += weight
    return {str(num): round(strength[num], 6) for num in sorted(strength)}


def _per_policy(period_rows: list[dict]) -> list[dict]:
    return [
        {
            "policy": row["policy"],
            "ticket": sorted(int(n) for n in row["ticket"]),
            "hits": int(row["hits"]),
        }
        for row in sorted(period_rows, key=lambda r: r["policy"])
    ]


def _check_period(period_rows: list[dict], draw20: list[int]) -> list[dict]:
    """Recompute each policy's hits from history; collect mismatches."""
    draw_set = set(draw20)
    mismatches = []
    for row in period_rows:
        recomputed = len(set(int(n) for n in row["ticket"]) & draw_set)
        if recomputed != int(row["hits"]):
            mismatches.append(
                {
                    "period": row["period"],
                    "policy": row["policy"],
                    "rows_hits": int(row["hits"]),
                    "recomputed_hits": recomputed,
                }
            )
    return mismatches


def _build_record(period: str, period_rows: list[dict], draw20: list[int]) -> dict:
    policy_weight = _scale_scores(period_rows)
    pool = sorted({int(n) for row in period_rows for n in row["ticket"]})
    return {
        "period": period,
        "draw20": draw20,
        "pool": pool,
        "pool_scored": _pool_scored(period_rows, policy_weight),
        "per_policy": _per_policy(period_rows),
    }


def build() -> dict:
    rows = _load(ROWS_PATH)
    draws = _draw_lookup(_load(HISTORY_PATH))

    by_period: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_period[row["period"]].append(row)

    records, all_mismatches, pool_sizes = [], [], []
    for period in sorted(by_period):
        if period not in draws:
            raise KeyError(f"period {period} absent from history (authoritative draw missing)")
        draw20 = draws[period]
        period_rows = by_period[period]
        all_mismatches.extend(_check_period(period_rows, draw20))
        record = _build_record(period, period_rows, draw20)
        pool_sizes.append(len(record["pool"]))
        records.append(record)

    payload = {
        "meta": {
            "rows_path": os.path.relpath(ROWS_PATH, ROOT).replace("\\", "/"),
            "history_path": os.path.relpath(HISTORY_PATH, ROOT).replace("\\", "/"),
            "n_periods": len(records),
            "pool_size_stats": {
                "min": min(pool_sizes),
                "median": statistics.median(pool_sizes),
                "max": max(pool_sizes),
            },
            "sanity": {
                "mismatches": all_mismatches,
                "consistent": not all_mismatches,
            },
        },
        "records": records,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    result = build()
    meta = result["meta"]
    print("n_periods:", meta["n_periods"])
    print("pool_size_stats:", meta["pool_size_stats"])
    print("sanity consistent:", meta["sanity"]["consistent"])
    print("n_mismatches:", len(meta["sanity"]["mismatches"]))
    if meta["sanity"]["mismatches"]:
        for m in meta["sanity"]["mismatches"][:20]:
            print("  MISMATCH", m)
    print("output:", OUTPUT_PATH)
