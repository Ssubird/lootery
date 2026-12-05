"""Audit 11: does adaptive allocation beat a fixed split, and by how much?

Compares, over the full history:
  * adaptive allocation (融合/冷号/残差, per-period counts, agreement bonus)
  * fixed 3/2/1 (the operator's stated rule)
  * reciprocal-rank fusion
  * fusion-line top-6
  * 6 uniform random numbers

6-number null: mean 1.5000 hits, sd 1.0265. The 复式 payout depends only on the hit
count, so the hit distribution is what matters, not the mean alone.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.evaluation import bet_structures  # noqa: E402
from co_data_mingpan.prediction import adaptive_allocation, meta_selector, user_rule  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
TOTAL = 6
NULL_MEAN = TOTAL * 20 / 80
NULL_SD = math.sqrt(TOTAL * 0.25 * 0.75 * (80 - TOTAL) / 79)
WEIGHTS = {"fusion": 1.0, "cold": 1.0, "residual": 0.8}


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    print(f"replaying {len(sample)} periods; null mean {NULL_MEAN:.4f}, sd {NULL_SD:.4f}")

    names = ["adaptive", "fixed_321", "rrf", "fusion_top6", "random6"]
    hits: dict[str, list[int]] = {name: [] for name in names}
    counts_seen: dict[str, int] = {}
    rng = np.random.default_rng(20261025)

    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        actual = settled[period]

        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        fusion = native.combine_scores(mingpan, data, 0.5, 1.5) if data else mingpan
        residual = native.residual_attention_scores(fusion)

        fusion_ranking = native.ranked_numbers(fusion)
        residual_ranking = native.ranked_numbers(residual)
        draws = [tuple(sorted(int(n) for n in r["numbers"])) for r in prior]
        cold_ranking = user_rule.cold_ranking(draws)

        decision = adaptive_allocation.allocate(
            {"fusion": fusion_ranking, "cold": cold_ranking, "residual": residual_ranking},
            total=TOTAL,
            weights=WEIGHTS,
        )
        for source, count in decision.counts.items():
            counts_seen[source] = counts_seen.get(source, 0) + count

        picks = {
            "adaptive": decision.numbers,
            "fixed_321": user_rule.select_user_rule(
                fusion_ranking=fusion_ranking,
                residual_ranking=residual_ranking,
                history=draws,
                total=TOTAL,
                split={"fusion": 3, "cold": 2, "residual": 1},
            ),
            "rrf": meta_selector.reciprocal_rank_fusion(
                {"fusion": fusion_ranking, "cold": cold_ranking, "residual": residual_ranking}
            )[:TOTAL],
            "fusion_top6": tuple(fusion_ranking[:TOTAL]),
            "random6": tuple(int(v) for v in rng.choice(80, size=TOTAL, replace=False) + 1),
        }
        for name, ticket in picks.items():
            hits[name].append(len(set(ticket) & actual))

    print()
    print(f"  {'selection':<14}{'mean':>8}{'lift':>9}{'z':>7}   {'P(>=3)':>8}{'P(>=4)':>8}{'P(>=5)':>8}{'P(6)':>7}")
    rows = []
    for name in names:
        arr = np.asarray(hits[name], dtype=np.float64)
        mean = float(arr.mean())
        z = (mean - NULL_MEAN) / (NULL_SD / math.sqrt(arr.size))
        dist = adaptive_allocation.hit_distribution(arr.astype(int).tolist())
        rows.append({"name": name, "mean": mean, "z": z, **dist})
        print(f"  {name:<14}{mean:>8.4f}{mean - NULL_MEAN:>+9.4f}{z:>+7.2f}   "
              f"{dist['p_ge3']:>8.2%}{dist['p_ge4']:>8.2%}{dist['p_ge5']:>8.3%}{dist['p_ge6']:>7.4%}")

    print()
    print(f"  adaptive per-source slot totals over {len(sample)} periods: {counts_seen}")
    total_slots = sum(counts_seen.values())
    if total_slots:
        print("  adaptive share: " + ", ".join(
            f"{name}={count/total_slots:.1%}" for name, count in counts_seen.items()))
    print("  (a fixed split would show exactly 50.0% / 33.3% / 16.7%)")

    print()
    print("  Exact 复式 payoff per hit count (12 yuan, 6 tickets):")
    for h in range(7):
        print(f"    {h}/6 -> {bet_structures.fushi_payout(TOTAL, 5, h):>7.0f} yuan")

    best = max(rows, key=lambda r: r["z"])
    m = len(rows)
    p_max = 1.0 - (1.0 - (0.5 * (1 - math.erf(best["z"] / math.sqrt(2))))) ** m
    print()
    print(f"  best by mean: {best['name']} (z={best['z']:+.2f}); max-of-{m} corrected p={p_max:.4f}")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "adaptive_allocation.json").write_text(
        json.dumps({"periods": len(sample), "null_mean": NULL_MEAN,
                    "adaptive_slots": counts_seen,
                    "selectors": [{**r, "mean": round(r["mean"], 6), "z": round(r["z"], 4)} for r in rows]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  wrote {out / 'adaptive_allocation.json'}")


if __name__ == "__main__":
    main()
