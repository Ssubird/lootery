"""Audit 10: measure the user's own rule over the full history.

Rule under test: 融合线 + 冷号 + 残差线 + 剩余随便补 -> 6 numbers -> 选五复式.

Null for a 6-number pick is 1.50 hits, sd 1.0268 per period. Also reported: the exact
复式 payout distribution, because that is what the money actually follows.

Comparators: fusion-line top-6 (a single source) and 6 uniform random numbers.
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
from co_data_mingpan.prediction import user_rule  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
TOTAL = 6
NULL_MEAN = TOTAL * 20 / 80
NULL_SD = math.sqrt(TOTAL * 0.25 * 0.75 * (80 - TOTAL) / 79)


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
    print(f"replaying {len(sample)} periods; {TOTAL}-number null mean {NULL_MEAN:.4f}, sd {NULL_SD:.4f}")

    hits: dict[str, list[int]] = {"user_rule": [], "fusion_top6": [], "random6": []}
    payouts: dict[str, list[float]] = {"user_rule": [], "fusion_top6": [], "random6": []}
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
        history_draws = [tuple(sorted(int(n) for n in r["numbers"])) for r in prior]

        picks = {
            "user_rule": user_rule.select_user_rule(
                fusion_ranking=fusion_ranking,
                residual_ranking=residual_ranking,
                history=history_draws,
            ),
            "fusion_top6": tuple(fusion_ranking[:TOTAL]),
            "random6": tuple(int(v) for v in rng.choice(80, size=TOTAL, replace=False) + 1),
        }
        for name, ticket in picks.items():
            count = len(set(ticket) & actual)
            hits[name].append(count)
            payouts[name].append(bet_structures.fushi_payout(TOTAL, 5, count))

    print()
    print(f"  {'selection':<14}{'n':>6}{'mean':>9}{'lift':>9}{'z':>8}{'95% CI':>20}{'P(>=4)':>9}{'P(>=5)':>9}")
    rows = []
    for name, values in hits.items():
        arr = np.asarray(values, dtype=np.float64)
        mean = float(arr.mean())
        z = (mean - NULL_MEAN) / (NULL_SD / math.sqrt(arr.size))
        half = 1.96 * NULL_SD / math.sqrt(arr.size)
        p_ge4 = float((arr >= 4).mean())
        p_ge5 = float((arr >= 5).mean())
        rows.append({"name": name, "n": int(arr.size), "mean": mean, "z": z,
                     "p_ge4": p_ge4, "p_ge5": p_ge5, "mean_payout": float(np.mean(payouts[name]))})
        print(f"  {name:<14}{arr.size:>6}{mean:>9.4f}{mean - NULL_MEAN:>+9.4f}{z:>+8.2f}"
              f"{'[' + format(mean - half, '.4f') + ', ' + format(mean + half, '.4f') + ']':>20}"
              f"{p_ge4:>9.2%}{p_ge5:>9.3%}")

    print()
    print("=" * 96)
    print("Money view: 6 numbers, 选五复式, 12 yuan a period")
    print("=" * 96)
    stats = bet_structures.fushi_stats(TOTAL, 5)
    print(f"  exact RTP {stats.rtp:.4%}  |  win-anything {stats.p_any_prize:.2%}  |  "
          f"P(>=1000) {stats.p_top_tier:.5%}  |  max {stats.max_payout:,.0f}")
    for name in ("user_rule", "fusion_top6", "random6"):
        arr = np.asarray(payouts[name], dtype=np.float64)
        stake = 12.0 * arr.size
        print(f"  {name:<14} realised ROI {arr.sum()/stake - 1:>+8.2%}  "
              f"(payout {arr.sum():>9,.0f} on stake {stake:>7,.0f})")
    print()
    print("  Realised ROI on a few hundred periods is dominated by whether a 5-hit or")
    print("  6-hit landed; it is not an estimate of edge. The hit-count CI above is.")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "user_rule.json").write_text(
        json.dumps(
            {"periods": len(sample), "total": TOTAL, "split": user_rule.describe_split(TOTAL),
             "null_mean": NULL_MEAN, "null_sd": NULL_SD,
             "selectors": [{**r, "mean": round(r["mean"], 6), "z": round(r["z"], 4)} for r in rows]},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  wrote {out / 'user_rule.json'}")


if __name__ == "__main__":
    main()
