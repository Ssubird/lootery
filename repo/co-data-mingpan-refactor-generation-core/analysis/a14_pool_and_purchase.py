"""Audit 14: pool composition, residual-line independence, and the purchase menu.

Three questions the operator raised:

A. Does *how* a 16-number pool is composed matter for its hit count? Compare
   fusion-only / three-source mix / fusion+random fill / pure random. Theory says
   any 16 distinct numbers have the same hypergeometric hit distribution, so the
   composition must be irrelevant -- this measures it instead of asserting it.

B. Is the residual line an independent input, or a monotone transform of the fusion
   line? If they are nearly rank-identical then the 3/2/1 split is really 4/2/0 and
   one slot is being spent twice.

C. Given a fixed 12-yuan budget, what are the purchase structures actually available,
   and what does each one buy? Expected value is the same by law; the choice is over
   win frequency, top-tier chance, and best case.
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
from co_data_mingpan.prediction.user_rule import cold_ranking  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
WIDTH = 16
BUDGET = 12.0


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def spearman(a: dict[int, int], b: dict[int, int]) -> float:
    """Rank correlation between two rankings over the same number set."""
    numbers = sorted(a)
    ra = np.array([a[n] for n in numbers], dtype=float)
    rb = np.array([b[n] for n in numbers], dtype=float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / denom) if denom else 0.0


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    n = len(sample)
    print(f"replaying {n} periods; pool width {WIDTH}")

    variants = ("fusion_only", "mixed_sources", "fusion_plus_random", "pure_random")
    pool_hits: dict[str, list[int]] = {name: [] for name in variants}
    rank_corrs: dict[str, list[float]] = {"residual_vs_fusion": [], "cold_vs_fusion": []}
    top_overlap: list[int] = []
    rng = np.random.default_rng(20261025)

    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        actual = settled[period]

        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        fusion = native.combine_scores(mingpan, data, 0.5, 1.5) if data else mingpan
        residual = native.residual_attention_scores(fusion)

        fusion_list = native.ranked_numbers(fusion)
        residual_list = native.ranked_numbers(residual)
        draws = [tuple(sorted(int(v) for v in r["numbers"])) for r in prior]
        cold_list = cold_ranking(draws)

        def fill_from(sequence, exclude, need):
            out = []
            for number in sequence:
                if number not in exclude:
                    exclude.add(number)
                    out.append(number)
                if len(out) >= need:
                    break
            return out

        # A1: fusion only
        a1 = list(fusion_list[:WIDTH])
        # A2: three-source mix, 8/4/4
        used: set[int] = set()
        a2 = list(fusion_list[:8])
        used.update(a2)
        a2 += fill_from(residual_list, used, 4)
        a2 += fill_from(cold_list, used, WIDTH - len(a2))
        # A3: fusion top 12 + random fill
        used = set(fusion_list[:12])
        a3 = list(fusion_list[:12])
        pool = [v for v in range(1, 81) if v not in used]
        a3 += [int(v) for v in rng.choice(pool, size=WIDTH - 12, replace=False)]
        # A4: pure random
        a4 = [int(v) for v in rng.choice(80, size=WIDTH, replace=False) + 1]

        for name, numbers in zip(variants, (a1, a2, a3, a4)):
            pool_hits[name].append(len(set(numbers) & actual))

        fusion_rank = {num: pos for pos, num in enumerate(fusion_list)}
        rank_corrs["residual_vs_fusion"].append(
            spearman(fusion_rank, {num: pos for pos, num in enumerate(residual_list)})
        )
        rank_corrs["cold_vs_fusion"].append(
            spearman(fusion_rank, {num: pos for pos, num in enumerate(cold_list)})
        )
        top_overlap.append(len(set(fusion_list[:6]) & set(residual_list[:6])))

    print()
    print("=" * 96)
    print(f"A. Pool composition at width {WIDTH} -- does it change the hit count?")
    print("=" * 96)
    null_mean = WIDTH * 20 / 80
    null_sd = math.sqrt(WIDTH * 0.25 * 0.75 * (80 - WIDTH) / 79)
    print(f"  theoretical mean {null_mean:.4f}, sd {null_sd:.4f}")
    print(f"  {'composition':<22}{'mean':>8}{'lift':>9}{'z':>7}{'P(>=5)':>9}{'P(>=8)':>9}")
    for name in variants:
        arr = np.asarray(pool_hits[name], dtype=np.float64)
        mean = float(arr.mean())
        z = (mean - null_mean) / (null_sd / math.sqrt(n))
        print(f"  {name:<22}{mean:>8.4f}{mean - null_mean:>+9.4f}{z:>+7.2f}"
              f"{float((arr >= 5).mean()):>9.2%}{float((arr >= 8).mean()):>9.2%}")
    print()
    print("  Every composition sits on the same hypergeometric law. Composition is a")
    print("  statement about WHICH numbers you hold, not how many you catch.")

    print()
    print("=" * 96)
    print("B. Is the residual line an independent input?")
    print("=" * 96)
    for key, values in rank_corrs.items():
        arr = np.asarray(values, dtype=np.float64)
        print(f"  {key:<24} mean rho = {arr.mean():+.4f}  (min {arr.min():+.3f}, max {arr.max():+.3f})")
    overlap = np.asarray(top_overlap, dtype=np.float64)
    print(f"  top-6 overlap fusion/residual: mean {overlap.mean():.2f}/6  "
          f"(chance would be 6*6/80 = 0.45)")
    print()
    print("  rho near 1 means the residual line is a monotone transform of the fusion")
    print("  line: it would add no independent information and one 3/2/1 slot is wasted.")

    print()
    print("=" * 96)
    print(f"C. Purchase menu at a fixed {BUDGET:.0f}-yuan budget")
    print("=" * 96)
    tickets = int(BUDGET // 2)
    print(f"  {tickets} tickets, 2 yuan each. Expected value is ~57.5% everywhere, so the")
    print("  choice is over frequency, top-tier chance and best case.")
    print()
    print(f"  {'structure':<24}{'RTP':>9}{'P(any prize)':>14}{'P(top tier)':>13}{'max payout':>12}{'sd':>9}")
    menu = []
    menu.append(bet_structures.fushi_stats(6, 5))
    for play in (1, 2, 3, 4, 5, 6, 7, 8):
        if play * tickets <= 80:
            menu.append(bet_structures.independent_stats(play, tickets))
    for stats in sorted(menu, key=lambda s: -s.p_any_prize):
        print(f"  {stats.label:<24}{stats.rtp:>9.4%}{stats.p_any_prize:>14.2%}"
              f"{stats.p_top_tier:>13.5%}{stats.max_payout:>12,.0f}{stats.payout_sd:>9.2f}")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool_composition.json").write_text(
        json.dumps(
            {
                "periods": n,
                "width": WIDTH,
                "null_mean": null_mean,
                "composition": {
                    name: {
                        "mean": round(float(np.mean(pool_hits[name])), 4),
                        "p_ge5": round(float(np.mean(np.asarray(pool_hits[name]) >= 5)), 6),
                        "p_ge8": round(float(np.mean(np.asarray(pool_hits[name]) >= 8)), 6),
                    }
                    for name in variants
                },
                "rank_correlation": {
                    key: round(float(np.mean(values)), 6) for key, values in rank_corrs.items()
                },
                "top6_overlap": round(float(overlap.mean()), 4),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'pool_composition.json'}")


if __name__ == "__main__":
    main()
