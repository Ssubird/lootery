"""Audit 16: is there a "+/-1 near-miss" structure in our picks?

The operator reports a real habit: after picking numbers they manually shift some by
+1 or -1, because "our numbers always land near the drawn numbers".

That is a falsifiable claim about geometry, and it has a sharp test. Widening a pick by
+/-1 always increases hits, because it covers more numbers -- that part is arithmetic.
The question is whether the *added* numbers are better than random:

    expansion efficiency = (hits(expanded) - hits(base)) / (added_count * 0.25)

* efficiency ~ 1.0 -> the added neighbours are ordinary numbers; +/-1 is just widening.
* efficiency > 1.0 -> our picks really sit beside the draw, and the operator's manual
  tweak is real information.

Also tested: the raw distance from our picks to the nearest drawn number, against the
same statistic for random picks of identical size.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.prediction.user_rule import cold_ranking, select_user_rule  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
POOL = 80
P_HIT = 20 / 80


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def expand(numbers, radius: int = 1) -> set[int]:
    out: set[int] = set()
    for number in numbers:
        for delta in range(-radius, radius + 1):
            value = number + delta
            if 1 <= value <= POOL:
                out.add(value)
    return out


def nearest_distance(numbers, actual: set[int]) -> float | None:
    if not actual:
        return None
    return float(min(min(abs(n - a) for a in actual) for n in numbers))


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    n = len(sample)
    rng = np.random.default_rng(20261025)
    print(f"replaying {n} periods")

    series: dict[str, list[float]] = {
        "ours6": [], "ours6_expanded": [], "fusion16": [], "fusion16_expanded": [],
        "radius2_ours6": [], "random_matched_ours": [],
        "dist_ours": [], "dist_random": [],
    }
    widths: dict[str, list[int]] = {"ours6_expanded": [], "fusion16_expanded": [], "radius2_ours6": []}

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
        draws = [tuple(sorted(int(v) for v in r["numbers"])) for r in prior]

        ours = select_user_rule(
            fusion_ranking=fusion_ranking,
            residual_ranking=residual_ranking,
            history=draws,
            total=6,
            split={"fusion": 3, "cold": 2, "residual": 1},
        )
        pool16 = tuple(fusion_ranking[:16])

        ours1 = expand(ours, 1)
        pool1 = expand(pool16, 1)
        ours2 = expand(ours, 2)

        series["ours6"].append(len(set(ours) & actual))
        series["ours6_expanded"].append(len(ours1 & actual))
        series["fusion16"].append(len(set(pool16) & actual))
        series["fusion16_expanded"].append(len(pool1 & actual))
        series["radius2_ours6"].append(len(ours2 & actual))
        widths["ours6_expanded"].append(len(ours1))
        widths["fusion16_expanded"].append(len(pool1))
        widths["radius2_ours6"].append(len(ours2))

        # matched random control: same *width* as the expanded set
        control = set()
        while len(control) < len(ours1):
            control.add(int(rng.integers(1, POOL + 1)))
        series["random_matched_ours"].append(len(control & actual))

        d_ours = nearest_distance(ours, actual)
        random6 = [int(v) for v in rng.choice(POOL, size=6, replace=False) + 1]
        d_rand = nearest_distance(random6, actual)
        if d_ours is not None and d_rand is not None:
            series["dist_ours"].append(d_ours)
            series["dist_random"].append(d_rand)

    def stats(name: str) -> tuple[float, float]:
        arr = np.asarray(series[name], dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1))

    print()
    print("=" * 96)
    print("1. Expansion efficiency -- are the +/-1 neighbours better than random numbers?")
    print("=" * 96)
    for base, expanded, key in (
        ("ours6", "ours6_expanded", "ours6_expanded"),
        ("fusion16", "fusion16_expanded", "fusion16_expanded"),
    ):
        base_mean, _ = stats(base)
        exp_mean, _ = stats(expanded)
        width = float(np.mean(widths[key]))
        added = width - (6 if base == "ours6" else 16)
        gain = exp_mean - base_mean
        expected = added * P_HIT
        print(f"  {base}: base {base_mean:.4f} -> expanded {exp_mean:.4f} "
              f"(width {width:.1f}, added {added:.1f})")
        print(f"    gain {gain:+.4f} vs random expectation {expected:+.4f} "
              f"-> efficiency {gain / expected if expected else float('nan'):.3f}")
    radius2_mean, _ = stats("radius2_ours6")
    w2 = float(np.mean(widths["radius2_ours6"]))
    added2 = w2 - 6
    print(f"  ours6 radius2: {radius2_mean:.4f} (width {w2:.1f}, added {added2:.1f})")
    print(f"    gain {radius2_mean - stats('ours6')[0]:+.4f} vs random "
          f"{added2 * P_HIT:+.4f} -> efficiency "
          f"{(radius2_mean - stats('ours6')[0]) / (added2 * P_HIT):.3f}")

    print()
    print("=" * 96)
    print("2. Head to head against a random set of the same width")
    print("=" * 96)
    ours_arr = np.asarray(series["ours6_expanded"], dtype=np.float64)
    rand_arr = np.asarray(series["random_matched_ours"], dtype=np.float64)
    diff = ours_arr - rand_arr
    sd = float(diff.std(ddof=1))
    z = float(diff.mean()) / (sd / math.sqrt(n)) if sd else 0.0
    p = 0.5 * (1 - math.erf(z / math.sqrt(2)))
    print(f"  ours expanded  mean {ours_arr.mean():.4f}")
    print(f"  random matched mean {rand_arr.mean():.4f}")
    print(f"  paired difference  {diff.mean():+.4f}  z={z:+.2f}  p={p:.4f}")

    print()
    print("=" * 96)
    print("3. Raw geometry: distance from our picks to the nearest drawn number")
    print("=" * 96)
    d_ours = np.asarray(series["dist_ours"], dtype=np.float64)
    d_rand = np.asarray(series["dist_random"], dtype=np.float64)
    d_diff = d_ours - d_rand
    d_sd = float(d_diff.std(ddof=1))
    d_z = float(d_diff.mean()) / (d_sd / math.sqrt(n)) if d_sd else 0.0
    print(f"  our 6 numbers   : mean distance to nearest drawn = {d_ours.mean():.4f}")
    print(f"  random 6 numbers: mean distance to nearest drawn = {d_rand.mean():.4f}")
    print(f"  paired difference {d_diff.mean():+.4f}  z={d_z:+.3f}")
    print("  (With 20 of 80 drawn, roughly every number is 1-2 away, so this statistic")
    print("   is nearly constant by construction and carries little information.)")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "plus_minus_one.json").write_text(
        json.dumps(
            {
                "periods": n,
                "means": {name: round(stats(name)[0], 6) for name in series},
                "mean_widths": {name: round(float(np.mean(v)), 2) for name, v in widths.items()},
                "ours_vs_random_matched": {
                    "delta": round(float(diff.mean()), 6),
                    "z": round(z, 4),
                    "p": round(p, 6),
                },
                "distance": {
                    "ours": round(float(d_ours.mean()), 4),
                    "random": round(float(d_rand.mean()), 4),
                    "z": round(d_z, 4),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'plus_minus_one.json'}")


if __name__ == "__main__":
    main()
