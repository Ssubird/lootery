"""Audit 17: does any kill (杀号) rule actually exclude numbers that miss?

Killing is the mirror of picking, so it inherits the same arithmetic: a k-number
set hits k * 20/80 times per period on average. A kill rule is only real if its
killed set hits *fewer* than that. If it hits exactly k * 20/80, the "kill" is
decoration -- you have excluded numbers that were no worse than any others, and the
remaining pool's rate is unchanged.

Every rule is evaluated over the full history with a paired null, and because many
rules are tried the best one is also corrected for the number of attempts.

The practical question is the last section: after killing K numbers from a 16-number
pool, does the surviving pool's hit rate beat (16-K) * 20/80?
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
POOL, DRAWN = 80, 20
KILL = 6
POOL_WIDTH = 16
P_HIT = DRAWN / POOL
SEED = 20261025


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def null_stats(size: int) -> tuple[float, float]:
    return size * P_HIT, math.sqrt(size * P_HIT * (1 - P_HIT) * (POOL - size) / (POOL - 1))


def rank_desc(values: dict[int, float]) -> tuple[int, ...]:
    return tuple(sorted(values, key=lambda n: (-values[n], n)))


def rank_asc(values: dict[int, float]) -> tuple[int, ...]:
    return tuple(sorted(values, key=lambda n: (values[n], n)))


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    n = len(sample)
    rng = np.random.default_rng(SEED)
    print(f"replaying {n} periods; killing {KILL} numbers; kill-null {KILL * P_HIT:.4f} hits")

    rules = (
        "hot_60", "hot_120", "cold_60", "cold_120", "overdue", "most_recent",
        "freq_high_all", "freq_low_all", "cold_in_pool", "random",
    )
    killed_hits: dict[str, list[int]] = {name: [] for name in rules}
    pool16_hits: dict[str, list[int]] = {name: [] for name in rules}
    surviving_hits: dict[str, list[int]] = {name: [] for name in rules}
    surviving_sizes: dict[str, list[int]] = {name: [] for name in rules}

    for index, row in enumerate(sample, start=warmup):
        actual = settled[str(row["period"])]
        prior = usable[:index]
        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        fusion = native.combine_scores(mingpan, data, 0.5, 1.5) if data else mingpan
        pool16 = tuple(native.ranked_numbers(fusion)[:POOL_WIDTH])
        draws = [tuple(sorted(int(v) for v in r["numbers"])) for r in prior]

        def window_counts(window: int) -> dict[int, float]:
            counts = {number: 0.0 for number in range(1, POOL + 1)}
            for draw in draws[-window:]:
                for number in draw:
                    counts[number] += 1.0
            return counts

        def gaps() -> dict[int, float]:
            gap = {number: float(len(draws)) for number in range(1, POOL + 1)}
            for offset, draw in enumerate(reversed(draws), start=0):
                for number in draw:
                    gap[number] = min(gap[number], float(offset))
            return gap

        all_counts = {number: 0.0 for number in range(1, POOL + 1)}
        for draw in draws:
            for number in draw:
                all_counts[number] += 1.0

        picks: dict[str, tuple[int, ...]] = {}
        picks["hot_60"] = rank_desc(window_counts(60))[:KILL]
        picks["hot_120"] = rank_desc(window_counts(120))[:KILL]
        picks["cold_60"] = rank_asc(window_counts(60))[:KILL]
        picks["cold_120"] = rank_asc(window_counts(120))[:KILL]
        picks["overdue"] = rank_desc(gaps())[:KILL]
        last = draws[-1] if draws else ()
        picks["most_recent"] = tuple(sorted(last))[:KILL] + tuple(
            number for number in range(1, POOL + 1) if number not in last
        )[: max(0, KILL - len(last))]
        picks["freq_high_all"] = rank_desc(all_counts)[:KILL]
        picks["freq_low_all"] = rank_asc(all_counts)[:KILL]
        # cold restricted to the pool: the operator's realistic use of a kill
        cold_order = rank_asc(window_counts(120))
        picks["cold_in_pool"] = tuple(number for number in cold_order if number in pool16)[:KILL]
        picks["random"] = tuple(int(v) for v in rng.choice(POOL, size=KILL, replace=False) + 1)

        for name, kill in picks.items():
            if len(kill) != KILL:
                continue
            killed_hits[name].append(len(set(kill) & actual))
            pool16_hits[name].append(len(set(pool16) & actual))
            survivors = [number for number in pool16 if number not in set(kill)]
            surviving_hits[name].append(len(set(survivors) & actual))
            surviving_sizes[name].append(len(survivors))

    print()
    print("=" * 100)
    print(f"1. Do the killed numbers actually miss? (kill-null {KILL * P_HIT:.4f} hits)")
    print("=" * 100)
    kill_null, kill_sd = null_stats(KILL)
    print(f"  {'rule':<16}{'killed hits':>13}{'null':>8}{'delta':>9}{'z':>7}{'p':>9}")
    rows = []
    for name in rules:
        if not killed_hits[name]:
            continue
        arr = np.asarray(killed_hits[name], dtype=np.float64)
        mean = float(arr.mean())
        z = (mean - kill_null) / (kill_sd / math.sqrt(arr.size))
        p = 0.5 * (1 - math.erf(z / math.sqrt(2)))
        rows.append({"name": name, "mean": mean, "z": z, "p": p})
        print(f"  {name:<16}{mean:>13.4f}{kill_null:>8.4f}{mean - kill_null:>+9.4f}{z:>+7.2f}{p:>9.4f}")
    print()
    print("  Negative z = the killed numbers hit LESS than chance -> the kill works.")
    print("  Positive z = the killed numbers hit MORE than chance -> the kill is backwards.")

    best = min(rows, key=lambda r: r["z"])
    m = len(rows)
    print()
    print(f"  best kill rule: {best['name']} (z={best['z']:+.2f}, p={best['p']:.4f})")
    print(f"  max-of-{m} correction: p_corrected = {1 - (1 - best['p']) ** m:.4f}")

    print()
    print("=" * 100)
    print(f"2. Does the surviving pool get better than a pool of its own size?")
    print("=" * 100)
    print("  Killing usually overlaps the pool by only a number or two, so the survivor")
    print("  count varies between periods (10..16). Each period is therefore compared")
    print("  against its OWN conditional null, not a fixed 10-number baseline.")
    print()
    print(f"  {'rule':<16}{'avg survivors':>14}{'survivor hits':>14}{'cond. null':>11}{'delta':>9}{'z':>7}")
    for name in rules:
        if not surviving_hits[name]:
            continue
        hits_arr = np.asarray(surviving_hits[name], dtype=np.float64)
        size_arr = np.asarray(surviving_sizes[name], dtype=np.float64)
        cond_null = size_arr * P_HIT
        delta = hits_arr - cond_null
        # sd of the per-period difference: hypergeometric sd of that period's size
        var = size_arr * P_HIT * (1 - P_HIT) * (POOL - size_arr) / (POOL - 1)
        se = float(np.sqrt(var.sum())) / len(hits_arr)
        z = float(delta.mean()) / se if se else 0.0
        print(f"  {name:<16}{size_arr.mean():>14.2f}{hits_arr.mean():>14.4f}"
              f"{cond_null.mean():>11.4f}{delta.mean():>+9.4f}{z:>+7.2f}")
    print()
    print("  |z| below ~2 means the surviving pool is exactly as good as its width")
    print("  implies: the kill neither helped nor hurt the numbers that were kept.")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "kill_rules.json").write_text(
        json.dumps(
            {
                "periods": n,
                "kill": KILL,
                "kill_null": KILL * P_HIT,
                "rules": [
                    {"name": r["name"], "killed_mean": round(r["mean"], 6),
                     "z": round(r["z"], 4), "p": round(r["p"], 6)}
                    for r in rows
                ],
                "best": {"name": best["name"], "z": round(best["z"], 4),
                         "p_corrected": round(1 - (1 - best["p"]) ** m, 6)},
                "survivor_null": POOL_WIDTH - KILL and (POOL_WIDTH - KILL) * P_HIT,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'kill_rules.json'}")


if __name__ == "__main__":
    main()
