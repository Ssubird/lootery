"""Audit 13: what pool width is right, measured on the real history?

Theory says a ``w``-number shortlist catches ``w * 20/80`` numbers per period and that
the *rate* is pinned at 25% for every width. This measures it on 1 805 real periods for
the three production lines, so the width can be chosen on data rather than on the
formula alone.

The metric that matters is not the mean -- it is the tail: how often the shortlist
covers enough of the draw to make a 选五 ticket pay 4 or more. That is what the
复式 payout is actually keyed to.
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
WIDTHS = (8, 12, 14, 16, 18, 20, 24, 30)
TAIL_THRESHOLDS = (5, 8, 10)


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def null_stats(width: int) -> tuple[float, float]:
    mean = width * 20 / 80
    sd = math.sqrt(width * 0.25 * 0.75 * (80 - width) / 79)
    return mean, sd


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    n = len(sample)
    print(f"replaying {n} periods for widths {WIDTHS}")

    hits: dict[str, dict[int, list[int]]] = {
        name: {width: [] for width in WIDTHS} for name in ("mingpan", "data", "fusion")
    }
    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        actual = settled[period]
        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        fusion = native.combine_scores(mingpan, data, 0.5, 1.5) if data else mingpan
        rankings = {
            "mingpan": native.ranked_numbers(mingpan),
            "data": native.ranked_numbers(data) if data else native.ranked_numbers(mingpan),
            "fusion": native.ranked_numbers(fusion),
        }
        for name, ranking in rankings.items():
            for width in WIDTHS:
                hits[name][width].append(len(set(ranking[:width]) & actual))

    for name in ("mingpan", "data", "fusion"):
        print()
        print(f"=== {name} ===")
        header = f"  {'width':>6}{'mean':>8}{'null':>8}{'lift':>8}{'rate':>8}{'z':>7}"
        for threshold in TAIL_THRESHOLDS:
            header += f"{'P(>=' + str(threshold) + ')':>10}"
        print(header)
        for width in WIDTHS:
            arr = np.asarray(hits[name][width], dtype=np.float64)
            mean = float(arr.mean())
            null_mean, null_sd = null_stats(width)
            z = (mean - null_mean) / (null_sd / math.sqrt(n))
            rate = mean / width
            row = f"  {width:>6}{mean:>8.3f}{null_mean:>8.3f}{mean - null_mean:>+8.3f}{rate:>8.2%}{z:>+7.2f}"
            for threshold in TAIL_THRESHOLDS:
                row += f"{float((arr >= threshold).mean()):>10.2%}"
            print(row)

    print()
    print("=" * 92)
    print("Reading")
    print("=" * 92)
    print("  'rate' is mean hits / width. Theory pins it at 25.00% for every width, so a")
    print("  flat rate column means widening adds coverage, not skill. 'lift' near 0 means")
    print("  the line's ordering is at chance for every width -- widening cannot fix that,")
    print("  it only changes how many of the 20 drawn numbers land inside the shortlist.")
    print()
    print("  The cost question is separate: a shortlist is free, but converting it into")
    print("  tickets is not. Widening the shortlist raises the hit COUNT; only ticket count")
    print("  and structure touch the money.")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name in ("mingpan", "data", "fusion"):
        payload[name] = {}
        for width in WIDTHS:
            arr = np.asarray(hits[name][width], dtype=np.float64)
            null_mean, null_sd = null_stats(width)
            payload[name][str(width)] = {
                "mean": round(float(arr.mean()), 4),
                "null_mean": round(null_mean, 4),
                "null_sd": round(null_sd, 4),
                "rate": round(float(arr.mean()) / width, 6),
                "z": round(float((arr.mean() - null_mean) / (null_sd / math.sqrt(n))), 4),
                **{
                    f"p_ge{threshold}": round(float((arr >= threshold).mean()), 6)
                    for threshold in TAIL_THRESHOLDS
                },
            }
    (out / "pool_width.json").write_text(
        json.dumps({"periods": n, "widths": list(WIDTHS), "lines": payload}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'pool_width.json'}")


if __name__ == "__main__":
    main()
