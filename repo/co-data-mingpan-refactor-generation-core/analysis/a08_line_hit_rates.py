"""Audit 08: exact full-history hit rate of the three production lines.

The daily report shows pool12 means of 3.1 / 2.8 / 2.925 against a null of 3.0, but
that is a 40-period sample with SE ~0.22 -- every one of those is inside one sigma
of the null. Before "raising the hit rate" means anything, the rate has to be
measured with enough periods to have resolution.

This replays the *actual production scoring functions* over the whole history:

* data line   -> ``native.native_data_scores`` (recency momentum + 120-window freq)
* mingpan line-> ``native.mingpan_scores_for_target`` (same-energy weighting)
* fusion line -> ``native.combine_scores`` of the two

and measures the pool12 hit count period by period against the exact null.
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
POOL, DRAWN, POOL12 = 80, 20, 12
NULL_MEAN = POOL12 * DRAWN / POOL            # 3.0
NULL_VAR = POOL12 * (DRAWN / POOL) * (1 - DRAWN / POOL) * (POOL - DRAWN) / (POOL - 1)
NULL_SD = math.sqrt(NULL_VAR)
# production fusion weights, from the daily report's three_line config
FUSION_MINGPAN_WEIGHT = 0.5
FUSION_DATA_WEIGHT = 1.5


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def main() -> None:
    predict_rows = load(PREDICT)
    history_rows = load(HIST)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in history_rows}

    # Only replay periods that have both a chart row and a settled draw.
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    print(f"chart rows {len(predict_rows)}, settled {len(settled)}, replaying {len(sample)} periods "
          f"(skip first {warmup} as warmup)")
    print(f"null: pool{POOL12} mean {NULL_MEAN:.4f}, sd {NULL_SD:.4f}")
    print()

    hits = {"mingpan": [], "data": [], "fusion": []}
    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        actual = settled[period]

        mingpan_scores = native.mingpan_scores_for_target(row, prior)
        data_scores = native.native_data_scores(prior)
        if data_scores:
            fusion_scores = native.combine_scores(
                mingpan_scores, data_scores, FUSION_MINGPAN_WEIGHT, FUSION_DATA_WEIGHT
            )
        else:
            fusion_scores = mingpan_scores

        hits["mingpan"].append(len(set(native.ranked_numbers(mingpan_scores)[:POOL12]) & actual))
        if data_scores:
            hits["data"].append(len(set(native.ranked_numbers(data_scores)[:POOL12]) & actual))
        hits["fusion"].append(len(set(native.ranked_numbers(fusion_scores)[:POOL12]) & actual))

    print(f"  {'line':<10}{'n':>6}{'mean':>9}{'lift':>9}{'z':>8}{'p':>9}{'95% CI':>20}")
    summary = {}
    for name, values in hits.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            continue
        mean = float(arr.mean())
        z = (mean - NULL_MEAN) / (NULL_SD / math.sqrt(arr.size))
        half = 1.96 * NULL_SD / math.sqrt(arr.size)
        p = 0.5 * (1 - math.erf(z / math.sqrt(2)))
        summary[name] = {"n": int(arr.size), "mean": mean, "z": z, "p": p}
        print(f"  {name:<10}{arr.size:>6}{mean:>9.4f}{mean - NULL_MEAN:>+9.4f}{z:>+8.2f}{p:>9.4f}"
              f"{'[' + format(mean - half, '.4f') + ', ' + format(mean + half, '.4f') + ']':>20}")

    print()
    print("=" * 88)
    print("What would it take to actually raise the mean?")
    print("=" * 88)
    # Sensitivity: a per-number probability edge of d shifts the pool12 mean by 12*d.
    for edge in (0.01, 0.02, 0.05):
        print(f"  +{edge*100:.0f}pp per-number edge -> pool12 mean {NULL_MEAN + POOL12*edge:.4f}"
              f"  (needs n >= {math.ceil((1.96*NULL_SD/(POOL12*edge))**2)} periods to see at 2 sigma)")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "line_hit_rates.json").write_text(
        json.dumps(
            {
                "periods": len(sample),
                "warmup": warmup,
                "null_mean": NULL_MEAN,
                "null_sd": NULL_SD,
                "lines": {k: {**v, "mean": round(v["mean"], 6), "z": round(v["z"], 4), "p": round(v["p"], 6)}
                          for k, v in summary.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'line_hit_rates.json'}")


if __name__ == "__main__":
    main()
