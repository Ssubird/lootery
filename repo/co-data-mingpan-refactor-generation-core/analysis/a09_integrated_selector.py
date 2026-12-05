"""Audit 09: does an integrated / switching selector beat picking from one line?

Replays the real production ranking functions over 1 800+ periods and scores the
``pick5`` (the five numbers that would actually be played) for:

* each single source
* reciprocal-rank fusion of all sources  (the "整合")
* the evidence-gated router              (the "智能切换")

Null for a 5-number pick is 1.2500 hits, sd 0.9434 per period. The router is
walk-forward: at period t it may only use hit counts from periods < t.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.prediction import meta_selector  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
PICK = 5
NULL_MEAN = meta_selector.null_mean_per_pick(PICK)
NULL_SD = meta_selector.null_sd_per_period(PICK)
FUSION_WEIGHTS = {"mingpan": 0.5, "data": 1.5}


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
    print(f"replaying {len(sample)} periods; pick{PICK} null mean {NULL_MEAN:.4f}, sd {NULL_SD:.4f}")

    hits: dict[str, list[int]] = {"mingpan": [], "data": [], "fusion": [], "residual": [],
                                  "rrf_aggregate": [], "router": []}
    modes: dict[str, int] = {}

    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        actual = settled[period]

        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        if data:
            fusion = native.combine_scores(mingpan, data, 0.5, 1.5)
        else:
            fusion = mingpan
        residual = native.residual_attention_scores(fusion)

        rankings = {
            "mingpan": native.ranked_numbers(mingpan),
            "data": native.ranked_numbers(data) if data else native.ranked_numbers(mingpan),
            "fusion": native.ranked_numbers(fusion),
            "residual": native.ranked_numbers(residual),
        }
        for name in ("mingpan", "data", "fusion", "residual"):
            hits[name].append(len(set(rankings[name][:PICK]) & actual))

        aggregated = meta_selector.reciprocal_rank_fusion(rankings, weights=FUSION_WEIGHTS)
        hits["rrf_aggregate"].append(len(set(aggregated[:PICK]) & actual))

        # walk-forward: history strictly before this period
        history = {name: hits[name][:-1] for name in ("mingpan", "data", "fusion", "residual")}
        decision = meta_selector.select(rankings, pick=PICK, history=history, weights=FUSION_WEIGHTS)
        modes[decision.mode] = modes.get(decision.mode, 0) + 1
        hits["router"].append(len(set(decision.numbers) & actual))

    print()
    print(f"  {'selector':<16}{'n':>6}{'mean':>9}{'lift':>9}{'z':>8}{'p':>9}{'95% CI':>20}")
    rows = []
    for name, values in hits.items():
        arr = np.asarray(values, dtype=np.float64)
        mean = float(arr.mean())
        z = (mean - NULL_MEAN) / (NULL_SD / math.sqrt(arr.size))
        half = 1.96 * NULL_SD / math.sqrt(arr.size)
        p = 0.5 * (1 - math.erf(z / math.sqrt(2)))
        rows.append({"name": name, "n": int(arr.size), "mean": mean, "z": z, "p": p})
        print(f"  {name:<16}{arr.size:>6}{mean:>9.4f}{mean - NULL_MEAN:>+9.4f}{z:>+8.2f}{p:>9.4f}"
              f"{'[' + format(mean - half, '.4f') + ', ' + format(mean + half, '.4f') + ']':>20}")

    print()
    print(f"  router modes used: {modes}")
    best = max(rows, key=lambda r: r["z"])
    m = len(rows)
    p_max = 1.0 - (1.0 - best["p"]) ** m
    print(f"  best by z: {best['name']} (z={best['z']:+.2f}); "
          f"max-of-{m} corrected p = {p_max:.4f}")
    print()
    print("  A five-number pick has 1.25 expected hits and this is fixed by the hypergeometric")
    print("  law. If every selector lands within noise of 1.25, that is not a modelling")
    print("  failure -- it is the target's information content. What the integrated selector")
    print("  buys is that no single source's noise decides the ticket.")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "integrated_selector.json").write_text(
        json.dumps(
            {"periods": len(sample), "pick": PICK, "null_mean": NULL_MEAN,
             "modes": modes,
             "selectors": [{**r, "mean": round(r["mean"], 6), "z": round(r["z"], 4),
                            "p": round(r["p"], 6)} for r in rows]},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  wrote {out / 'integrated_selector.json'}")


if __name__ == "__main__":
    main()
