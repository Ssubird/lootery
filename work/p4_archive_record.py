"""P4: the production chain's REAL forward record, from the repo's own archive.

reports/archive/<period>/reconciliation.json holds what the live chain actually issued
(stage52 / live_gbm main tickets, exploration tickets, the three lines' pick5) and the draw.
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ARCH = Path(r"D:\lootery\repo\co-data-mingpan-refactor-generation-core\reports\archive")
PRIZE5 = {5: 1000, 4: 20, 3: 3}
P5 = [comb(20, h) * comb(60, 5 - h) / comb(80, 5) for h in range(6)]
groups: dict[str, list[int]] = {}
per_period_main = []
n = 0
for d in sorted(ARCH.iterdir()):
    f = d / "reconciliation.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text(encoding="utf-8"))
    actual = set(r.get("actual_numbers") or [])
    if len(actual) != 20:
        continue
    n += 1
    main = []
    for row in r.get("prediction_artifacts", {}).get("rows", []):
        if row.get("size") != 5:
            continue
        key = f"{row['source']}/{row['bucket']}"
        h = len(set(row["ticket"]) & actual)
        groups.setdefault(key, []).append(h)
        if row["bucket"] in ("portfolio.main", "main"):
            main.append(h)
    if main:
        per_period_main.append(main)
print(f"archived settled periods: {n}")
print(f"  {'source/bucket':<36}{'tickets':>8}{'mean hits':>11}{'z':>7}{'>=3':>7}{'>=4':>6}{'=5':>5}{'ROI':>9}")
for key, hs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    h = np.array(hs)
    z = (h.mean() - 1.25) / (0.9434 / np.sqrt(len(h)))
    roi = sum(PRIZE5.get(int(x), 0) for x in h) / (2 * len(h)) - 1
    print(f"  {key:<36}{len(h):>8}{h.mean():>11.3f}{z:>+7.2f}{(h >= 3).sum():>7}{(h >= 4).sum():>6}{(h == 5).sum():>5}{roi:>+9.1%}")
allh = np.concatenate([np.array(v) for v in groups.values()])
print(f"  all 5-number tickets issued: {len(allh)}, mean {allh.mean():.3f} (random 1.25); >=3 share {(allh >= 3).mean():.2%} (random {sum(P5[3:]):.2%}); "
      f">=4 share {(allh >= 4).mean():.2%} (random {sum(P5[4:]):.2%})")
if per_period_main:
    k = int(np.median([len(m) for m in per_period_main]))
    any4 = np.mean([max(m) >= 4 for m in per_period_main])
    any3 = np.mean([max(m) >= 3 for m in per_period_main])
    print(f"  main portfolio per period (~{k} tickets): P(any >=3) {any3:.1%} (random {1 - (1 - sum(P5[3:])) ** k:.1%});  P(any >=4) {any4:.1%} (random {1 - (1 - sum(P5[4:])) ** k:.1%})")
