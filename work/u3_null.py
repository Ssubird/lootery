"""U3: AutoStage (experts A-D) on simulated fair draws, to read its 2026 result against chance.

  python u3_null.py run 7000 30     # 30 fair histories, seeds 7000..7029, appended to u3_null.jsonl
  python u3_null.py summary         # real data vs everything collected so far
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import autostage as au
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
OUT = au.WORK / "u3_null.jsonl"
D = kfeat2.load()
T = len(D["mat"])
if sys.argv[1] == "run":
    first, n = int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    for seed in range(first, first + n):
        stats = au.feature_only_stats(D, *kfeat2.fair_draws(T, seed))
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "draws": T, **stats}) + "\n")
        print(f"seed {seed}: {stats}  [{time.time() - t0:.0f}s]", flush=True)
else:
    real = au.feature_only_stats(D)
    sims = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    print(f"real data (experts A-D only), last year: {real}")
    print(f"fair-draw histories: {len(sims)}")
    for key, label in (("auc_z", "2026 AUC z"), ("h6", "2026 六码平均命中"), ("auc_z_last60", "近60期 AUC z"), ("h6_last60", "近60期 六码平均命中")):
        v = np.array([s[key] for s in sims])
        print(f"  {label:<18} real {real[key]:>+7.3f}   fair mean {v.mean():>+7.3f}  5%..95% {np.quantile(v, .05):+.3f}..{np.quantile(v, .95):+.3f}   fair >= real: {(v >= real[key]).mean():.1%}")
