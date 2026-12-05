"""Evaluate exact hypergeometric / Monte Carlo null benchmarks for OneMaster & Orthogonal-9 Covering Design
so every creative strategy has an exact fair-draw baseline alongside real-data replay."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "research_20261201"))
from set_math import PRIZES, payout  # noqa: E402
from one_master_fusion import COVER_9_BLOCKS  # noqa: E402


def exact_uniform_structures(reps: int = 200_000, seed: int = 20261204) -> dict:
    """Exact Monte Carlo (200,000 draws) + analytical properties of the three 12-yuan structures under fair 20/80 draws."""
    rng = np.random.default_rng(seed)
    # Generate 200,000 fair 20-of-80 draws on first 30 balls (by symmetry any fixed indices 0..29 are identical!)
    # Hypergeometric simulation via random keys on 80 balls in chunks of 20,000
    p_w6, p_c9, p_i30 = [], [], []
    p5 = PRIZES[5]
    for _ in range(reps // 20_000):
        mat = (np.argsort(rng.random((20_000, 80)), axis=1)[:, :20])
        drawn = np.zeros((20_000, 30), dtype=np.int8)
        mask = mat < 30
        rows = np.broadcast_to(np.arange(20_000)[:, None], mat.shape)[mask]
        drawn[rows, mat[mask]] = 1

        # 1. Wheel-6 (balls 0..5)
        h6 = drawn[:, :6].sum(axis=1)
        p_w6.append(payout(5, h6, covered=6))

        # 2. Orthogonal-9 6-ticket Cover (balls 0..8, blocks COVER_9_BLOCKS)
        hb = drawn[:, COVER_9_BLOCKS].sum(axis=2)  # (20000, 6)
        pc = np.zeros(20_000)
        for hh, val in p5.items():
            pc += (hb == hh).sum(axis=1) * val
        p_c9.append(pc)

        # 3. 6 Disjoint Pick-5 (balls 0..29)
        hi = drawn.reshape(20_000, 6, 5).sum(axis=2)
        pi = np.zeros(20_000)
        for hh, val in p5.items():
            pi += (hi == hh).sum(axis=1) * val
        p_i30.append(pi)

    res = {}
    for name, arr in (
        ("wheel6_12yuan", np.concatenate(p_w6)),
        ("orthogonal9_cover6_12yuan", np.concatenate(p_c9)),
        ("disjoint30_indep6_12yuan", np.concatenate(p_i30)),
    ):
        stages = arr[: (len(arr) // 30) * 30].reshape(-1, 30).sum(axis=1) - 360.0
        res[name] = {
            "theoretical_rtp": float(arr.mean() / 12.0),
            "rtp_ex_6000_jackpot": float(np.where(arr >= 6000, 0.0, arr).mean() / 12.0),
            "p_any_prize": float((arr > 0).mean()),
            "p_ge_15_yuan": float((arr >= 15).mean()),
            "p_ge_50_yuan": float((arr >= 50).mean()),
            "p_ge_1000_yuan": float((arr >= 1000).mean()),
            "payout_sd": float(arr.std()),
            "flat_30draw_stage_profit_prob": float((stages > 0).mean()),
        }
    (HERE / "structure_theory_comparison.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


if __name__ == "__main__":
    exact_uniform_structures()
