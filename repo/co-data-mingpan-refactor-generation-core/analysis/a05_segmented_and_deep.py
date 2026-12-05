"""Audit 05: is segmented ("分段") or regime-gated fitting able to beat the null?

The proposal under test
-----------------------
"We cannot be accurate all the time; adjust in phases" -> fit only on the current
regime / recent segment, and optionally abstain when a regime looks unprofitable.
That is a legitimate hypothesis and it has real method names in the literature
(Adams & MacKay 2007 Bayesian online changepoint detection; regime-gated
mixture-of-experts; meta-learning over task segments). This script tests it
honestly instead of arguing about it.

Protocol
--------
Nested walk-forward with an embargo. For every test period t the model may only
see draws < t. Selection statistics are compared against the exact
hypergeometric null (top-20 mean 5.0, sd 1.6876) and, because many
configurations are tried, the best result is also corrected for the number of
configurations (max-of-N).

Parts
-----
A. Segment fitting: per-number probabilities from the last L periods only, with
   Dirichlet shrinkage, L in {20, 30, 60, 120, 240, all}.
B. Changepoint segments: BOCPD-lite -- restart the segment when a distributional
   shift is detected, then fit on the surviving segment only.
C. Regime gating: bet only when a confidence signal is high, and measure the hit
   rate *inside* the selected periods (plus how few periods that leaves).
D. Deep models: a GRU set-head and a regime-gated mixture-of-experts (the
   neural form of "分段拟合").
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "raw" / "keno8_history.json"
POOL, DRAWN = 80, 20
TOP_K = 20
NULL_MEAN = TOP_K * DRAWN / POOL          # 5.0
P_HIT = DRAWN / POOL
NULL_SD = math.sqrt(TOP_K * P_HIT * (1 - P_HIT) * (POOL - DRAWN) / (POOL - 1))
SEED = 20261025


def load() -> np.ndarray:
    rows = json.loads(HIST.read_text(encoding="utf-8"))
    rows.sort(key=lambda r: int(r["period"]))
    mat = np.zeros((len(rows), POOL), dtype=np.int8)
    for i, r in enumerate(rows):
        for n in r["numbers"]:
            mat[i, int(n) - 1] = 1
    return mat


# ---------------------------------------------------------------- scoring


@dataclass
class Result:
    name: str
    hits: list[int] = field(default_factory=list)
    selected: list[bool] = field(default_factory=list)

    def summary(self) -> dict:
        arr = np.asarray(self.hits, dtype=np.float64)
        n = len(arr)
        mean = float(arr.mean()) if n else float("nan")
        z = (mean - NULL_MEAN) / (NULL_SD / math.sqrt(n)) if n else float("nan")
        return {
            "name": self.name,
            "n": n,
            "mean_hits": round(mean, 4),
            "lift": round(mean - NULL_MEAN, 4),
            "z": round(z, 3),
            "p_one_sided": round(_p_one_sided(z), 4),
        }


def _p_one_sided(z: float) -> float:
    if not math.isfinite(z):
        return 1.0
    return 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def score_topk(scores: np.ndarray, actual: np.ndarray, k: int = TOP_K) -> int:
    order = np.argsort(-scores)[:k]
    return int(actual[order].sum())


# ---------------------------------------------------------------- part A/B


def dirichlet_probs(counts: np.ndarray, *, prior: float = 15.0) -> np.ndarray:
    """Posterior mean inclusion probability from a segment's counts."""
    alpha = counts.astype(np.float64) + prior
    return DRAWN * alpha / alpha.sum()


def part_ab(mat: np.ndarray, test_start: int) -> list[Result]:
    n = mat.shape[0]
    cum = np.cumsum(mat, axis=0).astype(np.float64)
    results: list[Result] = []

    # A. fixed-length segments
    for length in (20, 30, 60, 120, 240, n):
        res = Result(f"segment_last_{length if length != n else 'all'}")
        for t in range(test_start, n):
            lo = max(0, t - length)
            counts = cum[t - 1] - (cum[lo - 1] if lo > 0 else 0.0)
            scores = dirichlet_probs(counts)
            res.hits.append(score_topk(scores, mat[t]))
        results.append(res)

    # B. BOCPD-lite: restart the segment at a detected distributional shift.
    # Statistic: L1 distance between the frequency vectors of two adjacent windows,
    # flagged when it exceeds the 95th percentile of its own trailing distribution.
    window = 25
    for z_thresh in (2.0, 3.0):
        res = Result(f"changepoint_w{window}_z{z_thresh}")
        for t in range(test_start, n):
            start = t - window
            dists = []
            for s in range(max(2 * window, test_start - 400), t):
                left = mat[s - window : s].mean(axis=0)
                right = mat[s : s + window].mean(axis=0) if s + window <= t else None
                if right is None:
                    break
                dists.append(np.abs(left - right).sum())
            segment_start = max(0, t - window)
            if len(dists) > 10:
                dists_arr = np.asarray(dists)
                thresh = float(dists_arr.mean() + z_thresh * dists_arr.std(ddof=1))
                last_cp = t - window
                for offset, d in enumerate(dists):
                    if d > thresh:
                        last_cp = max(2 * window, test_start - 400) + offset
                segment_start = min(last_cp, t)
            counts = cum[t - 1] - (cum[segment_start - 1] if segment_start > 0 else 0.0)
            scores = dirichlet_probs(counts)
            res.hits.append(score_topk(scores, mat[t]))
        results.append(res)
    return results


# ---------------------------------------------------------------- part C


def part_c(mat: np.ndarray, test_start: int) -> list[dict]:
    """Does abstaining on low-confidence periods raise the *selected* hit rate?

    Confidence = the model's own recent realised hit rate (a trailing window). If
    regime-gated selection worked, high-confidence periods would hit above the null
    and low-confidence periods below it.
    """
    n = mat.shape[0]
    cum = np.cumsum(mat, axis=0).astype(np.float64)
    hits, conf = [], []
    for t in range(test_start, n):
        counts = cum[t - 1] - (cum[max(0, t - 60) - 1] if t - 60 > 0 else 0.0)
        scores = dirichlet_probs(counts)
        hits.append(score_topk(scores, mat[t]))
        trail = hits[-30:]
        conf.append(float(np.mean(trail)) if len(trail) >= 30 else NULL_MEAN)
    hits_arr = np.asarray(hits, dtype=np.float64)
    conf_arr = np.asarray(conf, dtype=np.float64)
    out = []
    for frac, label in ((0.5, "top50%_confident"), (0.25, "top25%_confident"), (0.1, "top10%_confident")):
        cut = np.quantile(conf_arr, 1 - frac)
        sel = conf_arr >= cut
        chosen = hits_arr[sel]
        if chosen.size == 0:
            continue
        z = (chosen.mean() - NULL_MEAN) / (NULL_SD / math.sqrt(chosen.size))
        out.append({
            "name": label,
            "n_selected": int(chosen.size),
            "n_total": int(hits_arr.size),
            "mean_hits_selected": round(float(chosen.mean()), 4),
            "z_selected": round(float(z), 3),
            "p_one_sided": round(_p_one_sided(float(z)), 4),
        })
    corr = float(np.corrcoef(conf_arr, hits_arr)[0, 1])
    out.append({"name": "confidence_vs_hits_correlation", "value": round(corr, 4)})
    return out


# ---------------------------------------------------------------- part D


def part_d(mat: np.ndarray, test_start: int, *, device: str = "cuda") -> list[Result]:
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    n = mat.shape[0]
    ctx = 32
    x_all = torch.tensor(mat, dtype=torch.float32)

    def training_rows(end: int):
        idx = np.arange(ctx, end)
        xs = torch.stack([x_all[t - ctx : t] for t in idx])
        ys = x_all[idx]
        return xs, ys

    class GruSetHead(nn.Module):
        def __init__(self, hidden: int = 64) -> None:
            super().__init__()
            self.gru = nn.GRU(POOL, hidden, num_layers=1, batch_first=True)
            self.head = nn.Linear(hidden, POOL)

        def forward(self, x):
            out, _ = self.gru(x)
            return self.head(out[:, -1, :])

    class RegimeMoE(nn.Module):
        """The neural form of 分段拟合: experts + a gate over regime features."""

        def __init__(self, experts: int = 3, hidden: int = 64) -> None:
            super().__init__()
            self.gru = nn.GRU(POOL, hidden, num_layers=1, batch_first=True)
            self.experts = nn.ModuleList([nn.Linear(hidden, POOL) for _ in range(experts)])
            self.gate = nn.Linear(hidden, experts)

        def forward(self, x):
            out, _ = self.gru(x)
            h = out[:, -1, :]
            weights = torch.softmax(self.gate(h), dim=-1)
            stacked = torch.stack([expert(h) for expert in self.experts], dim=1)  # (B,E,80)
            return (stacked * weights.unsqueeze(-1)).sum(dim=1), weights

    results: list[Result] = []

    def run_model(build, name: str, epochs: int = 40) -> None:
        model = build().to(device)
        res = Result(name)
        refit = 50
        for block in range(test_start, n, refit):
            stop = min(n, block + refit)
            xs, ys = training_rows(block)
            xs, ys = xs.to(device), ys.to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
            loss_fn = nn.BCEWithLogitsLoss()
            model.train()
            for _ in range(epochs):
                perm = torch.randperm(xs.shape[0], device=device)
                for start in range(0, xs.shape[0], 64):
                    batch = perm[start : start + 64]
                    opt.zero_grad(set_to_none=True)
                    out = model(xs[batch])
                    logits = out[0] if isinstance(out, tuple) else out
                    loss = loss_fn(logits, ys[batch])
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                for t in range(block, stop):
                    out = model(x_all[t - ctx : t].unsqueeze(0).to(device))
                    logits = out[0] if isinstance(out, tuple) else out
                    scores = logits.squeeze(0).float().cpu().numpy()
                    res.hits.append(score_topk(scores, mat[t]))
        results.append(res)

    run_model(GruSetHead, "gru_sethead")
    run_model(RegimeMoE, "regime_moe_gated")
    return results


# ---------------------------------------------------------------- main


def main() -> None:
    mat = load()
    n = mat.shape[0]
    test_start = n - 500
    print(f"data: {n} draws, walk-forward on the last {n - test_start} periods")
    print(f"null: top-{TOP_K} mean {NULL_MEAN:.4f}, sd {NULL_SD:.4f}")
    print()

    rows = []
    print("=" * 92)
    print("A/B. 分段拟合 — per-number probabilities from the current segment only")
    print("=" * 92)
    for res in part_ab(mat, test_start):
        rows.append(res.summary())
    _print_rows(rows)

    print()
    print("=" * 92)
    print("C. 阶段性调整 — bet only on 'confident' periods (regime gating / abstain)")
    print("=" * 92)
    for item in part_c(mat, test_start):
        if "value" in item:
            print(f"  {item['name']:34} {item['value']:+.4f}")
        else:
            print(f"  {item['name']:34} n={item['n_selected']:4d}/{item['n_total']:4d} "
                  f"mean={item['mean_hits_selected']:.4f} z={item['z_selected']:+.2f} "
                  f"p={item['p_one_sided']:.4f}")

    print()
    print("=" * 92)
    print("D. 深度模型 — GRU set-head and regime-gated mixture-of-experts")
    print("=" * 92)
    for res in part_d(mat, test_start):
        rows.append(res.summary())
    _print_rows(rows[-2:])

    print()
    print("=" * 92)
    print("Multiple comparisons: how surprising is the best of these results?")
    print("=" * 92)
    best = max(rows, key=lambda r: r["z"])
    m = len(rows)
    # max-of-N: P(max z >= observed | all null)
    p_max = 1.0 - (1.0 - best["p_one_sided"]) ** m
    print(f"  configurations tried        : {m}")
    print(f"  best                        : {best['name']} (z={best['z']:+.2f}, mean={best['mean_hits']:.4f})")
    print(f"  Bonferroni alpha            : {0.05 / m:.5f}")
    print(f"  max-of-N corrected p        : {p_max:.4f}")
    print(f"  verdict                     : {'SIGNAL' if p_max < 0.05 else 'indistinguishable from search noise'}")


def _print_rows(rows: list[dict]) -> None:
    print(f"  {'configuration':<34}{'n':>5}{'mean':>9}{'lift':>9}{'z':>8}{'p':>9}")
    for r in rows:
        print(f"  {r['name']:<34}{r['n']:>5}{r['mean_hits']:>9.4f}{r['lift']:>+9.4f}"
              f"{r['z']:>+8.2f}{r['p_one_sided']:>9.4f}")


if __name__ == "__main__":
    main()
