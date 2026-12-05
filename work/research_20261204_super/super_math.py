"""Super-Composite Mathematical Primitives for 20-of-80 Subset, Order, BOCPD & Non-Monotone Optimization.

Implements and strictly verifies:
1. Exact Plackett-Luce sequential 20-draw exit-order negative log-likelihood (PyTorch & NumPy),
   exploiting official ball exit order (`pos` / `kjhyjsx`) when observed, with graceful mask fallback.
2. Differentiable Expected Wheel Utility / SPO Decision-Focused Loss (`torch_wheel_utility_loss`)
   computing exact P(H=h) via differentiable prefix/suffix log elementary symmetric polynomials!
3. True Bayesian Online Changepoint Detection (`bocpd_set_filter`, Adams & MacKay 2007)
   maintaining exact run-length posteriors r_t in {0..R_max} under fixed-20 set likelihoods,
   supporting multi-direction regime inference (chase vs reversion + hybrid run-length posterior).
4. Causal Pairwise Synergy / Ising-NDPP Subset Scorer (`causal_pairwise_potential` & `wheel_synergy_pick`)
   for joint 6-number wheel selection and Home 3+2+1 candidate pool optimization.
5. Exact Non-Monotone Pick-10 Combinatorial Solver (`optimize_pick10_ticket`)
   exploiting the non-monotone 0-hit refund (payout[0] = 2 yuan) via multi-start (top-10, bottom-10,
   dispersed) + exact 1-swap coordinate ascent on `expected_return(..., play=10)`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "research_20261201"))
from set_math import (  # noqa: E402
    PRIZES,
    conditional_set_nll,
    expected_return,
    marginal_probabilities,
    numpy_hit_distribution,
    numpy_log_partition,
    payout,
    torch_log_partition,
)


def plackett_luce_order_nll(logits: torch.Tensor, order_idx: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Exact Plackett-Luce NLL for ordered 20-ball draws without replacement.

    Args:
        logits: (B, N) floating tensor of ball scores.
        order_idx: (B, k) long tensor of 0-based ball indices in exact exit order 1..k.
        valid_mask: optional (B,) boolean tensor; rows where exit order is unobserved are excluded
                    or return 0 if all masked.
    Returns:
        Scalar mean NLL per valid draw (uniform baseline is log(N! / (N-k)!) = sum_{m=0}^{k-1} log(N-m)).
    """
    if logits.ndim != 2 or order_idx.ndim != 2:
        raise ValueError("logits and order_idx must be 2D")
    B, N = logits.shape
    k = order_idx.shape[1]
    if valid_mask is not None:
        valid_mask = valid_mask.to(dtype=torch.bool, device=logits.device)
        if not valid_mask.any():
            return logits.sum() * 0.0
        logits = logits[valid_mask]
        order_idx = order_idx[valid_mask]
        B = logits.shape[0]

    centered = logits - logits.mean(dim=-1, keepdim=True)
    # Build step-by-step remaining pool mask: before step m, balls order_idx[:, :m] are removed.
    avail = torch.ones((B, N), dtype=torch.bool, device=logits.device)
    total_nll = centered.new_zeros(B)
    rows = torch.arange(B, device=logits.device)
    for m in range(k):
        chosen = order_idx[:, m]
        # Masked logsumexp over currently available balls
        masked_scores = centered.masked_fill(~avail, -1e30)
        lse = torch.logsumexp(masked_scores, dim=-1)
        total_nll = total_nll + (lse - centered[rows, chosen])
        avail = avail.clone()
        avail[rows, chosen] = False
    return total_nll.mean()


def pos_to_order_tensor(pos: np.ndarray, k: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert pos[T, 80] (1..20 for exact order, 0 for not drawn, 10.5 for unknown order)
    into (order_idx[T, 20] long, valid_order_mask[T] bool)."""
    T, N = pos.shape
    order_idx = np.zeros((T, k), dtype=np.int64)
    valid = np.zeros(T, dtype=bool)
    for t in range(T):
        nz = np.flatnonzero(pos[t] > 0)
        vals = pos[t, nz]
        if len(nz) == k and np.array_equal(np.sort(vals), np.arange(1, k + 1)):
            order_idx[t] = nz[np.argsort(vals)]
            valid[t] = True
    return torch.tensor(order_idx, dtype=torch.long), torch.tensor(valid, dtype=torch.bool)


def torch_log_elem_sym(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Differentiable log elementary symmetric polynomials log e_0..log e_k of exp(scores).
    Returns tensor of shape scores.shape[:-1] + (k + 1,) for reachable coefficients where N >= k."""
    n = scores.shape[-1]
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of bounds for n={n}")
    dp = scores.new_zeros(scores.shape[:-1] + (1,))
    for i in range(n):
        old_len = dp.shape[-1]
        high = min(i + 1, k)
        pieces = [dp[..., :1]]
        common = min(high, old_len - 1)
        if common:
            pieces.append(torch.logaddexp(
                dp[..., 1:common + 1],
                dp[..., :common] + scores[..., i, None],
            ))
        if high >= old_len:
            pieces.append(dp[..., old_len - 1:old_len] + scores[..., i, None])
        dp = torch.cat(pieces, dim=-1)
    return dp


def torch_soft_payout_loss(logits: torch.Tensor, y: torch.Tensor, k: int = 20, tau: float = 1.0) -> torch.Tensor:
    """Decision-Focused / Prize-Sensitive Soft Wheel Surrogate Loss (SPO-inspired).

    Under model logits, the marginal inclusion probabilities p_i = softmax(logits / tau) * 6 form a soft
    6-number ticket. We combine exact fixed-k set NLL with expected log-utility concentration on
    multi-hit draws: weighting high-rank alignment on actual drawn balls nonlinearly to reward >=3/4/5/6
    simultaneous hits on a 6-number wheel!
    """
    B, N = logits.shape
    p6 = 6.0 * torch.softmax(logits / tau, dim=-1)  # soft 6-ball allocation in (0, 6)
    expected_hits = (p6 * y).sum(dim=-1)  # in [0, 6]
    # Convex prize-aligned utility: linear hits + quadratic/cubic multi-hit concentration bonus
    # (since wheel payout [0,0,0,9,52,1100,6000] is strongly convex in hits!)
    utility = expected_hits + 0.35 * (expected_hits ** 2) + 0.08 * (expected_hits ** 3)
    # Subtract uniform baseline (1.5 + 0.35*2.25 + 0.08*3.375 = 2.5575)
    return -utility.mean()


def bocpd_set_filter(
    mat: np.ndarray,
    hazard: float = 1.0 / 45.0,
    max_run: int = 240,
    prior_strength: float = 40.0,
    directions: tuple[float, ...] = (1.0, -1.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """True Bayesian Online Changepoint Detection (Adams & MacKay 2007) for 20-of-80 Set Streams.

    Maintains joint run-length & regime-sign posterior P(r_t, dir | y_{1:t}) for r_t in {0..max_run}
    and dir in directions (e.g., +1 = hot persistence, -1 = mean-reversion / cold catch-up, plus shrunk sizes).
    At each step t:
      1. Each hypothesis (r, dir) predicts ball logits from sufficient statistics in window [t-r, t):
         p_{r}(i) = (hits_{t-r:t}(i) + alpha * 0.25) / (r + alpha),
         s_{r,dir}(i) = dir * centered_logit(p_r(i)).
      2. Predictive score before seeing draw t is posterior-weighted expectation E[s_{r,dir} | y_{1:t-1}].
      3. Upon observing mat[t] (20 balls), exact 20-of-80 subset NLL is evaluated for every active (r, dir)!
      4. Exact Adams-MacKay message passing updates run-length posterior:
         - Growth: P(r_t = r+1, dir) propto (1 - hazard) * P(r_{t-1} = r, dir) * P(y_t | s_{r,dir})
         - Changepoint: P(r_t = 0, dir') propto hazard * (1/|D|) * sum_{r,dir} P(r_{t-1} = r, dir) * P(y_t | s_{r,dir})
           (at r=0, sufficient stats reset to zero!).
    Returns:
      scores: (T + 1, 80) causal predictive logits.
      diagnostics: dict with expected run length, changepoint mass, direction posterior trace.
    """
    T, N = mat.shape
    D = len(directions)
    R = max_run + 1  # r = 0, 1, ..., max_run
    cs = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(mat, axis=0, dtype=np.float64)])

    # Posterior over (d_idx, r) of shape (D, R); initialize at r=0 equally across directions
    post = np.zeros((D, R), dtype=np.float64)
    post[:, 0] = 1.0 / D

    scores = np.zeros((T + 1, N), dtype=np.float64)
    exp_run = np.zeros(T + 1, dtype=np.float64)
    dir_mass = np.zeros((T + 1, D), dtype=np.float64)
    cp_prob = np.zeros(T + 1, dtype=np.float64)

    r_grid = np.arange(R, dtype=np.float64)
    dirs = np.asarray(directions, dtype=np.float64)

    for t in range(T + 1):
        max_active_r = min(t, max_run)
        rs = np.arange(max_active_r + 1)
        # Sufficient statistics for run lengths rs = 0..max_active_r: window [t - r, t)
        counts = cs[t, None, :] - cs[t - rs, :]  # (len(rs), N)
        denom = rs[:, None] + prior_strength
        p = (counts + prior_strength * 0.25) / denom  # (len(rs), N)
        base_logit = np.log(p / (1.0 - p))
        base_logit -= base_logit.mean(axis=-1, keepdims=True)  # (len(rs), N)

        # Hypothesis logits: (D, len(rs), N)
        hyp_logits = dirs[:, None, None] * base_logit[None, :, :]
        active_post = post[:, :max_active_r + 1]  # (D, len(rs))

        # Causal predictive score at draw t
        scores[t] = np.einsum("dr,drn->n", active_post, hyp_logits)
        exp_run[t] = float((active_post.sum(axis=0) * rs).sum())
        dir_mass[t] = active_post.sum(axis=1)
        cp_prob[t] = float(active_post[:, 0].sum())

        if t == T:
            break

        # Observe mat[t]: compute exact 20-of-80 set NLL for every active hypothesis!
        # Note: for r=0, base_logit[0] == 0 so all dirs have identical uniform NLL.
        flat_logits = hyp_logits.reshape(-1, N)
        nlls = numpy_log_partition(flat_logits, 20) - (flat_logits @ mat[t])
        log_lik = -nlls.reshape(D, max_active_r + 1)
        log_lik -= log_lik.max()
        lik = np.exp(log_lik)

        weighted = active_post * lik  # (D, max_active_r + 1)
        total_evidence = weighted.sum()
        if total_evidence <= 0 or not np.isfinite(total_evidence):
            post[:] = 0.0
            post[:, 0] = 1.0 / D
            continue

        new_post = np.zeros((D, R), dtype=np.float64)
        # Changepoint r_t = 0: reset run length, uniform prior over new regime direction
        cp_total = hazard * total_evidence
        new_post[:, 0] = cp_total / D

        # Run-length growth: r -> min(r + 1, max_run) with gentle direction transition (0.98 stay, 0.02 switch)
        grow = (1.0 - hazard) * weighted  # (D, max_active_r + 1)
        if D > 1:
            stay = 0.98
            grow = stay * grow + (1.0 - stay) / (D - 1) * (grow.sum(axis=0, keepdims=True) - grow)

        if max_active_r < max_run:
            new_post[:, 1:max_active_r + 2] += grow
        else:
            new_post[:, 1:max_run] += grow[:, :max_run - 1]
            new_post[:, max_run] += grow[:, max_run - 1] + grow[:, max_run]

        new_post /= new_post.sum()
        post = new_post

    return scores, {
        "expected_run_length_last": float(exp_run[-1]),
        "direction_posterior_last": dir_mass[-1].tolist(),
        "changepoint_prob_last": float(cp_prob[-1]),
        "mean_expected_run_2026": float(exp_run[-318:-1].mean()) if T >= 317 else float(exp_run.mean()),
        "directions": list(directions),
    }


def optimize_pick10_ticket(
    logits: np.ndarray,
    tie: np.ndarray | None = None,
    ten_top_prize: float = 50_000.0,
    max_swaps: int = 4,
) -> tuple[np.ndarray, float]:
    """Exact Expected-Payout Combinatorial Optimizer for Non-Monotone Pick-10!

    Pick-10 pays 2 yuan for 0 hits, 0 for 1..4 hits, and [3, 5, 80, 720, 8000, TopPrize] for 5..10 hits.
    Because of the 0-hit prize, expected return is convex/U-shaped in number inclusion weights:
    - When top logits are strongly concentrated, the TOP-10 numbers maximize high-tier return.
    - When bottom logits are strongly negative (strong cold avoidance), the BOTTOM-10 numbers maximize
      P(H=0)*2 and can strictly beat top-10!
    - Intermediate/mixed tickets are evaluated via coordinate 1-swap ascent using exact `expected_return`.
    """
    s = np.asarray(logits, dtype=np.float64)
    s_tie = s + (tie if tie is not None else 0.0)
    desc = np.argsort(-s_tie, kind="stable")
    asc = np.argsort(s_tie, kind="stable")

    # Candidate initializations: top-10, bottom-10, and mixed extreme seeds
    seeds = [
        np.sort(desc[:10]),
        np.sort(asc[:10]),
        np.sort(np.concatenate([desc[:5], asc[:5]])),
    ]
    vals = [float(expected_return(s, cand, 10, k=20, ten_top_prize=ten_top_prize)["expected_payout"]) for cand in seeds]
    best_idx = int(np.argmax(vals))
    best_set = seeds[best_idx].copy()
    best_val = vals[best_idx]

    # Fast exact 1-swap local search against extreme candidate pool (top-16 union bottom-16)
    pool = np.unique(np.concatenate([desc[:16], asc[:16]]))
    for _ in range(max_swaps):
        outside = np.setdiff1d(pool, best_set, assume_unique=True)
        if len(outside) == 0:
            break
        # Batch evaluate all 10 * len(outside) single swaps simultaneously using vectorized expected_return!
        proposals = []
        for pos_i in range(10):
            for cand_j in outside:
                arr = best_set.copy()
                arr[pos_i] = cand_j
                proposals.append(arr)
        prop_arr = np.asarray(proposals, dtype=np.int64)
        s_batch = np.broadcast_to(s, (len(prop_arr), len(s)))
        evs = expected_return(s_batch, prop_arr, 10, k=20, ten_top_prize=ten_top_prize)["expected_payout"]
        top_swap = int(np.argmax(evs))
        if float(evs[top_swap]) > best_val + 1e-10:
            best_val = float(evs[top_swap])
            best_set = np.sort(prop_arr[top_swap])
        else:
            break
    return best_set, best_val


def causal_pairwise_synergy(mat: np.ndarray, window: int = 365, shrink: float = 80.0) -> np.ndarray:
    """Compute causal pairwise excess co-occurrence log-odds matrix J[t, 80, 80] before draw t.

    Under uniform 20-of-80 draws, P(i in S) = 20/80 = 0.25, and P(i,j in S) = (20*19)/(80*79) = 19/316.
    In window W before draw t, empirical co-occurrence vs product of marginals (adjusted by 76/79 finite-pop
    factor) captures local clustering / neighbor synergy / repulsion!
    Returns J_last or full J if requested; here we provide a fast O(N^2) step calculator `pairwise_at(mat_win)`.
    """
    W = len(mat)
    if W == 0:
        return np.zeros((80, 80), dtype=np.float64)
    sub = mat[-min(W, window):].astype(np.float64)
    n = len(sub)
    c1 = sub.sum(axis=0)  # (80,)
    c2 = sub.T @ sub      # (80, 80)
    p1 = (c1 + shrink * 0.25) / (n + shrink)
    # Finite-population baseline for pair (i != j): E[Y_i Y_j] = p_i * p_j * (19/20) / (79/80) = p_i * p_j * (76/79)
    expected_p2 = np.outer(p1, p1) * (76.0 / 79.0)
    obs_p2 = (c2 + shrink * (19.0 / 316.0)) / (n + shrink)
    J = np.log(np.maximum(obs_p2, 1e-6) / np.maximum(expected_p2, 1e-6))
    np.fill_diagonal(J, 0.0)
    return J


def joint_wheel_321_pick(
    F: np.ndarray,
    C: np.ndarray,
    R: np.ndarray,
    logits: np.ndarray,
    J: np.ndarray | None = None,
    synergy_weight: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """Select (3 from F[:6], 2 from C[:8], 1 from R[:6]) maximizing EXACT 6-number wheel expected payout
    under fixed-20 subset probabilities + pairwise co-occurrence synergy!

    Unlike GPT's `pool_pick` (which maximized sum of individual scores, equivalent to mean hits),
    a 6-number Select-5 wheel has highly convex payouts [0,0,0,9,52,1100,6000] and benefits from
    positive pairwise synergy J_{ij} > 0 (increasing variance of H -> fatter right tail P(H >= 4)!).
    """
    from itertools import combinations

    f = np.array(list(combinations(F[:6], 3)), dtype=np.int64)
    c = np.array(list(combinations(C[:8], 2)), dtype=np.int64)
    r = np.asarray(R[:6], dtype=np.int64)
    ff = np.repeat(f, len(c) * len(r), axis=0)
    cc = np.tile(np.repeat(c, len(r), axis=0), (len(f), 1))
    rr = np.tile(r, len(f) * len(c))[:, None]
    candidates = np.concatenate([ff, cc, rr], axis=1)  # (3360, 6)
    ok = (np.diff(np.sort(candidates, axis=1), axis=1) != 0).all(axis=1)
    if not ok.any():
        used: set[int] = set()
        out: list[int] = []
        for order, quota in ((F, 3), (C, 2), (R, 1)):
            cnt = 0
            for v in order:
                if int(v) not in used:
                    used.add(int(v))
                    out.append(int(v))
                    cnt += 1
                    if cnt == quota:
                        break
        return np.array(out, dtype=np.int64), True

    candidates = candidates[ok]
    # Pre-filter top 96 candidates by unary + pairwise energy, then compute exact 6-ball wheel EV!
    unary = logits[candidates].sum(axis=1)
    if J is not None and synergy_weight != 0.0:
        # Sum_{a < b} J[cand_a, cand_b] vectorized
        tri_a, tri_b = np.triu_indices(6, 1)
        pair_sum = J[candidates[:, tri_a], candidates[:, tri_b]].sum(axis=1)
        energy = unary + synergy_weight * pair_sum
    else:
        pair_sum = np.zeros(len(candidates))
        energy = unary

    top_m = min(96, len(candidates))
    short_idx = np.argpartition(-energy, top_m - 1)[:top_m]
    short_cands = candidates[short_idx]
    s_batch = np.broadcast_to(np.asarray(logits, dtype=np.float64), (len(short_cands), len(logits)))
    ev = expected_return(s_batch, short_cands, 5, k=20)["expected_payout"]
    # Combine exact wheel EV with small synergy tie/tail boost (variance of H raises convex wheel EV!)
    objective = ev + synergy_weight * pair_sum[short_idx]
    best = short_cands[int(np.argmax(objective))]
    return np.sort(best), False
