"""Exact fixed-cardinality set probabilities for the 20-of-80 lottery.

P(Y=S) = exp(sum(logits[S])) / e_k(exp(logits)), |S|=k.
All number indices accepted here are ZERO based.  The last logits axis is the
number axis; earlier axes are independent batch dimensions.  Hit distributions
are joint set distributions, so a six-number wheel is never treated as six
independent tickets.

The top `covered` logits maximize expected payout when payout is nondecreasing
in the number of hits: exchanging a selected low-weight number for an unselected
high-weight number increases H in stochastic order (condition on all other
numbers and pair the outcomes containing exactly one of the exchanged pair).
This applies to select-3/4/5 wheels. Select-10 pays for zero hits and is not
monotone, so that exchange argument does NOT establish a select-10 optimum.

Select-3/4/5 amounts follow work/kfeat.py's current prize table. Select-10 follows
work/u2_autostage.py, whose 5,000,000 top prize is a CEILING assumption for the
floating jackpot. Pass ten_top_prize or a prize_table for an effective amount.
"""
from __future__ import annotations

from math import comb
from typing import Any

import numpy as np
import torch


PRIZES = {
    3: {3: 52.0, 2: 3.0},
    4: {4: 93.0, 3: 5.0, 2: 3.0},
    5: {5: 1000.0, 4: 20.0, 3: 3.0},
    10: {10: 5_000_000.0, 9: 8000.0, 8: 720.0, 7: 80.0,
         6: 5.0, 5: 3.0, 0: 2.0},
}


def _check_k(k: int, n: int) -> int:
    if not isinstance(k, (int, np.integer)) or not 0 <= int(k) <= n:
        raise ValueError(f"k must be an integer in [0,{n}]")
    return int(k)


def _numpy_logits(logits: Any) -> np.ndarray:
    s = np.asarray(logits, dtype=np.float64)
    if s.ndim < 1 or not np.isfinite(s).all():
        raise ValueError("logits must have a number axis and finite values")
    return s


def _numpy_log_coefficients(scores: np.ndarray, k: int) -> np.ndarray:
    """log e_0..e_k, including -inf for unreachable coefficients."""
    dp = np.full(scores.shape[:-1] + (k + 1,), -np.inf)
    dp[..., 0] = 0.0
    for i in range(scores.shape[-1]):
        high = min(i + 1, k)
        if high:
            # RHS uses the previous prefix simultaneously; no in-place recurrence.
            dp[..., 1:high + 1] = np.logaddexp(
                dp[..., 1:high + 1],
                dp[..., :high] + scores[..., i, None],
            )
    return dp


def numpy_log_partition(logits: Any, k: int = 20) -> np.ndarray:
    """Batch log normalizer, pure NumPy, O(n*k) and O(k) temporary memory."""
    s = _numpy_logits(logits)
    k = _check_k(k, s.shape[-1])
    if s.shape[-1] == 0:
        return np.zeros(s.shape[:-1])
    offset = s.mean(axis=-1, keepdims=True)
    return _numpy_log_coefficients(s - offset, k)[..., k] + k * offset[..., 0]


log_partition = numpy_log_partition


def partition(logits: Any, k: int = 20) -> np.ndarray:
    """Ordinary normalizer. Prefer log_partition when the result can overflow."""
    with np.errstate(over="ignore"):
        return np.exp(numpy_log_partition(logits, k))


def torch_log_partition(logits: torch.Tensor, k: int = 20) -> torch.Tensor:
    """Differentiable log normalizer with no unreachable -inf/-inf operations."""
    if not torch.is_tensor(logits) or logits.ndim < 1 or not logits.is_floating_point():
        raise ValueError("logits must be a floating PyTorch tensor with a number axis")
    n = logits.shape[-1]
    k = _check_k(k, n)
    if n == 0 or k == 0:
        return logits.sum(dim=-1) * 0.0
    offset = logits.mean(dim=-1, keepdim=True)
    centered = logits - offset
    dp = centered.new_zeros(centered.shape[:-1] + (1,))
    for i in range(n):
        old_len = dp.shape[-1]
        high = min(i + 1, k)
        keep = dp[..., :1]
        common = min(high, old_len - 1)
        pieces = [keep]
        if common:
            pieces.append(torch.logaddexp(
                dp[..., 1:common + 1],
                dp[..., :common] + centered[..., i, None],
            ))
        if high >= old_len:
            # Newly reachable highest coefficient has exactly one predecessor.
            pieces.append(dp[..., old_len - 1:old_len] + centered[..., i, None])
        dp = torch.cat(pieces, dim=-1)
    return dp[..., k] + k * offset[..., 0]


def conditional_set_nll(logits: torch.Tensor, y: torch.Tensor, k: int = 20,
                        reduction: str = "mean") -> torch.Tensor:
    """Observed fixed-k subset negative log likelihood (one value per draw).

    y must be a binary indicator tensor matching logits with exactly k ones per
    draw. Uniform 20/80 loss is log C(80,20)=42.7093344013, without division by k.
    """
    if logits.shape != y.shape:
        raise ValueError("logits and y must have the same shape")
    k = _check_k(k, logits.shape[-1])
    if not torch.isfinite(logits).all() or not torch.isfinite(y).all():
        raise ValueError("logits and y must be finite")
    if not ((y == 0) | (y == 1)).all() or not (y.sum(dim=-1) == k).all():
        raise ValueError("each y row must be binary with exactly k ones")
    # Center before subtracting large log quantities; this also makes shift
    # invariance numerically stable at very large common offsets.
    centered = logits - logits.mean(dim=-1, keepdim=True) if logits.shape[-1] else logits
    result = torch_log_partition(centered, k) - (centered * y).sum(dim=-1)
    if reduction == "none":
        return result
    if reduction == "sum":
        return result.sum()
    if reduction == "mean":
        return result.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def marginal_probabilities(logits: Any, k: int = 20) -> np.ndarray:
    """Each number's inclusion probability; each batch row sums to k."""
    s = _numpy_logits(logits)
    n = s.shape[-1]
    k = _check_k(k, n)
    if k == 0:
        return np.zeros_like(s)
    if k == n:
        return np.ones_like(s)
    centered = s - s.mean(axis=-1, keepdims=True)
    shape = centered.shape[:-1] + (n + 1, k + 1)
    prefix, suffix = np.full(shape, -np.inf), np.full(shape, -np.inf)
    prefix[..., 0, 0] = suffix[..., n, 0] = 0.0
    for i in range(n):
        prefix[..., i + 1, :] = prefix[..., i, :]
        high = min(i + 1, k)
        prefix[..., i + 1, 1:high + 1] = np.logaddexp(
            prefix[..., i, 1:high + 1],
            prefix[..., i, :high] + centered[..., i, None],
        )
    for i in range(n - 1, -1, -1):
        suffix[..., i, :] = suffix[..., i + 1, :]
        high = min(n - i, k)
        suffix[..., i, 1:high + 1] = np.logaddexp(
            suffix[..., i + 1, 1:high + 1],
            suffix[..., i + 1, :high] + centered[..., i, None],
        )
    # e_(k-1)(all except i) is the convolution of prefix i and suffix i+1.
    term = prefix[..., :n, :k] + suffix[..., 1:, :k][..., ::-1]
    excluding = np.logaddexp.reduce(term, axis=-1)
    return np.exp(centered + excluding - prefix[..., n, k, None])


def _split_selection(logits: Any, selected: Any):
    s = _numpy_logits(logits)
    sel = np.asarray(selected)
    if sel.ndim < 1 or not np.issubdtype(sel.dtype, np.integer):
        raise ValueError("selected must be a zero-based integer index array")
    cover, n = sel.shape[-1], s.shape[-1]
    if cover > n or np.any((sel < 0) | (sel >= n)):
        raise ValueError("selected indices are out of bounds")
    sel = np.broadcast_to(sel, s.shape[:-1] + (cover,))
    if cover > 1 and np.any(np.diff(np.sort(sel, axis=-1), axis=-1) == 0):
        raise ValueError("selected indices must be unique within each row")
    inside = np.take_along_axis(s, sel, axis=-1)
    mask = np.ones(s.shape, dtype=bool)
    np.put_along_axis(mask, sel, False, axis=-1)
    outside = s[mask].reshape(s.shape[:-1] + (n - cover,))
    return s, inside, outside


def numpy_hit_distribution(logits: Any, selected: Any, k: int = 20) -> np.ndarray:
    """P(H=0..covered) under the fixed-k law; batch selected sets supported."""
    s, inside, outside = _split_selection(logits, selected)
    n, cover = s.shape[-1], inside.shape[-1]
    k = _check_k(k, n)
    offset = s.mean(axis=-1, keepdims=True) if n else np.zeros(s.shape[:-1] + (1,))
    li = _numpy_log_coefficients(inside - offset, min(k, cover))
    lo = _numpy_log_coefficients(outside - offset, min(k, n - cover))
    z = _numpy_log_coefficients(s - offset, k)[..., k]
    result = np.zeros(s.shape[:-1] + (cover + 1,))
    for h in range(max(0, k - (n - cover)), min(cover, k) + 1):
        result[..., h] = np.exp(li[..., h] + lo[..., k - h] - z)
    # Correct harmless roundoff; exact mass is one.
    return result / result.sum(axis=-1, keepdims=True)


hit_distribution = numpy_hit_distribution


def payout(play: int, hits: Any, covered: int | None = None, *,
           ten_top_prize: float = 5_000_000.0,
           prize_table: dict[int, float] | None = None) -> np.ndarray:
    """Total yuan returned by a complete choose(covered,play) wheel, at 1x.

    For play=5, covered=6 returns [0,0,0,9,52,1100,6000]. Cost is 12 yuan.
    Select-10's top prize is floating; its default is the old report's ceiling.
    """
    if play not in PRIZES:
        raise ValueError("supported plays are 3,4,5,10")
    covered = play if covered is None else int(covered)
    if covered < play:
        raise ValueError("covered must be at least play")
    h = np.asarray(hits)
    if np.any(h != np.floor(h)) or np.any((h < 0) | (h > covered)):
        raise ValueError("hits must be integer counts in [0,covered]")
    table = dict(PRIZES[play] if prize_table is None else prize_table)
    if play == 10 and prize_table is None:
        table[10] = float(ten_top_prize)
    if any(not np.isfinite(v) or v < 0 for v in table.values()):
        raise ValueError("prizes must be finite and nonnegative")
    lookup = np.array([
        sum(comb(hh, j) * comb(covered - hh, play - j) * table.get(j, 0.0)
            for j in range(max(0, play - (covered - hh)), min(hh, play) + 1))
        for hh in range(covered + 1)
    ])
    return lookup[h.astype(np.int64)]


def expected_return(logits: Any, selected: Any, play: int, k: int = 20, *,
                    ten_top_prize: float = 5_000_000.0,
                    prize_table: dict[int, float] | None = None) -> dict[str, Any]:
    """Exact conditional payout, cost, return/stake, net, and hit law.

    This is a model expectation, not a validated forecast. Batch outputs retain
    logits' batch axes; cost is a scalar shared by the batch.
    """
    selected = np.asarray(selected)
    if selected.ndim < 1:
        raise ValueError("selected must have a number axis")
    cover = selected.shape[-1]
    pmf = numpy_hit_distribution(logits, selected, k)
    awards = payout(play, np.arange(cover + 1), cover,
                    ten_top_prize=ten_top_prize, prize_table=prize_table)
    cost = float(2 * comb(cover, play))
    value = pmf @ awards
    return {"hit_distribution": pmf, "payout_by_hits": awards,
            "cost": cost, "expected_payout": value, "expected_net": value - cost,
            "return_ratio": value / cost, "roi": value / cost - 1.0,
            "top_score_optimal_by_monotonicity": bool(np.all(np.diff(awards) >= 0)),
            "ten_top_prize_assumption": float(ten_top_prize) if play == 10 and prize_table is None else None}
