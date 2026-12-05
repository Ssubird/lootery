# Randomness-Aware Mainline

## Problem

The previous mainline reported raw hit averages and threshold counts. Those are
not sufficient evidence for a Keno8 source because:

- a pool of size `k` already has random expected hits `k * 20 / 80`;
- the variance is large even under a fair random draw;
- many source weights and rule variants have been tried on overlapping history;
- selecting the best observed rule creates data-snooping bias;
- a source can lead over 300 periods and fail over the latest 40 periods.

## Null Model

For a fixed pool of size `k`, hits follow the hypergeometric null
`Hypergeometric(N=80, K=20, n=k)`.

For pool12:

- expected hits: `3.0`;
- variance: `12 * .25 * .75 * 68 / 79 = 1.936709`.

Every shared `ticket_metric` now reports the random expectation, variance,
mean lift, nominal z score, and one-sided p value. These nominal values are not
promotion evidence by themselves because strategy selection also needs a
multiple-search correction.

## Source Audit

`randomness_aware_source_audit` evaluates the four reproducible native sources
and an equal-rank blend over 40, 120, 300, and 600 periods.

It adds four controls:

1. Benjamini-Hochberg FDR across the candidate source family.
2. A circular block-bootstrap approximation to White's Reality Check.
3. Beta-prior shrinkage of each source hit rate toward the random rate `0.25`.
4. Strict walk-forward selection with the final 120 periods held out.

The shrinkage aggregator may abstain. Zero evidence produces zero source
weight; it is not silently replaced by a default blend.

## Current Evidence

- Equal blend has positive long-window evidence over 300 and 600 periods.
- Equal blend has no useful evidence over the latest 40 periods.
- The selected shrinkage model beats fixed fusion by `0.208` hits on the final
  120 periods, but the paired randomization p value is `0.109`.
- It beats equal blend by only `0.042`, paired p value `0.782`.
- Three of four rolling 120-period blocks are positive; one is negative.

Therefore the randomness-aware source line remains an observation shadow. The
production fusion weights are not replaced.

## Promotion Gate

A source-weighting candidate can replace production fusion only when all are
true on untouched forward data:

- positive random-adjusted selective value;
- at least 25 percent non-abstained coverage;
- paired improvement over equal blend;
- paired p value below `0.10` during research and below `0.05` for promotion;
- no negative result in the latest two 120-period rolling blocks;
- the source family survives FDR and the data-snooping Reality Check.

## References

- White, H. (2000), [A Reality Check for Data Snooping](https://doi.org/10.1111/1468-0262.00152).
- Hansen, P. R. (2005), [A Test for Superior Predictive Ability](https://doi.org/10.1198/073500105000000063).
- Benjamini, Y. and Hochberg, Y. (1995), [Controlling the False Discovery Rate](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- Gruber, S. and Buettner, F. (2022), [Better Uncertainty Calibration via Proper Scores](https://proceedings.neurips.cc/paper_files/paper/2022/hash/3915a87ddac8e8c2f23dbabbcee6eec9-Abstract-Conference.html).
- Kolter, J. Z. and Maloof, M. A. (2007), [Dynamic Weighted Majority](https://www.jmlr.org/papers/v8/kolter07a.html).
