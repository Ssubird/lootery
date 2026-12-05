# Anchor Research Log

## 2026-07-11

Scope: settled targets `2026141-2026181`, current target `2026182`.

### Baseline audit

- Stage192 static top2: 37 periods, anchor average `1.2703`, random expectation
  `1.1791`, anchor lift `+0.0912`.
- Its recent 12-period anchor average is `1.0000`; the focused logit recent
  average is `1.5000`. This confirms phase drift, but does not by itself prove
  that a strategy switch improves future periods.
- Stage191 variants all have `band_union_lift < 1.0`; their wider unions must not
  be presented as evidence of predictive lift.
- Stage193 has only 12 settled rows. Its five-row held-out result is exploratory,
  not enough for promotion.

### Prequential strategy router

The router selected among static, logit, forest, and blend using only outcomes
before each target. On eight common evaluation periods:

| lookback | anchor avg | band avg | static anchor | static band |
|---:|---:|---:|---:|---:|
| 4 | 1.250 | 1.250 | 1.250 | 1.500 |
| 6 | 1.125 | 1.250 | 1.250 | 1.500 |
| 8 | 1.250 | 1.375 | 1.250 | 1.500 |

Verdict: `reject`. Recent model leadership did not survive prequential routing.

### Selection-memory anti-stick rule

A repetition penalty reduced adjacent anchor reuse and improved the full 37-period
summary. Parameters were then selected on the first 25 periods and evaluated only
on the final 12:

| model | holdout anchor avg | holdout band avg | zero-anchor periods |
|---|---:|---:|---:|
| static baseline | 1.0833 | 1.3333 | 2 |
| selected memory (window 8, penalty 0.2) | 1.0833 | 1.3333 | 3 |

Verdict: `reject`. Repetition is a visible symptom, but forced diversity did not
generalize.

### Runtime

Stage192 now shares rolling model fits between logit and blended strategies.
The recommendation payload remained byte-equivalent after JSON normalization;
measured internal runtime changed from `5.89s` to `5.30s` on this dataset.

### Feature-group ablation

Seven feature sets used the same rolling logistic model. The first 15 modelled
periods selected a feature set; the final 12 were untouched holdout data.

| feature set | dev anchor | holdout anchor | holdout band | holdout zero |
|---|---:|---:|---:|---:|
| full | 0.93 | 1.50 | 1.75 | 1 |
| no Stage191 | 1.07 | 1.42 | 1.67 | 2 |
| no Stage52 | 1.13 | 1.00 | 1.25 | 2 |
| no history | 0.87 | 1.58 | 1.83 | 1 |
| no cold | 0.87 | 1.50 | 1.75 | 1 |
| line only | 1.07 | 0.92 | 1.08 | 4 |
| line plus cold | 1.13 | 0.75 | 0.83 | 4 |

The development segment selected `no_stage52`, which failed badly on holdout.
Verdict: `reject`. Keep the full production feature set. Cold50 has almost no
marginal effect inside the full model, while promoting line-plus-cold alone is
actively harmful on holdout.
