# Script Entrypoints

`scripts/` contains executable adapters only. Reusable feature, ranking, and ticket
logic belongs under `src/co_data_mingpan/`.

## Production orchestration

- `run_analysis_one_click_refresh.py`: explicit `production_refresh`, `shadow_refresh`, or `research_refresh` analysis refresh.
- `run_full_refresh.py`: data settlement, controller-directed derivative refit, live GBM forecast, archive, and reconciliation. On an empty installation it initializes derivatives before the first forecast freeze.
- `run_data_update.py`: draw and three-line data refresh.
- `run_derivative_refresh.py`: derivative refit of downstream artifacts (base events, residual memory, xuan5 policy rows); does not touch the core checkpoint.
- `run_core_retrain.py`: T4 core LotteryGPT retrain; writes the new checkpoint to the challenger slot only, promotion to production is manual.
- `run_update_settlement.py`: settles immutable pre-draw ScoreSurface snapshots, persists drift/cadence state, and freezes the current target before any later draw can be observed.
- `run_mainline_derivative_refresh.py`: derivative refit followed by live GBM forecast.
- `run_live_gbm_forecast.py`: current upstream-ranking and portfolio forecast.
- `run_source_anchor_pipeline.py`: source-anchor feature output.
- `run_focused_anchor_model.py`: focused top-two anchor output.
- `run_shadow_evidence.py`: evidence-gated observation output.
- `run_forward_rule_refresh.py`: independent Stage140/144/145/154/162-166 refresh.
- `run_multi_lottery.py`: honest multi-lottery backtest and prediction ledger.
- `run_reconciliation.py`: settle archived predictions against draw results.

The production derivative refresh consumes the promoted LotteryGPT checkpoint at
`reports/experiments/v8_native_token_retrieval_20260516_train/t5_struct_native_ret_sorted_s20260516/stage1_lottery_gpt_model.pt`.
It is a local model artifact and is not downloaded by environment setup or retrained
by the one-click refresh; install/promote it through the documented core-model
lifecycle before running production refresh on a clean checkout.

## Stable CLI adapters

`update_history.py`, `import_legacy.py`, `merge_predict_data.py`,
`generate_charts.py`, `run_daily_keno8.py`, `backtest_sources.py`, `doctor.py`, and
`run_integrated_keno8.py` are thin adapters for `python -m co_data_mingpan.cli`.

## Research commands

The three `run_anchor_*` scripts run falsification and ablation studies. They do not
publish production outputs. `torch_cuda_doctor.py`, `build_live_forecast.py`, and
`refresh_legacy_three_line.py` are explicit maintenance tools.

`run_ssq_region_transfer.py` is a strict walk-forward research command for testing
whether Keno8 anchor ideas improve equal-size SSQ red/blue prediction regions. Its
output is evidence only and is not consumed by the production refresh.

`run_anchor_compression_experiment.py` compresses the maintained focused anchor model top-five
anchor bands into a shadow six-number ticket. The analysis refresh records it for
forward validation, but it does not replace the shadow evidence production flow.

`run_deep_anchor_residual_experiment.py` trains a small permutation-invariant context
model to choose -1/0/+1 around each focused anchor. It remains a shadow experiment
until its paired forward comparison beats the center baseline.

`run_adaptive_anchor_system.py` evaluates the complete Gen2 region-anchor shadow:
dynamic experts, role slots, conservative replacement, reliability rejection,
online offset feedback, and a two-ticket portfolio under a strict final holdout.

`run_adaptive_anchor_validation.py` adds multi-split full-fidelity checks and
120/300/600-period history-only falsification. The latter tests whether adaptive
routing itself creates lift; it does not claim focused anchor model feature parity.

`run_adaptive_anchor_portfolio.py` searches a center-preserving first ticket and a
gated-offset second ticket. It ranks configurations by union hits corrected for
the unique union size and keeps the final 12 periods untouched for evaluation.

`run_randomness_aware_source_audit.py` audits every native pool12 source against
the exact hypergeometric null, applies FDR and a block-bootstrap data-snooping
check, then tests empirical-Bayes source-weight shrinkage over 600 walk-forward periods.
