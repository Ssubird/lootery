---
name: lottery-mingpan-analysis
description: Use this skill when analyzing or maintaining the focused co-data-mingpan Keno8 pipeline with Zi Wei Dou Shu mingpan charts, three-line fusion, residual attention, codex Stage2 adapters, archive inputs, and window backtests.
---

# Lottery Mingpan Analysis

## Repository Scope

This skill is the project-local guide for `co-data-mingpan`, not the old broad `gemini_action_predict` experiment pack.

- New repo root: `F:/桌面/彩票预测/co-data-mingpan`.
- Main package: `src/co_data_mingpan/`.
- Main config: `config/keno8.yaml`.
- Primary outputs:
  - `reports/daily_keno8/keno8_daily_prediction_report.json`
  - `reports/daily_keno8/keno8_daily_prediction_report.md`
  - `reports/fusion_meta_experiment/keno8_residual_attention_model.json`
  - `reports/fusion_meta_experiment/keno8_residual_attention_model.md`
  - `reports/fusion_meta_experiment/keno8_source_backtest.json`
- Long-term docs:
  - `docs/architecture_design.md`
  - `docs/module_reference.md`
  - `docs/entrypoints_and_interfaces.md`
  - `docs/keno8_migration_status_report.md`
- Legacy report inputs are explicit files in `reports/local_inputs/` or committed fixtures in `reports/archive_inputs/`.

## Commands

Use these focused entry points:

```powershell
.\keno8.bat help
.\keno8.bat integrated --skip-charts
.\keno8.bat daily
.\keno8.bat backtest --window 40
.\keno8.bat doctor
python -m co_data_mingpan.cli import-legacy --game keno8 --dry-run
python -m co_data_mingpan.cli import-legacy --game keno8
python -m co_data_mingpan.cli merge --game keno8
python -m co_data_mingpan.cli daily --game keno8
python -m co_data_mingpan.cli backtest --game keno8 --window 40
python -m co_data_mingpan.cli charts --game keno8 --mode validate
python -m co_data_mingpan.cli charts --game keno8 --mode next
python -m co_data_mingpan.cli integrated --game keno8 --skip-charts
python -m co_data_mingpan.cli doctor --game keno8
```

Root batch files are intentionally limited:

- `keno8.bat`
- `run_integrated_keno8.bat`

All other commands should go through `keno8.bat`, `python -m co_data_mingpan.cli`, or the production entrypoints listed in `scripts/README.md`.

## Current Architecture

- Three daily primary lines are `mingpan`, `data`, and `fusion`.
- The current production daily report uses `archive_three_line_report` to preserve legacy `keno8_mingpan12_data_line_fusion` results exactly.
- Native sources still exist in `src/co_data_mingpan/sources/native.py`, but the daily report prefers the archived three-line result when configured.
- Residual attention has two layers:
  - current native line: `residual_attention_ml`, built from the focused source set;
  - legacy 20-source reference: parsed from `archive_residual_report` and shown as reference only.
- `doctor` must remain strict. Configured archive files should fail visibly when missing or stale; do not add silent fallbacks.

## Validation Expectations

Before saying the migration is healthy, run:

```powershell
python -m pytest -q
python -m co_data_mingpan.cli daily --game keno8
python -m co_data_mingpan.cli backtest --game keno8 --window 40
python scripts/doctor.py
git diff --check
```

Expected local checks:

- `doctor.ok == true`;
- all configured archive targets agree with the latest validation period;
- the daily target is exactly the next period after the latest draw;
- generated report targets agree across the three-line, Stage52, and anchor chain;
- tests and refresh commands expose stale or missing inputs as failures.

## Data Rules

Read `references/data-map.md` before choosing files.

- Use `data/predict/keno8_predict_data.json` for current prediction tasks.
- Use `data/full/keno8_charts_lite.json` for full historical lightweight features.
- Use `data/full/keno8_charts_full.json` only when detailed palace/star context is needed.
- Use `data/interim/keno8_charts.json` only as recent chart input for merge.
- Use `reports/local_inputs/codex_stage2/` for imported codex Stage2 reports.
- Use `reports/local_inputs/keno8_mingpan12_data_line_fusion.json` for the current legacy three-line archive.
- Use `reports/local_inputs/keno8_residual_attention_model.json` for the legacy residual reference.

## Migration Guardrails

- Do not reintroduce old broad experiment modules into runtime flow.
- Stage11 still depends on the LotteryGPT training library. Do not treat absence of a
  direct Web import as proof that this transitive backbone dependency is dead.
- Generic residual-ranking logic lives in `co_data_mingpan.evaluation.residual_ranking`.
- Production code must not import the root `experiments/` tree; remaining subprocess
  migration debt is listed in `experiments/README.md`.
- Do not import or run `strong_pool12_*`, `direct_union10_*`, `two_ticket_union_*`, or `dynamic_window_diverse_*`.
- Do not silently substitute native three-line output when an archive path is configured but missing.
- Do not claim residual parity with the old 20-source model unless the native 20-source model is actually migrated and validated.
- Keep complete reports, full chart data, and local imported inputs ignored by Git.
- Keep committed data to small fixtures and reproducible code.

## Analysis Workflow

1. Run `doctor` and inspect archive freshness.
2. Read `docs/entrypoints_and_interfaces.md` before changing commands or batch files.
3. Read `docs/module_reference.md` before changing module ownership.
4. Read generated JSON reports instead of inferring from Markdown.
5. Compare three-line outputs against `keno8_mingpan12_data_line_fusion.json`.
6. Treat residual results separately:
   - current native residual is today’s local experiment line;
   - legacy residual reference may be stale and must show target mismatch clearly.
7. Use backtest metrics with the full field set: `avg`, `ge3`, `ge4`, `ge5`, `zero`, `min`, `max`, and `exact`.
8. When working on theory/mingpan details, read `references/theory-rules.md` and avoid fixed star-to-tail mappings.

## Required Reporting

When summarizing project state, include:

- run status and commands executed;
- target period/date and data scope;
- three-line pools and metrics;
- residual current line and legacy 20-source reference status;
- direct parity verdict with the old project;
- explicit known gaps, especially native reproduction of legacy three-line internals and full 20-source residual.
