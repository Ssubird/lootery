# Entrypoints And Interfaces

## Preferred Windows Entrypoints

Root batch files are intentionally limited.

The runtime decision path and research-lane boundary are documented in
`docs/mainline_architecture.md`.

### `keno8.bat`

Unified dispatcher for everyday commands.

Examples:

```powershell
.\keno8.bat help
.\keno8.bat integrated --skip-charts
.\keno8.bat integrated --import-legacy --skip-charts
.\keno8.bat daily
.\keno8.bat backtest --window 40
.\keno8.bat doctor
.\keno8.bat import-legacy --dry-run
.\keno8.bat merge
.\keno8.bat update-history
.\keno8.bat charts --mode validate
.\keno8.bat charts --mode next
```

### `run_integrated_keno8.bat`

Compatibility shortcut for the focused integrated pipeline.

Equivalent shape:

```powershell
python scripts/run_integrated_keno8.py %*
```

Keep this file because it is the easiest one-click entry for daily use.

## Stable Python CLI

The stable interface is shown below. On Windows, prefer `keno8.bat`, which pins
`PYTHONPATH` to this checkout's `src/` and avoids loading a sibling editable install.

```powershell
python -m co_data_mingpan.cli <command> --game keno8 [options]
```

Commands:

| command | Purpose | Output |
|---|---|---|
| `update-history` | download and merge raw Keno8 draw history | `data/raw/keno8_history.json` |
| `import-legacy` | copy focused old-repo inputs into local ignored paths | `reports/local_inputs/`, `data/` |
| `merge` | merge full lite, optional interim legacy overlay, and next chart data | `data/predict/keno8_predict_data.json` |
| `charts` | validate/generate chart files | `data/full/`, `data/predict/` |
| `daily` | build daily and residual reports | `reports/daily_keno8/`, `reports/fusion_meta_experiment/` |
| `backtest` | backtest source pools | `reports/fusion_meta_experiment/keno8_source_backtest.json` |
| `doctor` | readiness checks | stdout JSON |
| `integrated` | focused end-to-end local pipeline | reports + backtest |

## Thin Script Entrypoints

Scripts in `scripts/` are thin wrappers around the stable CLI.

| script | CLI command |
|---|---|
| `scripts/update_history.py` | `update-history --game keno8` |
| `scripts/import_legacy.py` | `import-legacy --game keno8` |
| `scripts/merge_predict_data.py` | `merge --game keno8` |
| `scripts/generate_charts.py` | `charts --game keno8` |
| `scripts/run_daily_keno8.py` | `daily --game keno8` |
| `scripts/backtest_sources.py` | `backtest --game keno8` |
| `scripts/doctor.py` | `doctor --game keno8` |
| `scripts/run_integrated_keno8.py` | `integrated --game keno8` |

Do not put business logic in these scripts.

## Config Interface

Main config file:

```text
config/keno8.yaml
```

Important keys:

```yaml
paths:
  raw_history: data/raw/keno8_history.json
  predict_data: data/predict/keno8_predict_data.json
  charts_lite: data/full/keno8_charts_lite.json
  charts_full: data/full/keno8_charts_full.json
  interim_charts: data/interim/keno8_charts.json
  reports_dir: reports
  codex_stage2_reports_dir: reports/local_inputs/codex_stage2
  archive_three_line_report: reports/local_inputs/keno8_mingpan12_data_line_fusion.json
features:
  enabled_sources:
    - mingpan
    - codex_stage2
    - cold
    - state
    - residual
fusion:
  validation_window: 40
  selection_window: 16
three_lines:
  mode: native              # native 或 archive，不能按 archive lag 自动切换
  archive:
    role: comparison_only   # native 生产模式下 archive 仅用于对照
```

Changing paths should not require code edits.

## JSON Interfaces

### Daily Report

Path:

```text
reports/daily_keno8/keno8_daily_prediction_report.json
```

Top-level keys:

- `generated_at`
- `target`
- `data_scope`
- `three_line_scope`
- `three_lines`
- `experiment_lines`
- `source_summary`

Production refresh artifacts are written under the task output directory with
an immutable `manifest.json`. After the critical DAG passes, the only stable
pointer is `reports/stable/analysis_refresh.json`; it is updated atomically.
Required summaries must expose a target period matching the current predict
target. Missing, malformed, stale, or mismatched artifacts are failures.

`three_lines[]` fields:

- `key`: `mingpan`, `data`, or `fusion`
- `label`
- `pool12`
- `pick5`
- `validation`
- `calibration`
- `method`
- `source`
- `config`

### Residual Report

Path:

```text
reports/fusion_meta_experiment/keno8_residual_attention_model.json
```

Top-level keys:

- `line`
- `source`
- `current`
- `metric`
- `feature_matrix`
- `codex_source_backtest`

Important rule:


### Source Backtest

Path:

```text
reports/fusion_meta_experiment/keno8_source_backtest.json
```

Top-level keys:

- `window`
- `source_count`
- `sources`

Metric fields:

- `n`
- `avg`
- `ge3`
- `ge4`
- `ge5`
- `zero`
- `min`
- `max`
- `exact`

## Common Modification Map

| Change needed | Start here |
|---|---|
| Add a new CLI command | `src/co_data_mingpan/cli.py` |
| Add a new config path | `src/co_data_mingpan/config.py`, `config/keno8.yaml`, `config/keno8.sample.yaml` |
| Add a new source provider | `src/co_data_mingpan/sources/` |
| Change daily Markdown/JSON | `src/co_data_mingpan/reports/daily.py` |
| Change residual features/model | `src/co_data_mingpan/fusion/residual_attention_ml.py` |
| Change archive three-line parsing | `src/co_data_mingpan/fusion/archive_three_line.py` |
| Change doctor readiness checks | `src/co_data_mingpan/doctor.py` |
| Change integrated orchestration | `src/co_data_mingpan/pipeline/integrated.py` |

## Validation Commands After Changes

```powershell
python -m pytest -q
python -m co_data_mingpan.cli daily --game keno8
python -m co_data_mingpan.cli backtest --game keno8 --window 40
python scripts/doctor.py
git diff --check
```
