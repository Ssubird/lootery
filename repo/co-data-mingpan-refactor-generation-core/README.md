# co-data-mingpan

Focused Keno8 repository for:

- 三条主线：命盘线、数据线、融合线
- 残差注意力实验线
- 必要 codex Stage2 数据源适配
- Daily report 和窗口回测

The production path lives under `src/`, `webapp/`, and a small set of orchestration
scripts. Legacy reports are explicit comparison inputs. The DBSCAN negative-pool
implementation and covering-design optimizer are installed under `src/`; historical
experiments may consume them, but production does not import the root experiment tree.

## Quick Start

On a clean Windows machine, initialize the local Python and chart runtimes first:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_project_env.ps1
.\start.bat
```

The setup script downloads Python from Huawei Cloud, installs Python packages from
Tsinghua PyPI, and installs the vendored iztro runtime dependencies from npmmirror.

```powershell
pip install -e ".[dev]"
.\keno8.bat import-legacy --dry-run
.\keno8.bat integrated --skip-charts
.\keno8.bat doctor
pytest
```

Windows batch entries:

```powershell
.\keno8.bat help
.\keno8.bat daily
.\keno8.bat backtest --window 40
.\keno8.bat doctor
.\keno8.bat integrated --skip-charts
.\run_integrated_keno8.bat --skip-charts
```

Main module commands are the stable interface behind the batch wrapper:

```powershell
python -m co_data_mingpan.cli update-history --game keno8
python -m co_data_mingpan.cli import-legacy --game keno8 --dry-run
python -m co_data_mingpan.cli merge --game keno8
python -m co_data_mingpan.cli daily --game keno8
python -m co_data_mingpan.cli backtest --game keno8 --window 40
python -m co_data_mingpan.cli charts --game keno8 --mode validate
python -m co_data_mingpan.cli charts --game keno8 --mode next
python -m co_data_mingpan.cli charts --game keno8 --mode full --limit 5
python -m co_data_mingpan.cli integrated --game keno8 --update-history --skip-charts
python -m co_data_mingpan.cli doctor --game keno8
```

## Main Files

- `config/keno8.yaml`: local runnable paths, legacy import roots, enabled sources, and validation windows.
- `config/keno8.sample.yaml`: committed sample config used by tests and clean-clone validation.
- `src/co_data_mingpan/`: production package.
- `scripts/README.md`: the small executable surface and ownership rules.
- `experiments/README.md`: isolated historical research and remaining migration debt.
- `docs/architecture_design.md`: architecture, data flow, and design boundaries.
- `docs/module_reference.md`: module ownership and modification guide.
- `docs/entrypoints_and_interfaces.md`: CLI, batch, script, config, and JSON interfaces.
- `docs/keno8_migration_status_report.md`: migration status, parity checks, run results, and known gaps.
- `.codex/skills/lottery-mingpan-analysis/`: project-local Codex skill adapted to the focused repo.
- `reports/archive_inputs/`: sample old-report fixtures for tests.
- `reports/local_inputs/`: ignored imported live report inputs.
- `data/sample/`: small reproducible sample inputs.
- `vendor/iztro/`: minimal copied iztro runtime.

## Focused Pipeline

The integrated entry performs only:

1. optional Keno8 history update;
2. optional focused import from the configured old repos;
3. iztro chart generation;
4. `full lite + optional interim legacy overlay + next` predict-data merge;
5. daily three-line report, residual report, and source backtest.

It does not import or run `strong_pool12_*`, `direct_union10_*`, `two_ticket_union_*`, or the old broad experiment pack.

Root batch files are intentionally minimal:

- `keno8.bat`: unified command dispatcher.
- `run_integrated_keno8.bat`: compatibility shortcut for the default focused pipeline.

## Data Policy

Full generated reports, downloaded history, chart JSON, caches, and local secrets are
ignored by Git. Existing local files remain available to the web app, but Git tracks
only `reports/archive_inputs/` fixtures and `data/sample/`. Regenerate runtime outputs
through the CLI or the analysis-page refresh button.

## Active Web Surface

The server redirects `/` to `/analysis`. The maintained pages are analysis, purchases,
multi-lottery, reconciliation, strong rules, model status, prediction history, and task
details. Removed research pages remain available in Git history instead of being kept
as inactive production code.

The LotteryGPT training library remains because the active Stage11 backbone depends on
it. Its obsolete command wrappers and historical design-note series were removed.
Generic residual ranking lives in `src/co_data_mingpan/evaluation/residual_ranking.py`.

## Iztro Notes

The repo vendors the minimal runtime needed for chart generation. It does not copy `node_modules`, docs, generated website files, or unrelated examples. `node` must be available on PATH because the Python generator calls `vendor/iztro/tools/iztro_bridge.js`; the Windows setup script installs the required production packages under `vendor/iztro/node_modules`.
