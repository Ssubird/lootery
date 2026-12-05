# Module Reference

## Package Layout

```text
src/co_data_mingpan/
  cli.py
  config.py
  constants.py
  doctor.py
  data/
  fusion/
  mingpan/
  pipeline/
  reports/
  sources/
```

## `cli.py`

Stable command interface for the repository.

Subcommands:

- `update-history`
- `import-legacy`
- `merge`
- `charts`
- `daily`
- `backtest`
- `doctor`
- `integrated`

Add new user-facing commands here only when they are stable enough to support.

## `config.py`

Loads YAML config into frozen dataclasses.

Key dataclasses:

- `PathConfig`
- `FeatureConfig`
- `FusionConfig`
- `MingpanConfig`
- `AppConfig`

Rules:

- Keep paths in config, not hardcoded in business logic.
- Use `optional_path` only for inputs that are genuinely optional.
- Prefer explicit errors for missing required paths.

## `doctor.py`

Repository readiness checks.

Current checks:

- required data files exist;
- iztro bridge and lib exist;
- codex Stage2 reports exist;
- raw/predict JSON are lists;
- three-line archive freshness matches current target;
- residual archive is readable and reports source count;
- forbidden old experiment imports are absent.

Add checks here when a runtime prerequisite becomes important.

## `data/`

Data IO and local data transformation.

- `json_io.py`: strict JSON read/write helpers.
- `repositories.py`: raw history, chart, and predict-data repositories.
- `history_update.py`: Keno8 history download/merge.
- `chart_merge.py`: merges full lite, interim, and next chart into predict data.
- `importers.py`: focused old-repo import plan and copy logic.

Modification notes:

- JSON reads use `utf-8-sig`.
- JSON writes use `utf-8`.
- Merge logic should raise on conflicts; do not silently choose one source.

## `mingpan/`

Iztro chart generation and chart validation.

- `generator.py`: calls Node bridge under `vendor/iztro/tools/iztro_bridge.js`.
- `charts.py`: validates/generates next and full chart files.

Modification notes:

- Keep `vendor/iztro/` minimal.
- Do not require old iztro docs/site/build outputs.
- Missing Node or invalid bridge output should fail visibly.

## `sources/`

Adapters that produce unified `NumberSource` rows.

- `models.py`: `NumberSource`, actual consistency validation.
- `codex_stage2.py`: reads focused codex Stage2 reports.
- `native.py`: builds native mingpan/data/fusion/residual-reference sources.
- `archive.py`: adapter for archived daily report shapes.
- `source_set.py`: builds current and historical `SourceSet`.

Modification notes:

- New data providers should become `NumberSource` producers.
- Avoid importing fusion/report modules into source adapters unless the dependency is one-way and explicit.

## `fusion/`

Metrics, three-line adapters, residual models, and backtests.

- `metrics.py`: hit metrics and unique number helpers.
- `three_lines.py`: native three-line construction and data-scope helpers.
- `archive_three_line.py`: legacy three-line report adapter.
- `residual_attention_ml.py`: native residual feature matrix and ExtraTrees model.
- `residual_attention.py`: residual report assembly.
- `backtest.py`: source metrics and archive-line metrics.

Modification notes:

- Daily primary output currently uses `archive_three_line.py`.
- Native `three_lines.py` still matters for source set and residual features.

## `reports/`

JSON/Markdown report writers.

- `daily.py`: daily three-line + residual summary.
- `residual.py`: residual model report.

Modification notes:

- JSON is the stable machine interface.
- Markdown is a human view of the JSON, not a separate source of truth.
- Keep main daily report short: primary three lines plus residual experiment line.

## `pipeline/`

Focused end-to-end orchestration.

- `integrated.py`: imports, updates, charts, merge, daily, residual, backtest.

Modification notes:

- This layer orchestrates; it should not contain scoring logic.
- Long-running or optional stages should be explicit CLI flags.

## `scripts/`

Thin Python entry scripts for direct local use.

These wrap `co_data_mingpan.cli` and keep command defaults small. They are not separate business logic.

## `vendor/iztro/`

Minimal vendored runtime needed for chart generation.

Do not commit:

- `node_modules`
- docs site output
- temporary bridge output

## Test Layout

Tests live in `tests/`.

Important coverage:

- config/repository parsing;
- history merge conflicts;
- doctor checks;
- chart generation;
- codex Stage2 adapters;
- source metrics;
- daily report;
- residual report;
- integrated pipeline sample run.

`tests/conftest.py` caches the sample source set to keep the full test run under the 60-second backend timeout.
