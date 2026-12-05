# Architecture Design

## Purpose

`co-data-mingpan` is a focused Keno8 repository. It keeps the useful daily prediction path from the old projects while avoiding the old broad experiment pack as a runtime dependency.

The design target is:

- one stable CLI;
- one config file;
- explicit local/archive inputs;
- three primary daily lines;
- one residual experiment line;
- strict doctor checks instead of silent fallback.

## High-Level Flow

```text
config/keno8.yaml
        |
        v
data/raw + data/full + data/interim + data/predict
        |
        v
repositories + merge + chart generation
        |
        v
NumberSource adapters
        |
        v
SourceSet
        |
        +--> three-line report
        |
        +--> residual attention report
        |
        +--> source backtest
        |
        v
reports/
```

## Runtime Pipeline

The focused integrated pipeline is implemented in `src/co_data_mingpan/pipeline/integrated.py`.

The web analysis mainline has grown beyond this focused data pipeline. Its current
production DAG and the boundary between production and Stage research are defined in
`docs/mainline_architecture.md`.

Steps:

1. optionally import focused legacy inputs;
2. optionally update Keno8 draw history;
3. optionally generate full and next mingpan charts;
4. merge full lite, an optional interim legacy overlay, and next chart into predict data;
5. build `SourceSet`;
6. write daily report;
7. write residual report;
8. write source backtest JSON.

## Data Boundaries

All runtime paths come from `config/keno8.yaml`.

Important local paths:

- `data/raw/keno8_history.json`
- `data/full/keno8_charts_lite.json`
- `data/full/keno8_charts_full.json`
- `data/interim/keno8_charts.json`
- `data/predict/keno8_predict_data.json`
- `data/predict/keno8_next_chart.json`
- `reports/local_inputs/codex_stage2/`
- `reports/local_inputs/keno8_mingpan12_data_line_fusion.json`
- `reports/local_inputs/keno8_residual_attention_model.json`

三线来源由 `config/keno8.yaml` 的 `three_lines.mode` 显式决定。当前生产配置
为 `native`，归档三线只作为 comparison-only 输入；不会再根据归档落后多少期
自动切换生产模型。归档模式下若输入缺失或 stale，doctor 和 daily 都会显式失败。

一键分析刷新在 critical DAG 完成后写入不可变 manifest，并原子更新
`reports/stable/analysis_refresh.json`。stable pointer 只指向已通过 target、
JSON、上游产物 hash 检查的同一次运行。

Committed fixture paths:

- `data/sample/`
- `reports/archive_inputs/`

Generated full data and local imported inputs are ignored by Git.

## Source Model

The shared source contract is `NumberSource` in `src/co_data_mingpan/sources/models.py`.

Fields:

- `name`: stable source identifier.
- `family`: source family, such as `native`, `codex_stage2`, or `residual_attention_ml`.
- `period`: draw or target period.
- `ranked_numbers`: ordered unique candidate numbers.
- `actual_numbers`: settled opened numbers when available.
- `metadata`: optional structured diagnostics.

All model/report code should consume `NumberSource` or `SourceSet`, not import old experiment scripts directly.

## Three-Line Design

Daily report lines:

- `mingpan`: 命盘线
- `data`: 数据线
- `fusion`: 融合线

Current production behavior:

- If `paths.archive_three_line_report` is configured, daily report reads it through `fusion/archive_three_line.py`.
- Missing configured archive files raise visible errors.
- `doctor` checks that the archive validation range ends at current target minus one.

Native three-line sources still exist and are used in source sets/backtests, but the daily report currently prefers the archived legacy three-line result to preserve old-project parity.

## Residual Design

Residual production uses the current native `residual_attention_ml` line, built
from the focused source set. Its report contains only the current target and
its reproducible metrics.

## Strictness Rules

- Do not add silent fallback paths.
- Do not mock success for missing inputs.
- Do not hide stale archive data.
- If actual numbers disagree for the same period, raise an error.
- `doctor` is the first stop for readiness.

## Deliberately Excluded Runtime Dependencies

The focused runtime must not import or run:

- `strong_pool12_*`
- `direct_union10_*`
- `two_ticket_union_*`
- `dynamic_window_diverse_*`
- the old broad experiment pack

Static old reports may be read only through explicit archive adapters.
