# Data Map

Use these paths by default in `co-data-mingpan`:

- `data/raw/keno8_history.json`: raw settled draw history.
- `data/full/keno8_charts_full.json`: complete generated mingpan records.
- `data/full/keno8_charts_lite.json`: chronological lightweight records with period, date, numbers, daily energy, and hourly energy.
- `data/interim/keno8_charts.json`: recent generated chart rows used by merge.
- `data/predict/keno8_predict_data.json`: lightweight history plus one target record whose `numbers` is empty.
- `data/predict/keno8_next_chart.json`: target-only lightweight chart.
- `reports/local_inputs/codex_stage2/`: imported codex Stage2 reports.
- `reports/local_inputs/keno8_mingpan12_data_line_fusion.json`: current three-line legacy archive.
- `reports/local_inputs/keno8_residual_attention_model.json`: legacy residual reference.

Committed small fixtures live under:

- `data/sample/`
- `reports/archive_inputs/`

Generated full data and local inputs are intentionally ignored by Git.
