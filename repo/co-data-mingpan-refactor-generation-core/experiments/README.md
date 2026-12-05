# Historical Experiments

This tree preserves reproducible research stages. It is not a production package.

Production code under `src/` and `webapp/` must not import this tree. A few current
orchestrators still execute these files as child processes while their stable logic is
being promoted into `src/`:

- derivative producers: `base_events_producer`, `residual_memory_producer`,
  `policy_rows_producer`;
- forward-rule page: `stage140`, `stage144`, `stage145`, `stage154`, and
  `stage162` through `stage166`.

All other directories are historical evidence or test fixtures. New reusable logic
must be added under `src/co_data_mingpan/`; new studies belong under
`src/co_data_mingpan/experiments/` with a thin script only when a human-facing command
is needed.
