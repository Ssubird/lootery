# Keno8 Mainline Architecture

## Production Decision Path

The analysis page has one production decision path:

```text
history update
  -> chart/predict merge
  -> daily three lines + residual
  -> settle previous immutable score surface
  -> optional T3 derivative refit
  -> live GBM forecast
  -> archive + reconciliation
```

Shadow and research profiles may then evaluate source anchors, focused anchors,
matched-null evidence, and adaptive policies. Those outputs do not replace the
production forecast unless the evidence gate explicitly promotes them.

The active domain roles are:

| Role | Current implementation | Stable output |
|---|---|---|
| live GBM forecast | pairwise ticket verifier + portfolio selector | `reports/experiments/live_forecast/` |
| source anchor pipeline | source-anchor feature/training services | `reports/source_anchor_pipeline/` |
| focused anchor model | constrained anchor selector | `reports/focused_anchor_model/` |
| shadow evidence | evidence-gated ticket policy | `reports/shadow_evidence/` |
| source random-null audit | randomness-aware shadow | `reports/randomness_aware_source_audit/` |

The analysis page may read only these stable outputs, the daily/residual reports,
the archive, and reconciliation data.

## Refresh Profiles

`analysis_one_click_refresh` refreshes only artifacts consumed by the production
decision path. It intentionally skips:

- Stage105/109/110 purchase research;
- Stage140-177 forward-rule research;
- Stage178-190 superseded anchor experiments;
- multi-lottery experiments.

Those lanes keep independent task kinds and pages. A research refresh must not be
added to the production button unless a production service reads its output and a
target-period contract is tested.

`full_refresh` contains data settlement, controller-directed derivative refit, live
GBM forecast, and archive work. The production analysis profile invokes it with
explicit derivative reuse. Shadow and research profiles are separate, nonblocking
commands. On a clean install with no derivative pointer or settlement history, the
first refresh initializes derivative artifacts before freezing its first forecast;
existing settlement state keeps the normal settle-before-refit order.

## Artifact Contracts

Every production step must satisfy all of these rules:

1. The process exits successfully.
2. Its expected JSON is created in the current task directory or stable report path.
3. The report target equals the upstream target.
4. Historical evaluation reads period-specific archived inputs, never today's stable
   file as a substitute.
5. Failures remain visible; stale or missing inputs are not silently replaced.

Task directories contain execution evidence. Stable `reports/` paths are the current
read model. `reports/archive/<period>/` is the immutable period snapshot used for
replay and reconciliation.

## Dependency Rules

- Web routes enqueue tasks and render view models; they do not run models.
- Pipeline scripts orchestrate; scoring and feature logic belongs under `src/`.
- Production modules must not import another script as a library.
- New experiments stay outside the production refresh until forward validation and
  an explicit consumer justify promotion.
- The LotteryGPT core trainer owns the remaining training dependency. Generic
  algorithms belong in the relevant `src/` domain package instead of that model tree.
- Child Python processes use the worker's `sys.executable` and the current `src/`.

## Known Migration Debt

The production anchor chain now lives under `src/co_data_mingpan/anchor_pipeline/`;
only falsification and ablation code remains in `src/co_data_mingpan/experiments/`.
The reusable covering-design algorithm now lives under
`co_data_mingpan.optimization`. Production calls a focused
`co_data_mingpan.sources.negative_pool` interface; disproven overlay
training path is no longer loaded by the analysis page. Its installed implementation
lives under `co_data_mingpan.negative_pool_core`; historical Stage60-77 experiments
consume that package, and production code has no imports from the root `experiments/`
tree. Historical numbered paths remain readable only at provenance boundaries;
new modules, task kinds, payload fields, and artifact filenames use domain roles.
