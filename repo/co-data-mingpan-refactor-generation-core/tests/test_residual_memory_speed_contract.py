from experiments.residual_memory_producer import run as residual_memory


def test_metrics_only_sweep_matches_recording_replay() -> None:
    raw_events = [
        {
            "period": str(2026001 + index),
            "generated_order": list(range(1, 81)),
            "actual_numbers": list(range(1 + index, 21 + index)),
        }
        for index in range(3)
    ]
    config = residual_memory.SweepConfig(8, 0.98, 0.02, 0.03, 0.03, 20)
    prepared = residual_memory.prepare_events(raw_events, (5, 8, 12, 20))

    metrics = residual_memory.replay_single(prepared, config, (5, 8, 12, 20))
    recorded = residual_memory.replay_single(prepared, config, (5, 8, 12, 20), include_records=True)

    assert metrics.base_prefix == recorded.base_prefix
    assert metrics.augmented_prefix == recorded.augmented_prefix
    assert metrics.delta == recorded.delta
    assert metrics.augmented_rows == []
    assert len(recorded.augmented_rows) == len(raw_events)
