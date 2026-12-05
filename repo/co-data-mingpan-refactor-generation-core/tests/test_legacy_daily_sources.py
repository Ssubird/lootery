from co_data_mingpan.config import load_config
from co_data_mingpan.sources.legacy_daily import CONSENSUS_SOURCE, load_legacy_daily_bundle


def test_legacy_daily_adapter_reads_current_and_history() -> None:
    config = load_config("config/keno8.sample.yaml")
    bundle = load_legacy_daily_bundle(
        current_path=config.paths.archive_daily_report,
        history_dir=config.paths.archive_daily_history_dir,
        target_period="2026122",
    )

    current_names = {source.name for source in bundle.current}
    historical_names = {source.name for source in bundle.historical}
    assert CONSENSUS_SOURCE in current_names
    assert "legacy_daily_fusion" in current_names
    assert "legacy_exp_residual_attention_pool12_ge5" in historical_names


def test_legacy_daily_adapter_rejects_stale_current() -> None:
    config = load_config("config/keno8.sample.yaml")
    bundle = load_legacy_daily_bundle(
        current_path=config.paths.archive_daily_report,
        history_dir=config.paths.archive_daily_history_dir,
        target_period="2026123",
    )

    assert bundle.current == ()
    assert bundle.diagnostics
