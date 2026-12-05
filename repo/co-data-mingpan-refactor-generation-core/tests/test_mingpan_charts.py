from dataclasses import replace
from pathlib import Path

from co_data_mingpan.config import load_config
from co_data_mingpan.mingpan.charts import generate_next_chart, validate_chart_inputs
from co_data_mingpan.mingpan.generator import normalize_date


def test_normalize_date() -> None:
    assert normalize_date("2026-05-12T00:00:00+00:00") == "2026-05-12"


def test_chart_inputs_validate() -> None:
    config = load_config(Path("config") / "keno8.sample.yaml")
    status = validate_chart_inputs(config)
    assert status["iztro_bridge_exists"]
    assert status["iztro_lib_exists"]


def test_sample_config_never_targets_production_next_chart() -> None:
    config = load_config(Path("config") / "keno8.sample.yaml")
    production = Path("data/predict/keno8_next_chart.json").resolve()

    assert config.paths.next_chart.resolve() != production


def test_generate_next_chart(tmp_path: Path) -> None:
    config = load_config(Path("config") / "keno8.sample.yaml")
    config = replace(
        config,
        paths=replace(config.paths, next_chart=tmp_path / "keno8_next_chart.json"),
    )
    chart = generate_next_chart(config)
    assert chart["period"]
    assert chart["daily_energy"]["mutagen"]
    assert config.paths.next_chart.is_file()
