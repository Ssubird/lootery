from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from co_data_mingpan.config import AppConfig, load_config
from co_data_mingpan.data.json_io import read_json, write_json


SAMPLE_CONFIG = Path("config") / "keno8.sample.yaml"
SAMPLE_PREDICT_DATA = Path("data/sample/keno8_predict_data.sample.json")
EXPERIMENTS_ROOT = Path("experiments")


def sample_config_with_predict_data(tmp_path: Path) -> AppConfig:
    return sample_config_at(tmp_path / "keno8_predict_data.json")


def sample_config_at(predict_data: Path) -> AppConfig:
    config = load_config(SAMPLE_CONFIG)
    sample_rows = read_json(SAMPLE_PREDICT_DATA)
    next_chart = predict_data.parent / "keno8_next_chart.json"
    write_json(predict_data, sample_rows)
    write_json(next_chart, sample_rows[-1])
    return replace(
        config,
        paths=replace(
            config.paths,
            predict_data=predict_data,
            next_chart=next_chart,
            reports_dir=predict_data.parent / "reports",
            archive_daily_report=None,
        ),
    )


def load_experiment_module(stage_dir: str) -> Any:
    """Dynamically load ``experiments/<stage_dir>/run.py`` for in-process testing.

    Experiments live outside ``src/`` and are not packaged. Tests still need to
    exercise their helpers; this loader keeps that pattern in one place so the
    test files do not each duplicate a 7-line ``spec_from_file_location`` block.
    """

    path = EXPERIMENTS_ROOT / stage_dir / "run.py"
    if not path.exists():
        raise FileNotFoundError(f"experiment module not found: {path}")
    module_name = f"{stage_dir}_run_test"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
