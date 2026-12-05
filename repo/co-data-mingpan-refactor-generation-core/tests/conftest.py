from __future__ import annotations

from pathlib import Path

import pytest

from co_data_mingpan.fusion.source_set import build_runtime_source_set
from co_data_mingpan.sources.source_set import SourceSet
from helpers import sample_config_at


@pytest.fixture(scope="session")
def sample_runtime(tmp_path_factory: pytest.TempPathFactory) -> tuple[object, SourceSet]:
    root = tmp_path_factory.mktemp("sample_runtime")
    config = sample_config_at(root / "keno8_predict_data.json")
    return config, build_runtime_source_set(config)
