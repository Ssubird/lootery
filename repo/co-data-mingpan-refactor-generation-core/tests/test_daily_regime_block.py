"""The daily report must record the pooled-vs-segmented decision, and never crash on it."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from co_data_mingpan.reports.daily import regime_block


def _config(history: Path) -> SimpleNamespace:
    return SimpleNamespace(paths=SimpleNamespace(raw_history=history))


def test_regime_block_reports_pooled_on_a_stationary_history(tmp_path: Path) -> None:
    import numpy as np

    rng = np.random.default_rng(20261025)
    rows = [
        {"period": f"2026{i:03d}", "numbers": sorted(int(v) for v in rng.choice(80, size=20, replace=False) + 1)}
        for i in range(1, 260)
    ]
    history = tmp_path / "history.json"
    history.write_text(json.dumps(rows), encoding="utf-8")
    block = regime_block(_config(history))
    assert block["mode"] == "pooled"
    assert block["shrinkage"] == 0.0
    assert block["window"] is None
    assert "reason" in block and block["reason"]


def test_regime_block_degrades_instead_of_raising_on_a_missing_history(tmp_path: Path) -> None:
    block = regime_block(_config(tmp_path / "nope.json"))
    assert block["mode"] == "pooled"
    assert block["shrinkage"] == 0.0
    assert "unavailable" in block["reason"]


def test_regime_block_degrades_on_unparsable_history(tmp_path: Path) -> None:
    history = tmp_path / "bad.json"
    history.write_text("not json", encoding="utf-8")
    block = regime_block(_config(history))
    assert block["mode"] == "pooled"
    assert "unavailable" in block["reason"]
