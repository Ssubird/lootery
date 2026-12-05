"""Tests for co_data_mingpan.run_progress.write_progress (改造计划 A2).

Guards the single writer of progress.json that the webapp worker-status strip reads
to show 第 N/total 步 while a long task runs.
"""
from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.run_progress import PROGRESS_FILENAME, write_progress


def test_writes_step_total_label(tmp_path: Path) -> None:
    write_progress(tmp_path, step=3, total=9, label="stage52")
    data = json.loads((tmp_path / PROGRESS_FILENAME).read_text(encoding="utf-8"))
    assert data["step"] == 3
    assert data["total"] == 9
    assert data["label"] == "stage52"
    assert data["phase"] == "running"
    assert "updated_at" in data


def test_creates_output_dir_and_overwrites(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "run"
    write_progress(target, step=1, total=3, label="a")
    write_progress(target, step=3, total=3, label="done", phase="done")
    data = json.loads((target / PROGRESS_FILENAME).read_text(encoding="utf-8"))
    assert data["step"] == 3
    assert data["phase"] == "done"
