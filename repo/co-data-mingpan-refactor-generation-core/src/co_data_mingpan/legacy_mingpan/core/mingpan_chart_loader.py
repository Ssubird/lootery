#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Load full mingpan charts from archived full data plus recent interim data."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import json
from pathlib import Path
from typing import Any


def read_json_list(path: Path, label: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError(f"{label} must be a list: {path}")
    return payload


def period_key(row: dict[str, Any]) -> int:
    period = row.get("period")
    if period is None:
        raise ValueError(f"missing period in full chart row: {row}")
    return int(str(period))


def merge_by_period(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_period: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_period[str(period_key(row))] = row
    return sorted(by_period.values(), key=period_key)


def load_full_chart_records(full_path: Path, interim_path: Path) -> list[dict[str, Any]]:
    full_rows = read_json_list(full_path, "full mingpan data")
    interim_rows = read_json_list(interim_path, "interim mingpan data")
    return merge_by_period(full_rows + interim_rows)
