#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge historical, recent-interim, and next chart data for prediction."""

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


import argparse
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[4]
VALID_GAMES = ("ssq", "keno8", "7lc", "3d", "sh15x5", "df61", "ttx4")
BAR_WIDTH = 70
KB_SIZE = 1024


@dataclass(frozen=True)
class HistoryBundle:
    rows: list[dict[str, Any]]
    lite_count: int
    interim_count: int


def configure_stdio() -> None:
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def period_key(row: dict[str, Any]) -> int:
    period = row.get("period")
    if period is None:
        raise ValueError(f"Missing period in row: {row}")
    return int(str(period))


def normalize_lite_chart(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "period": item.get("period"),
        "date": item.get("date"),
        "chineseDate": item.get("chineseDate"),
        "numbers": list(item.get("numbers") or []),
        "daily_energy": dict(item.get("daily_energy") or {}),
        "hourly_energy": dict(item.get("hourly_energy") or {}),
    }


def simplify_full_chart(item: dict[str, Any]) -> dict[str, Any]:
    horoscope = item.get("horoscope") or {}
    daily = horoscope.get("daily") or {}
    hourly = horoscope.get("hourly") or {}
    astrolabe = item.get("astrolabe") or {}
    source = item.get("source") or {}
    option = item.get("option") or {}
    return {
        "period": item.get("period"),
        "date": item.get("date") or option.get("dateStr"),
        "chineseDate": item.get("chineseDate") or astrolabe.get("chineseDate"),
        "numbers": list(source.get("numbers") or item.get("numbers") or []),
        "daily_energy": {
            "stem": daily.get("heavenlyStem"),
            "branch": daily.get("earthlyBranch"),
            "mutagen": list(daily.get("mutagen") or []),
        },
        "hourly_energy": {
            "stem": hourly.get("heavenlyStem"),
            "branch": hourly.get("earthlyBranch"),
            "mutagen": list(hourly.get("mutagen") or []),
        },
    }


def chart_to_lite(item: dict[str, Any]) -> dict[str, Any]:
    if "daily_energy" in item and "hourly_energy" in item:
        return normalize_lite_chart(item)
    return simplify_full_chart(item)


def merge_unique(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_period: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_period[str(period_key(row))] = row
    return sorted(by_period.values(), key=period_key)


def trim_history(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None:
        return rows
    if limit <= 0:
        return rows
    return rows[-limit:]


def load_history(game: str, history_limit: int | None) -> HistoryBundle:
    lite_path = PROJECT_ROOT / "data" / "full" / f"{game}_charts_lite.json"
    interim_path = PROJECT_ROOT / "data" / "interim" / f"{game}_charts.json"
    if not lite_path.exists():
        raise FileNotFoundError(lite_path)
    if not interim_path.exists():
        raise FileNotFoundError(interim_path)
    lite_rows = [chart_to_lite(row) for row in read_json(lite_path)]
    interim_rows = [chart_to_lite(row) for row in read_json(interim_path)]
    rows = trim_history(merge_unique(lite_rows + interim_rows), history_limit)
    return HistoryBundle(rows=rows, lite_count=len(lite_rows), interim_count=len(interim_rows))


def load_next_chart(game: str) -> dict[str, Any]:
    next_path = PROJECT_ROOT / "data" / "predict" / f"{game}_next_chart.json"
    if not next_path.exists():
        raise FileNotFoundError(next_path)
    return chart_to_lite(read_json(next_path))


def write_prediction_data(game: str, rows: list[dict[str, Any]]) -> Path:
    output_path = PROJECT_ROOT / "data" / "predict" / f"{game}_predict_data.json"
    write_json(output_path, rows)
    return output_path


def show_summary(path: Path, history: HistoryBundle, next_chart: dict[str, Any]) -> None:
    first_period = history.rows[0].get("period") if history.rows else "empty"
    last_period = history.rows[-1].get("period") if history.rows else "empty"
    file_size = path.stat().st_size / KB_SIZE
    print(f"full lite rows: {history.lite_count}")
    print(f"interim rows: {history.interim_count}")
    print(f"merged history rows: {len(history.rows)}")
    print(f"history period range: {first_period} -> {last_period}")
    print(f"prediction target: {next_chart.get('period')} {next_chart.get('date')}")
    print(f"output: {path}")
    print(f"output size: {file_size:.2f} KB")


def merge_charts_for_prediction(game: str, history_limit: int | None = None) -> bool:
    print(f"\n{'=' * BAR_WIDTH}")
    print(f"merge chart data: {game}")
    print(f"{'=' * BAR_WIDTH}\n")
    history = load_history(game, history_limit)
    next_chart = load_next_chart(game)
    output_path = write_prediction_data(game, history.rows + [next_chart])
    show_summary(output_path, history, next_chart)
    print(f"\n{'=' * BAR_WIDTH}")
    print("merge complete")
    print(f"{'=' * BAR_WIDTH}\n")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge chart data for AI prediction.")
    parser.add_argument("game", choices=VALID_GAMES, help="lottery game")
    parser.add_argument("--limit", type=int, default=None, help="keep latest N historical rows")
    return parser


def main() -> int:
    configure_stdio()
    args = build_parser().parse_args()
    return 0 if merge_charts_for_prediction(args.game, args.limit) else 1


if __name__ == "__main__":
    raise SystemExit(main())
