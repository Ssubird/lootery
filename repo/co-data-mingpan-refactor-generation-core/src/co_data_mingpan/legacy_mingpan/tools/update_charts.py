#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据历史开奖增量生成命盘 JSON。"""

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
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from iztro.tools.gen_mingpan import get_mingpan  # type: ignore

from tools._cli_common import log_progress, setup_logging


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} 内容不是 JSON 数组")
    return data


def _history_to_issue_map(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    for row in records:
        period = str(row.get("period") or "").strip()
        if period:
            mapping[period] = row
    return mapping


def _existing_periods(charts: List[Dict[str, Any]]) -> set[str]:
    return {str(item.get("period")) for item in charts if item.get("period")}


def _normalize_date(value: Any) -> Optional[str]:
    from iztro.tools.gen_mingpan import _normalize_date as inner  # type: ignore
    return inner(value)


def _build_option(record: Dict[str, Any], args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    date_str = None
    for key in ("timestamp", "date", "draw_date"):
        if key in record:
            date_str = _normalize_date(record.get(key))
            if date_str:
                break
    if not date_str:
        return None
    return {
        "date": date_str,
        "time_index": args.time_index,
        "gender": args.gender,
        "calendar": args.calendar,
        "is_leap": args.is_leap,
        "fix_leap": not args.no_fix_leap,
        "language": args.language,
        "astro_type": args.astro_type,
        "config": None,
    }


def update_charts(args: argparse.Namespace) -> None:
    history_path = args.history.resolve()
    charts_path = args.charts.resolve()

    if not history_path.exists():
        raise SystemExit(f"历史开奖文件不存在：{history_path}")

    history_records = _load_json_list(history_path)
    history_map = _history_to_issue_map(history_records)

    charts_records = _load_json_list(charts_path)
    existing = _existing_periods(charts_records)

    missing_periods = [p for p in history_map.keys() if p not in existing]
    missing_periods.sort()

    if args.limit:
        missing_periods = missing_periods[: args.limit]

    if not missing_periods:
        log_progress("命盘文件已包含全部期号，无需更新")
        return

    log_progress(f"检测到 {len(missing_periods)} 个缺失期号，将逐一生成")

    new_entries: List[Dict[str, Any]] = []
    for idx, period in enumerate(missing_periods, start=1):
        record = history_map[period]
        option = _build_option(record, args)
        if option is None:
            log_progress(f"跳过期号 {period}（缺少日期信息）")
            continue
        chart = get_mingpan(
            option["date"],
            time_index=option["time_index"],
            gender=option["gender"],
            calendar=option["calendar"],
            is_leap=option["is_leap"],
            fix_leap=option["fix_leap"],
            language=option["language"],
            astro_type=option["astro_type"],
            config=option["config"],
        )
        payload = {
            "period": period,
            "source": record,
            "option": {
                "dateStr": option["date"],
                "timeIndex": option["time_index"],
                "gender": option["gender"],
                "calendar": option["calendar"],
                "language": option["language"],
                "astroType": option["astro_type"],
            },
            "astrolabe": chart.get("astrolabe"),
            "horoscope": chart.get("horoscope"),
        }
        new_entries.append(payload)
        if idx % 20 == 0 or idx == len(missing_periods):
            log_progress(f"命盘生成进度：{idx}/{len(missing_periods)}")

    if not new_entries:
        log_progress("没有可追加的命盘记录")
        return

    combined = charts_records + new_entries
    combined.sort(key=lambda item: str(item.get("period")))

    _ensure_dir(charts_path.parent)
    charts_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    log_progress(f"已更新命盘文件：{charts_path}，新增 {len(new_entries)} 条")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="增量生成命盘 JSON")
    parser.add_argument("--history", type=Path, required=True, help="开奖历史 JSON")
    parser.add_argument("--charts", type=Path, required=True, help="命盘 JSON 输出路径")
    parser.add_argument("--time-index", type=int, default=11, help="0..12，默认 11 (亥时)")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--calendar", choices=["solar", "lunar"], default="solar")
    parser.add_argument("--is-leap", action="store_true", help="农历闰月")
    parser.add_argument("--no-fix-leap", action="store_true", help="不校正闰月")
    parser.add_argument("--language", default="zh-CN")
    parser.add_argument("--astro-type", choices=["heaven", "earth", "human"], default="heaven")
    parser.add_argument("--limit", type=int, help="最多生成多少条，用于调试")
    parser.add_argument("--log-file", type=Path, help="日志文件（可选）")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(args.log_file)
    update_charts(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
