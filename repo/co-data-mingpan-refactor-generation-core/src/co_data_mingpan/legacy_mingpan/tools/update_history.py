#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
更新彩票开奖历史 JSON：支持增量合并。
"""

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
from typing import Any, Dict, List

import pandas as pd

try:
    from iztro.meihuayishu.downloaders import DataUpdater
except Exception:  # pragma: no cover
    DataUpdater = None  # type: ignore

from tools._cli_common import log_progress, setup_logging


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _normalize_keno_numbers(value: Any) -> List[int]:
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return [int(v) for v in value[0]]
        return [int(v) for v in value]
    return []


def _normalize_record_date(value: Any) -> str | None:
    if value in (None, ""):
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if isinstance(parsed, pd.Timestamp):
        return parsed.strftime("%Y-%m-%d")
    return None


def _normalize_record_numbers(value: Any) -> List[int] | None:
    if not isinstance(value, list):
        return None
    if value and isinstance(value[0], list):
        return [int(v) for v in value[0]]
    return [int(v) for v in value]


def _record_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    identity: Dict[str, Any] = {}
    for key in ("timestamp", "date", "draw_date"):
        date_str = _normalize_record_date(record.get(key))
        if date_str:
            identity["date"] = date_str
            break
    numbers = _normalize_record_numbers(record.get("numbers"))
    if numbers is not None:
        identity["numbers"] = numbers
    special = record.get("special")
    if special is not None:
        identity["special"] = int(special)
    zodiac = record.get("zodiac")
    if zodiac not in (None, ""):
        identity["zodiac"] = str(zodiac)
    return identity


def _assert_period_consistency(period: str, current: Dict[str, Any], incoming: Dict[str, Any]) -> None:
    current_identity = _record_identity(current)
    incoming_identity = _record_identity(incoming)
    mismatched = [
        key
        for key in ("date", "numbers", "special", "zodiac")
        if current_identity.get(key) is not None
        and incoming_identity.get(key) is not None
        and current_identity[key] != incoming_identity[key]
    ]
    if not mismatched:
        return
    current_text = json.dumps(current_identity, ensure_ascii=False, sort_keys=True)
    incoming_text = json.dumps(incoming_identity, ensure_ascii=False, sort_keys=True)
    fields_text = ", ".join(mismatched)
    raise ValueError(
        f"检测到期号 {period} 的历史记录发生冲突（字段: {fields_text}），拒绝静默覆盖。"
        f" 旧记录={current_text} 新记录={incoming_text}"
    )


def _sort_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    try:
        records.sort(key=lambda x: int(x["period"]), reverse=True)
    except ValueError:
        records.sort(key=lambda x: x["period"], reverse=True)
    return records


def _upsert_record(merged: Dict[str, Dict[str, Any]], record: Dict[str, Any]) -> None:
    period = str(record.get("period") or "").strip()
    if not period:
        return
    current = merged.get(period)
    if current is not None:
        _assert_period_consistency(period, current, record)
    merged[period] = record


def _records_from_dataframe(game: str, df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        period = str(row.get("draw_no") or "").strip()
        if not period:
            continue
        ts = row.get("draw_date")
        timestamp = None
        if isinstance(ts, pd.Timestamp):
            timestamp = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        elif isinstance(ts, str):
            timestamp = pd.to_datetime(ts, errors="coerce")
            if isinstance(timestamp, pd.Timestamp):
                timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp
        ts_str = timestamp.isoformat() if isinstance(timestamp, pd.Timestamp) else (str(ts) if ts else None)

        if game == "keno8":
            numbers = _normalize_keno_numbers(row.get("numbers"))
            payload = {"period": period, "timestamp": ts_str, "numbers": numbers}
        elif game == "ssq":
            red = row.get("red_numbers") or []
            blue = row.get("blue_number")
            payload = {
                "period": period,
                "timestamp": ts_str,
                "numbers": [int(v) for v in red],
            }
            if pd.notna(blue):
                payload["special"] = int(blue)
        elif game == "7lc":
            # 七乐彩：7个基本号 + 1个特别号
            numbers = row.get("numbers") or []
            special = row.get("special")
            payload = {
                "period": period,
                "timestamp": ts_str,
                "numbers": [int(v) for v in numbers],
            }
            if pd.notna(special):
                payload["special"] = int(special)
        elif game == "3d":
            # 福彩3D：3个号码
            numbers = row.get("numbers") or []
            payload = {
                "period": period,
                "timestamp": ts_str,
                "numbers": [int(v) for v in numbers],
            }
        elif game == "sh15x5":
            # 上海15选5：5个号码
            numbers = row.get("numbers") or []
            payload = {
                "period": period,
                "timestamp": ts_str,
                "numbers": [int(v) for v in numbers],
            }
        elif game == "df61":
            # 东方6+1：6个数字 + 1个生肖
            numbers = row.get("numbers") or []
            zodiac = row.get("zodiac")
            payload = {
                "period": period,
                "timestamp": ts_str,
                "numbers": [int(v) for v in numbers],
            }
            if zodiac:
                payload["zodiac"] = str(zodiac)
        elif game == "ttx4":
            # 天天选四：4个数字
            numbers = row.get("numbers") or []
            payload = {
                "period": period,
                "timestamp": ts_str,
                "numbers": [int(v) for v in numbers],
            }
        else:
            raise ValueError(f"未知彩票类型：{game}")
        records.append(payload)
    return _sort_records(records)


def _merge_records(existing: List[Dict[str, Any]], newest: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for rec in existing:
        _upsert_record(merged, rec)
    for rec in newest:
        _upsert_record(merged, rec)
    return _sort_records(list(merged.values()))


def update_history(game: str, output_path: Path, force: bool, max_count: int | None) -> None:
    if DataUpdater is None:
        raise RuntimeError(
            "导入 DataUpdater 失败，请先执行: pip install requests pandas numpy，然后再运行本命令。"
            "若依旧失败，请手动运行 iztro/meihuayishu/downloaders.py 验证环境。"
        )

    updater = DataUpdater()
    log_progress(f"开始下载 {game} 历史数据…")
    df = updater.update_game(game, force_update=force)
    if df.empty:
        raise RuntimeError(f"{game} 数据下载/解析失败，未获得任何记录。")
    log_progress(f"下载完成，获得 {len(df)} 条记录")

    newest_records = _records_from_dataframe(game, df)
    log_progress(f"转换为标准化记录，共 {len(newest_records)} 条")

    existing_records: List[Dict[str, Any]] = []
    if output_path.exists() and not force:
        try:
            existing_records = json.loads(output_path.read_text(encoding="utf-8"))
            if not isinstance(existing_records, list):
                existing_records = []
            log_progress(f"读取现有历史记录 {len(existing_records)} 条")
        except Exception:
            existing_records = []

    combined_records = _merge_records(existing_records, newest_records)
    log_progress(f"合并后共 {len(combined_records)} 条记录")

    if max_count and max_count > 0:
        combined_records = combined_records[:max_count]
        log_progress(f"裁剪为最近 {max_count} 条记录")

    _ensure_dir(output_path.parent)
    output_path.write_text(json.dumps(combined_records, ensure_ascii=False, indent=2), encoding="utf-8")
    log_progress(f"{game} 历史记录已更新 -> {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="更新彩票开奖历史 JSON（支持增量）")
    parser.add_argument("--game", choices=["keno8", "ssq", "7lc", "3d", "sh15x5", "df61", "ttx4"], required=True, help="彩种类型 (keno8: 快乐8, ssq: 双色球, 7lc: 七乐彩, 3d: 福彩3D, sh15x5: 上海15选5, df61: 东方6+1, ttx4: 天天选四)")
    parser.add_argument("--output", type=Path, help="输出 JSON 路径，默认 dataset/raw/<game>_history.json")
    parser.add_argument("--force", action="store_true", help="强制重新下载并覆盖")
    parser.add_argument("--max-count", type=int, help="仅保留最近 N 期")
    parser.add_argument("--log-file", type=Path, help="日志文件（可选）")
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(args.log_file)

    output_path = args.output or (Path("data/raw") / f"{args.game}_history.json")
    update_history(args.game, output_path.resolve(), force=args.force, max_count=args.max_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
