"""Generalized multi-lottery history downloader + parser.

Spec-driven version of co_data_mingpan.data.history_update (which is kl8-only).
Parses the 17500.cn ascending .txt feed for any lottery in specs.SPECS,
validating zone ranges and merging idempotently into a JSON store.

Record shape (per period):
  {"period": str, "timestamp": iso, "main": [..], "special": int|None}

诚实约束: 这只是数据 IO，不含任何预测逻辑。失败显式抛错（no silent fallback）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

import pandas as pd

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.multi_lottery.specs import LotterySpec, get_spec

REQUEST_TIMEOUT_SECONDS = 30
USER_AGENT = "co-data-mingpan/0.1"
PERIOD_INDEX = 0
DATE_INDEX = 1


@dataclass(frozen=True)
class HistoryUpdateSummary:
    lottery: str
    output_path: Path
    downloaded_count: int
    existing_count: int
    merged_count: int
    latest_period: str


def update_history(
    lottery: str,
    *,
    output_path: Path,
    force: bool = False,
    max_count: int | None = None,
    text_override: str | None = None,
) -> HistoryUpdateSummary:
    """Download (or use text_override), parse, merge, and persist history."""
    spec = get_spec(lottery)
    raw = text_override if text_override is not None else download_text(spec.source_url)
    downloaded = parse_text(spec, raw)
    existing = [] if force or not output_path.exists() else load_existing(output_path)
    merged = merge_records(existing, downloaded)
    if max_count and max_count > 0:
        merged = merged[:max_count]
    write_json(output_path, merged)
    return HistoryUpdateSummary(
        lottery=spec.key,
        output_path=output_path,
        downloaded_count=len(downloaded),
        existing_count=len(existing),
        merged_count=len(merged),
        latest_period=str(merged[0]["period"]) if merged else "",
    )


def download_text(source_url: str) -> str:
    try:
        return _fetch(source_url)
    except ConnectionError as exc:
        if source_url.startswith("https://"):
            try:
                return _fetch("http://" + source_url[len("https://"):])
            except ConnectionError:
                pass
        raise exc


def _fetch(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            encoding = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(encoding)
    except HTTPError:
        raise
    except URLError as exc:
        raise ConnectionError(f"failed to download {url}: {exc.reason}") from exc


def parse_text(spec: LotterySpec, text: str) -> list[dict[str, Any]]:
    records = [rec for line in text.splitlines() if (rec := parse_line(spec, line))]
    if not records:
        raise ValueError(f"{spec.key}: downloaded history contains no valid rows")
    return sort_records(records)


def parse_line(spec: LotterySpec, line: str) -> dict[str, Any] | None:
    parts = line.strip().split()
    needed_cols = [spec.parse_main_slice[1], (spec.parse_special_index or 0) + 1]
    if spec.parse_back_slice is not None:
        needed_cols.append(spec.parse_back_slice[1])
    if len(parts) < max(needed_cols):
        return None
    period = parts[PERIOD_INDEX].strip()
    if not period or not period.isdigit():
        return None
    timestamp = _parse_timestamp(spec, period, parts[DATE_INDEX])
    main = [int(parts[i]) for i in range(*spec.parse_main_slice)]
    special = int(parts[spec.parse_special_index]) if spec.parse_special_index is not None else None
    back = [int(parts[i]) for i in range(*spec.parse_back_slice)] if spec.parse_back_slice is not None else None
    validate_record(spec, period, main, special, back)
    record: dict[str, Any] = {"period": period, "timestamp": timestamp, "main": main, "special": special}
    if back is not None:
        record["back"] = back
    return record


def _parse_timestamp(spec: LotterySpec, period: str, raw: str) -> str:
    date = pd.to_datetime(raw, errors="coerce")
    if not isinstance(date, pd.Timestamp):
        raise ValueError(f"{spec.key} period {period}: invalid date {raw}")
    return date.tz_localize(timezone.utc).isoformat() if date.tzinfo is None else date.isoformat()


def validate_record(
    spec: LotterySpec, period: str, main: Sequence[int], special: int | None, back: Sequence[int] | None = None
) -> None:
    zone = spec.main_zone
    if len(main) != zone.pick:
        raise ValueError(f"{spec.key} period {period}: expected {zone.pick} main, got {len(main)}")
    _check_range(spec, period, "main", main, zone.low, zone.high)
    # set-lotteries forbid duplicates in the main draw; positional (3d/pl5) allows them
    if not spec.positional and len(set(main)) != len(main):
        raise ValueError(f"{spec.key} period {period}: duplicate main numbers {main}")
    if special is not None and spec.special_zone is not None:
        sz = spec.special_zone
        _check_range(spec, period, "special", [special], sz.low, sz.high)
    if back is not None and spec.special_zone is not None:
        bz = spec.special_zone
        if len(back) != bz.pick:
            raise ValueError(f"{spec.key} period {period}: expected {bz.pick} back, got {len(back)}")
        _check_range(spec, period, "back", back, bz.low, bz.high)
        if len(set(back)) != len(back):
            raise ValueError(f"{spec.key} period {period}: duplicate back numbers {back}")


def _check_range(spec: LotterySpec, period: str, label: str, nums: Sequence[int], low: int, high: int) -> None:
    bad = [n for n in nums if n < low or n > high]
    if bad:
        raise ValueError(f"{spec.key} period {period}: {label} out of [{low},{high}]: {bad}")


def load_existing(path: Path) -> list[dict[str, Any]]:
    rows = read_json(path)
    if not isinstance(rows, list):
        raise TypeError(f"history must be a list: {path}")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def merge_records(existing: Sequence[Mapping[str, Any]], downloaded: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for row in [*existing, *downloaded]:
        period = str(row.get("period") or "")
        if not period:
            continue
        nxt = dict(row)
        if period in merged:
            _assert_same(period, merged[period], nxt)
        merged[period] = nxt
    return sort_records(list(merged.values()))


def _assert_same(period: str, current: Mapping[str, Any], incoming: Mapping[str, Any]) -> None:
    for key in ("main", "special", "back"):
        cur, inc = current.get(key), incoming.get(key)
        if cur is not None and inc is not None and cur != inc:
            raise ValueError(f"history conflict at period {period}: field={key}")


def sort_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return sorted([dict(r) for r in rows], key=lambda r: int(str(r["period"])), reverse=True)
