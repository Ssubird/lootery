#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE = REPO_ROOT / "tools" / "iztro_bridge.js"
LIB_DIR = REPO_ROOT / "lib"


def _run_node_bridge(option: Dict[str, Any]) -> Dict[str, Any]:
    if not BRIDGE.exists():
        raise FileNotFoundError(f"Node bridge not found: {BRIDGE}")

    arg = json.dumps(option, ensure_ascii=False)
    # Use Node to execute the bridge with a single JSON argument.
    cmd = ["node", str(BRIDGE), arg]
    # Capture as bytes to avoid Windows console encoding issues; decode as UTF-8.
    cp = subprocess.run(cmd, capture_output=True, text=False)
    if cp.returncode != 0:
        err = (cp.stderr or b"").decode("utf-8", errors="ignore").strip() or (
            (cp.stdout or b"").decode("utf-8", errors="ignore").strip()
        )
        raise RuntimeError(f"iztro bridge error (code {cp.returncode}): {err}")
    out = (cp.stdout or b"").decode("utf-8", errors="strict").strip()
    if not out:
        raise RuntimeError("iztro bridge returned empty output")
    try:
        return json.loads(out)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"invalid JSON from bridge: {e}\nraw: {out[:500]}")


def _ensure_lib() -> None:
    """Ensure iztro has been compiled to lib/.
    Attempts to run `npx tsc` if lib/ is missing.
    """
    if LIB_DIR.exists() and any(LIB_DIR.iterdir()):
        return
    # Try to build with npx tsc
    try:
        subprocess.run(["npx", "tsc"], cwd=str(REPO_ROOT), check=True)
    except Exception as e:
        raise RuntimeError(
            f"iztro lib/ is missing and automatic build failed: {e}. "
            f"Please run `npm install --ignore-scripts` then `npx tsc` in {REPO_ROOT}."
        )


def get_mingpan(
    date_str: str,
    *,
    time_index: int = 11,
    gender: str = "male",
    calendar: str = "solar",
    is_leap: bool = False,
    fix_leap: bool = True,
    language: str = "zh-CN",
    astro_type: str = "heaven",
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a Zi Wei Dou Shu chart via iztro.

    - date_str: 'YYYY-MM-DD' (solar or lunar per calendar)
    - time_index: 0..12 per iztro CHINESE_TIME (default 11 = 21:00~23:00)
    - gender: 'male' | 'female'
    - calendar: 'solar' | 'lunar'
    - is_leap: only for lunar date when month is leap
    - fix_leap: adjust lunar leap-month handling
    - language: e.g., 'zh-CN'
    - astro_type: 'heaven' | 'earth' | 'human'
    - config: optional iztro global config overrides
    """
    option: Dict[str, Any] = {
        "type": calendar,
        "dateStr": date_str,
        "timeIndex": int(time_index),
        "gender": gender,
        "isLeapMonth": bool(is_leap),
        "fixLeap": bool(fix_leap),
        "language": language,
        "astroType": astro_type,
    }
    if config:
        option["config"] = config
    _ensure_lib()
    return _run_node_bridge(option)


def _normalize_date(date_value: Any) -> Optional[str]:
    """Try to normalize input to 'YYYY-MM-DD'. Returns None if not possible."""
    if date_value is None:
        return None
    s = str(date_value).strip()
    # Common patterns: 'YYYY-MM-DD', 'YYYY/MM/DD', 'YYYY.MM.DD', 'YYYY-MM-DD HH:mm:ss'
    m = re.search(r"(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})", s)
    if not m:
        return None
    y, mo, d = m.groups()
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"


def batch_from_history(
    history_path: Path,
    *,
    timestamp_field: str = "timestamp",
    time_index: int = 11,
    gender: str = "male",
    calendar: str = "solar",
    is_leap: bool = False,
    fix_leap: bool = True,
    language: str = "zh-CN",
    astro_type: str = "heaven",
    config: Optional[Dict[str, Any]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    data = json.loads(Path(history_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("history JSON must be an array of records")

    results: List[Dict[str, Any]] = []
    for idx, rec in enumerate(data):
        if limit is not None and idx >= limit:
            break
        date_str = _normalize_date(rec.get(timestamp_field))
        if not date_str:
            # Skip records without recognizable date
            continue
        chart = get_mingpan(
            date_str,
            time_index=time_index,
            gender=gender,
            calendar=calendar,
            is_leap=is_leap,
            fix_leap=fix_leap,
            language=language,
            astro_type=astro_type,
            config=config,
        )
        results.append(
            {
                "period": rec.get("period"),
                "source": rec,
                "option": {
                    "dateStr": date_str,
                    "timeIndex": time_index,
                    "gender": gender,
                    "calendar": calendar,
                    "language": language,
                    "astroType": astro_type,
                },
                "astrolabe": chart.get("astrolabe"),
                "horoscope": chart.get("horoscope"),
            }
        )
    return results


def main(argv: Optional[Iterable[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Generate Zi Wei Dou Shu charts via iztro.")
    # Single chart
    p.add_argument("--date", help="Date string, e.g., 2024-10-09")
    p.add_argument("--calendar", choices=["solar", "lunar"], default="solar")
    p.add_argument("--time-index", type=int, default=11, help="0..12 (default 11 => 21:00~23:00)")
    p.add_argument("--gender", choices=["male", "female"], default="male")
    p.add_argument("--language", default="zh-CN")
    p.add_argument("--astro-type", choices=["heaven", "earth", "human"], default="heaven")
    p.add_argument("--is-leap", action="store_true", help="Set if the lunar month is leap (calendar=lunar)")
    p.add_argument("--no-fix-leap", action="store_true", help="Disable leap-month adjustment")
    p.add_argument("--config-json", help="iztro config JSON string (optional)")

    # Batch
    p.add_argument("--history-path", type=Path, help="Path to history JSON array")
    p.add_argument("--timestamp-field", default="timestamp")
    p.add_argument("--limit", type=int, help="Limit records for batch run")
    p.add_argument("--output", type=Path, help="Write result JSON to this file")

    args = p.parse_args(argv)

    fix_leap = not args.no_fix_leap
    config = None
    if args.config_json:
        config = json.loads(args.config_json)

    if args.history_path:
        res = batch_from_history(
            args.history_path,
            timestamp_field=args.timestamp_field,
            time_index=args.time_index,
            gender=args.gender,
            calendar=args.calendar,
            is_leap=args.is_leap,
            fix_leap=fix_leap,
            language=args.language,
            astro_type=args.astro_type,
            config=config,
            limit=args.limit,
        )
        text = json.dumps(res, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"Wrote {len(res)} charts -> {args.output}")
        else:
            print(text)
        return 0

    if not args.date:
        p.error("--date is required when not using --history-path")

    chart = get_mingpan(
        args.date,
        time_index=args.time_index,
        gender=args.gender,
        calendar=args.calendar,
        is_leap=args.is_leap,
        fix_leap=fix_leap,
        language=args.language,
        astro_type=args.astro_type,
        config=config,
    )
    text = json.dumps(chart, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote chart -> {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
