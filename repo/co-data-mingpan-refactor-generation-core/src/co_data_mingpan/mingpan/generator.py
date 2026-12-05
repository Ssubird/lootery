"""Minimal iztro bridge integration."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class MingpanGenerator:
    iztro_root: Path

    def generate(
        self,
        date_str: str,
        *,
        time_index: int,
        gender: str,
        calendar: str,
        language: str,
        astro_type: str,
    ) -> Mapping[str, Any]:
        bridge = self.iztro_root / "tools" / "iztro_bridge.js"
        lib_dir = self.iztro_root / "lib"
        if not bridge.exists():
            raise FileNotFoundError(f"iztro bridge not found: {bridge}")
        if not lib_dir.exists():
            raise FileNotFoundError(f"iztro lib not found: {lib_dir}")
        option = {
            "type": calendar,
            "dateStr": date_str,
            "timeIndex": int(time_index),
            "gender": gender,
            "isLeapMonth": False,
            "fixLeap": True,
            "language": language,
            "astroType": astro_type,
        }
        return run_bridge(bridge, option)


def run_bridge(bridge: Path, option: Mapping[str, Any]) -> Mapping[str, Any]:
    cmd = ["node", str(bridge), json.dumps(option, ensure_ascii=False)]
    cp = subprocess.run(cmd, capture_output=True, text=False, check=False)
    if cp.returncode != 0:
        message = (cp.stderr or cp.stdout or b"").decode("utf-8", errors="ignore")
        raise RuntimeError(f"iztro bridge failed with code {cp.returncode}: {message.strip()}")
    text = (cp.stdout or b"").decode("utf-8", errors="strict").strip()
    if not text:
        raise RuntimeError("iztro bridge returned empty output")
    return json.loads(text)


def normalize_date(value: Any) -> str:
    raw = str(value or "").strip()
    match = re.search(r"(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})", raw)
    if not match:
        raise ValueError(f"cannot normalize date: {value}")
    year, month, day = match.groups()
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
