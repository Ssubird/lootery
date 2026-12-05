#!/usr/bin/env python3
"""Stage158: near-miss forensics for offset and neighbor rules."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STAGE155_RUN = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage158_near_miss_offset_forensics"
REPORT_PATH = STAGE_DIR / "near_miss_offset_forensics.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

RECENT_LIMIT = 8


@dataclass(frozen=True)
class TicketCase:
    period: str
    source: str
    variant: str
    copy_text: str
    exact_hits: int
    near1_only: int
    near2_only: int
    soft1_hits: int
    shift_minus_hits: int
    shift_plus_hits: int
    best_shift_hits: int


def load_stage155_module() -> Any:
    spec = importlib.util.spec_from_file_location("stage155_offset_avg_dual_main", STAGE155_RUN)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {STAGE155_RUN}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_cases(stage155: Any) -> list[dict[str, Any]]:
    actuals = stage155.load_actuals()
    reports = stage155.load_reports(actuals)
    rows = []
    for report in reports:
        period = report["period"]
        variants = [item for item in stage155.period_variants(report, actuals) if item.variant == "base"]
        actual = set(actuals[period]["numbers"])
        rows.append({"period": period, "variants": variants, "actual": actual})
    return rows


def shift_number(number: int, delta: int) -> int:
    return ((number - 1 + delta) % 80) + 1


def ticket_case(period: str, item: Any, actual: set[int]) -> TicketCase:
    exact = set(item.numbers) & actual
    near1 = {
        number
        for number in item.numbers
        if number not in exact and (shift_number(number, -1) in actual or shift_number(number, 1) in actual)
    }
    near2 = {
        number
        for number in item.numbers
        if number not in exact
        and number not in near1
        and (shift_number(number, -2) in actual or shift_number(number, 2) in actual)
    }
    minus_hits = len({shift_number(number, -1) for number in item.numbers} & actual)
    plus_hits = len({shift_number(number, 1) for number in item.numbers} & actual)
    return TicketCase(
        period=period,
        source=item.source,
        variant=item.variant,
        copy_text=fmt(item.numbers),
        exact_hits=len(exact),
        near1_only=len(near1),
        near2_only=len(near2),
        soft1_hits=len(exact) + len(near1),
        shift_minus_hits=minus_hits,
        shift_plus_hits=plus_hits,
        best_shift_hits=max(minus_hits, plus_hits),
    )


def fmt(numbers: Any) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def summarize(rows: list[TicketCase]) -> dict[str, Any]:
    by_source: dict[str, list[TicketCase]] = defaultdict(list)
    for row in rows:
        by_source[row.source].append(row)
    return {
        source: {
            "periods": len(items),
            "avg_exact": round(statistics.mean(item.exact_hits for item in items), 4),
            "avg_soft1": round(statistics.mean(item.soft1_hits for item in items), 4),
            "avg_best_shift": round(statistics.mean(item.best_shift_hits for item in items), 4),
            "best_shift_ge3": sum(item.best_shift_hits >= 3 for item in items),
            "near1_ge2": sum(item.near1_only >= 2 for item in items),
        }
        for source, items in sorted(by_source.items())
    }


def latest_rows(rows: list[TicketCase], latest_period: str) -> list[dict[str, Any]]:
    latest = [row for row in rows if row.period == latest_period]
    return [row.__dict__ for row in sorted(latest, key=lambda item: (-item.best_shift_hits, -item.soft1_hits, item.source))]


def period_summary(rows: list[TicketCase]) -> list[dict[str, Any]]:
    by_period: dict[str, list[TicketCase]] = defaultdict(list)
    for row in rows:
        by_period[row.period].append(row)
    out = []
    for period, items in sorted(by_period.items()):
        out.append(
            {
                "period": period,
                "max_exact": max(item.exact_hits for item in items),
                "max_soft1": max(item.soft1_hits for item in items),
                "max_best_shift": max(item.best_shift_hits for item in items),
                "best_shift_source": max(items, key=lambda item: item.best_shift_hits).source,
            }
        )
    return out


def build_payload(stage155: Any) -> dict[str, Any]:
    cases = build_cases(stage155)
    rows = [ticket_case(case["period"], item, case["actual"]) for case in cases for item in case["variants"]]
    periods = [case["period"] for case in cases]
    return {
        "stage": "stage158_near_miss_offset_forensics",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {"periods": periods, "count": len(periods), "latest": periods[-1]},
        "source_summary": summarize(rows),
        "period_summary": period_summary(rows),
        "latest_rows": latest_rows(rows, periods[-1]),
    }


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage158 Near Miss Offset Forensics",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {payload['scope']['count']}, latest={payload['scope']['latest']}",
        "",
        "## Source Summary",
        "",
        "| source | exact avg | soft±1 avg | best shift avg | best shift ge3 | near1 ge2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for source, row in payload["source_summary"].items():
        lines.append(
            f"| {source} | {row['avg_exact']:.4f} | {row['avg_soft1']:.4f} | "
            f"{row['avg_best_shift']:.4f} | {row['best_shift_ge3']} | {row['near1_ge2']} |"
        )
    lines.extend(["", "## Recent Period Soft-Hit Summary", "", "| period | exact | soft±1 | best shift | best shift source |", "|---|---:|---:|---:|---|"])
    for row in payload["period_summary"][-RECENT_LIMIT:]:
        lines.append(
            f"| {row['period']} | {row['max_exact']} | {row['max_soft1']} | "
            f"{row['max_best_shift']} | {row['best_shift_source']} |"
        )
    lines.extend(["", "## Latest Base-Ticket Near Miss", "", "| source | ticket | exact | near±1 only | soft±1 | shift-1 | shift+1 |", "|---|---|---:|---:|---:|---:|---:|"])
    for row in payload["latest_rows"]:
        lines.append(
            f"| {row['source']} | {row['copy_text']} | {row['exact_hits']} | {row['near1_only']} | "
            f"{row['soft1_hits']} | {row['shift_minus_hits']} | {row['shift_plus_hits']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    stage155 = load_stage155_module()
    payload = build_payload(stage155)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
