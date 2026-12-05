#!/usr/bin/env python3
"""Stage165: audit neighbor-chase misses and add a post-miss recovery gate."""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STAGE_DIR = ROOT / "experiments" / "stage165_neighbor_chase_recovery_gate"
STAGE162_REPORT = ROOT / "experiments" / "stage162_repeat_offset_dual_channel" / "repeat_offset_dual_channel.json"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
REPORT_PATH = STAGE_DIR / "neighbor_chase_recovery_gate.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

USER_TICKETS = {
    "2026157_user_16": (15, 29, 69, 52, 20, 54),
    "2026158_user_17": (16, 6, 40, 63, 10, 47),
}
RECENT_LIMIT = 8
FIELD_MIN = 1
FIELD_MAX = 80
MISS_HIT_LIMIT = 1


@dataclass(frozen=True)
class StrategyChoice:
    name: str
    selector: Callable[[str, str, dict[str, dict[str, Any]]], str]


def load_stage162() -> dict[str, Any]:
    if not STAGE162_REPORT.exists():
        raise FileNotFoundError(STAGE162_REPORT)
    return json.loads(STAGE162_REPORT.read_text(encoding="utf-8"))


def load_actuals() -> dict[str, set[int]]:
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return {str(row["period"]): {int(number) for number in row["numbers"]} for row in rows}


def strategies_by_period(stage162: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name, payload in (stage162.get("strategies") or {}).items():
        for row in payload.get("rows") or []:
            out.setdefault(str(row["period"]), {})[name] = row
    return out


def strategy_defs() -> list[StrategyChoice]:
    return [
        StrategyChoice("always_repeat_offset", lambda prev, period, rows: "repeat_offset_dual"),
        StrategyChoice("always_avg_base", lambda prev, period, rows: "avg_base_top2"),
        StrategyChoice("post_miss_avg_gate", post_miss_avg_gate),
        StrategyChoice("post_miss_overlap_gate", post_miss_overlap_gate),
    ]


def post_miss_avg_gate(previous: str, period: str, rows: dict[str, dict[str, Any]]) -> str:
    del period
    return "avg_base_top2" if rows[previous]["repeat_offset_dual"]["max_hits"] <= MISS_HIT_LIMIT else "repeat_offset_dual"


def post_miss_overlap_gate(previous: str, period: str, rows: dict[str, dict[str, Any]]) -> str:
    del period
    return "overlap_top2" if rows[previous]["repeat_offset_dual"]["max_hits"] <= MISS_HIT_LIMIT else "repeat_offset_dual"


def evaluate_choice(choice: StrategyChoice, periods: list[str], rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eval_rows = []
    for index, period in enumerate(periods):
        if index == 0:
            continue
        previous = periods[index - 1]
        selected = choice.selector(previous, period, rows)
        row = rows[period][selected]
        eval_rows.append({"period": period, "selected": selected, "max_hits": row["max_hits"], "tickets": row["tickets"]})
    return {"name": choice.name, "summary": summarize(eval_rows), "rows": eval_rows}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [int(row["max_hits"]) for row in rows]
    return {
        "periods": len(values),
        "avg_max_hits": round(statistics.mean(values), 4) if values else 0.0,
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "exact": {str(value): values.count(value) for value in range(6)},
    }


def user_ticket_audit(actuals: dict[str, set[int]]) -> list[dict[str, Any]]:
    rows = []
    for label, ticket in USER_TICKETS.items():
        period = label.split("_", 1)[0]
        actual = actuals[period]
        rows.append({"label": label, "period": period, "ticket": fmt(ticket), **audit_ticket(ticket, actual)})
    return rows


def audit_ticket(ticket: tuple[int, ...], actual: set[int]) -> dict[str, Any]:
    nearest_rows = [nearest_row(number, actual) for number in ticket]
    return {
        "exact_hits": sum(row["distance"] == 0 for row in nearest_rows),
        "soft1_hits": sum(row["distance"] <= 1 for row in nearest_rows),
        "soft2_hits": sum(row["distance"] <= 2 for row in nearest_rows),
        "nearest": nearest_rows,
    }


def nearest_row(number: int, actual: set[int]) -> dict[str, Any]:
    nearest = min(actual, key=lambda value: ring_distance(number, value))
    return {"number": f"{number:02d}", "nearest": f"{nearest:02d}", "distance": ring_distance(number, nearest)}


def ring_distance(left: int, right: int) -> int:
    return min((left - right) % FIELD_MAX, (right - left) % FIELD_MAX)


def soft2_for_strategy_rows(rows: dict[str, dict[str, Any]], actuals: dict[str, set[int]]) -> list[dict[str, Any]]:
    out = []
    for period, strategy_rows in rows.items():
        row = strategy_rows["repeat_offset_dual"]
        tickets = []
        for ticket in row["tickets"]:
            numbers = tuple(int(number) for number in ticket["numbers"])
            audit = audit_ticket(numbers, actuals[period])
            tickets.append({"copy_text": fmt(numbers), "hits": ticket["hits"], "soft2_hits": audit["soft2_hits"]})
        out.append({"period": period, "max_hits": row["max_hits"], "max_soft2": max(ticket["soft2_hits"] for ticket in tickets), "tickets": tickets})
    return sorted(out, key=lambda item: item["period"])


def build_payload() -> dict[str, Any]:
    stage162 = load_stage162()
    actuals = load_actuals()
    rows = strategies_by_period(stage162)
    periods = sorted(rows)
    choices = [evaluate_choice(choice, periods, rows) for choice in strategy_defs()]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "periods": periods,
        "miss_hit_limit": MISS_HIT_LIMIT,
        "choices": choices,
        "user_ticket_audit": user_ticket_audit(actuals),
        "repeat_soft2_audit": soft2_for_strategy_rows(rows, actuals),
    }


def rank_choices(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(payload["choices"], key=lambda row: (-row["summary"]["avg_max_hits"], -row["summary"]["ge4"], row["name"]))


def ticket_text(row: dict[str, Any]) -> str:
    return " / ".join(f"{fmt(ticket['numbers'])}({ticket['hits']})" for ticket in row["tickets"])


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage165 Neighbor Chase Recovery Gate",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {payload['periods'][0]}..{payload['periods'][-1]}",
        f"- post_miss_rule: repeat_offset_dual previous max <= {payload['miss_hit_limit']} => avg_base_top2",
        "",
        "## Gate Ranking",
        "",
        "| choice | avg | ge3 | ge4 | latest tickets |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rank_choices(payload):
        summary = row["summary"]
        lines.append(
            f"| {row['name']} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | "
            f"{summary['ge4']} | {ticket_text(row['rows'][-1])} |"
        )
    lines.extend(["", "## User Ticket Audit", "", "| label | ticket | exact | soft±1 | soft±2 | nearest |", "|---|---|---:|---:|---:|---|"])
    for row in payload["user_ticket_audit"]:
        nearest = " ".join(f"{item['number']}->{item['nearest']}({item['distance']})" for item in row["nearest"])
        lines.append(f"| {row['label']} | {row['ticket']} | {row['exact_hits']} | {row['soft1_hits']} | {row['soft2_hits']} | {nearest} |")
    lines.extend(["", "## Recent Rows", "", "| period | post_miss_avg_gate | always_repeat | always_avg |", "|---|---|---|---|"])
    by_name = {row["name"]: row for row in payload["choices"]}
    gate = by_name["post_miss_avg_gate"]["rows"]
    repeat = by_name["always_repeat_offset"]["rows"]
    avg = by_name["always_avg_base"]["rows"]
    for gate_row, repeat_row, avg_row in list(zip(gate, repeat, avg))[-RECENT_LIMIT:]:
        lines.append(f"| {gate_row['period']} | {gate_row['selected']}: {ticket_text(gate_row)} | {ticket_text(repeat_row)} | {ticket_text(avg_row)} |")
    lines.extend(["", "## Repeat Soft2 Recent Audit", "", "| period | exact max | soft±2 max | tickets |", "|---|---:|---:|---|"])
    for row in payload["repeat_soft2_audit"][-RECENT_LIMIT:]:
        tickets = " / ".join(f"{ticket['copy_text']}({ticket['hits']};s2={ticket['soft2_hits']})" for ticket in row["tickets"])
        lines.append(f"| {row['period']} | {row['max_hits']} | {row['max_soft2']} | {tickets} |")
    return "\n".join(lines) + "\n"


def fmt(numbers: Any) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def main() -> int:
    payload = build_payload()
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
