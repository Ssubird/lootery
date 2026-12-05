"""Stage25: rows-only regret, drawdown, variance, and regime-aware selector.

This experiment intentionally consumes the Stage24 settled row cache. It does
not rebuild Stage22/Stage24 candidates. Missing files or schema drift are fatal
because the point of Stage25 is selector research, not silent recovery.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_STAGE24_REPORT = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_adaptive_policy_sweep_report.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v35_regret_drawdown_selector_20260517"
WINDOWS = (30, 60, 90, 120, 240)
KEY_POLICIES = ("front8_top5", "top3_fill2", "raw_top5")


@dataclass(frozen=True)
class Args:
    rows: Path
    stage24_report: Path
    output_dir: Path
    current_draw: str
    current_date: str


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"required Stage25 input does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def required_float(row: Mapping[str, Any], key: str) -> float:
    if key not in row:
        raise KeyError(f"Stage24 row is missing required numeric key {key!r}: {row}")
    return float(row[key])


def required_int(row: Mapping[str, Any], key: str) -> int:
    if key not in row:
        raise KeyError(f"Stage24 row is missing required integer key {key!r}: {row}")
    return int(row[key])


def required_str(row: Mapping[str, Any], key: str) -> str:
    if key not in row:
        raise KeyError(f"Stage24 row is missing required key {key!r}: {row}")
    return str(row[key])


def period_sort_key(period: str) -> tuple[int, str]:
    try:
        return (int(period), period)
    except ValueError:
        return (0, period)


def net_without_hit5(row: Mapping[str, Any]) -> float:
    return required_float(row, "gross_prize") - required_float(row, "hit5_gross") - required_float(row, "stake")


def stake(row: Mapping[str, Any]) -> float:
    return required_float(row, "stake")


def max_drawdown(values: Iterable[float]) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), 6)


def ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise ZeroDivisionError("cannot compute ratio with zero denominator")
    return round(float(numerator) / float(denominator), 6)


def group_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(required_str(row, "policy"), []).append(row)
    for policy, values in grouped.items():
        values.sort(key=lambda row: period_sort_key(required_str(row, "period")))
        seen: set[str] = set()
        duplicates: list[str] = []
        for row in values:
            period = required_str(row, "period")
            if period in seen:
                duplicates.append(period)
            seen.add(period)
        if duplicates:
            raise ValueError(f"duplicate Stage24 rows for policy {policy}: {duplicates[:10]}")
    return grouped


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        period = required_str(row, "period")
        policy = required_str(row, "policy")
        if policy in grouped.setdefault(period, {}):
            raise ValueError(f"duplicate policy {policy!r} for period {period!r}")
        grouped[period][policy] = row
    return grouped


def last_periods(rows: Sequence[Mapping[str, Any]], window: int) -> list[Mapping[str, Any]]:
    if len(rows) < int(window):
        raise ValueError(f"policy has only {len(rows)} rows; cannot evaluate last{window}")
    return list(rows[-int(window):])


def metric_for_rows(rows: Sequence[Mapping[str, Any]], regret_by_period: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    nets = [net_without_hit5(row) for row in rows]
    stakes = [stake(row) for row in rows]
    hits = [required_int(row, "hits") for row in rows]
    periods = [required_str(row, "period") for row in rows]
    policy = required_str(rows[0], "policy") if rows else ""
    total_stake = sum(stakes)
    regrets = [regret_by_period[period][policy] for period in periods]
    return {
        "period_count": len(rows),
        "first_period": periods[0] if periods else None,
        "last_period": periods[-1] if periods else None,
        "total_stake": round(float(total_stake), 6),
        "net_no_hit5": round(float(sum(nets)), 6),
        "roi_no_hit5": ratio(sum(nets), total_stake),
        "mean_net_no_hit5": round(float(mean(nets)), 6) if nets else 0.0,
        "std_net_no_hit5": round(float(pstdev(nets)), 6) if len(nets) > 1 else 0.0,
        "std_roi_no_hit5": ratio(pstdev(nets), mean(stakes)) if len(nets) > 1 else 0.0,
        "hit3_periods": sum(value == 3 for value in hits),
        "hit4_periods": sum(value == 4 for value in hits),
        "hit4_plus_periods": sum(value >= 4 for value in hits),
        "hit5_periods": sum(value == 5 for value in hits),
        "avg_hits": round(float(mean(hits)), 6) if hits else 0.0,
        "max_drawdown_no_hit5": max_drawdown(nets),
        "drawdown_roi_no_hit5": ratio(max_drawdown(nets), total_stake),
        "regret_net": round(float(sum(regrets)), 6),
        "regret_roi": ratio(sum(regrets), total_stake),
    }


def regret_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    by_period = group_by_period(rows)
    result: dict[str, dict[str, float]] = {}
    for period, policy_rows in by_period.items():
        scores = {policy: net_without_hit5(row) for policy, row in policy_rows.items()}
        oracle = max(scores.values())
        result[period] = {policy: round(float(oracle - value), 6) for policy, value in scores.items()}
    return result


def block_metrics(rows: Sequence[Mapping[str, Any]], regret_by_period: Mapping[str, Mapping[str, float]], block_size: int) -> dict[str, Any]:
    blocks = [list(rows[i : i + block_size]) for i in range(0, len(rows), block_size)]
    blocks = [block for block in blocks if len(block) == block_size]
    if not blocks:
        raise ValueError(f"cannot build any complete block_size={block_size} block")
    summaries = [metric_for_rows(block, regret_by_period) for block in blocks]
    roi_values = [float(item["roi_no_hit5"]) for item in summaries]
    hit4_values = [int(item["hit4_plus_periods"]) for item in summaries]
    drawdowns = [float(item["max_drawdown_no_hit5"]) for item in summaries]
    worst_two = sorted(roi_values)[: min(2, len(roi_values))]
    return {
        "block_size": block_size,
        "block_count": len(blocks),
        "median_roi_no_hit5": round(float(median(roi_values)), 6),
        "mean_roi_no_hit5": round(float(mean(roi_values)), 6),
        "worst_roi_no_hit5": round(float(min(roi_values)), 6),
        "worst_two_avg_roi_no_hit5": round(float(mean(worst_two)), 6),
        "last_block_roi_no_hit5": round(float(roi_values[-1]), 6),
        "positive_block_rate": round(sum(value > 0 for value in roi_values) / len(roi_values), 6),
        "median_hit4_plus": round(float(median(hit4_values)), 6),
        "max_drawdown_no_hit5": round(float(max(drawdowns)), 6),
        "blocks": summaries,
    }


def policy_report(rows: Sequence[Mapping[str, Any]], regret_by_period: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    policy = required_str(rows[0], "policy")
    windows = {f"last{window}": metric_for_rows(last_periods(rows, window), regret_by_period) for window in WINDOWS}
    blocks = {"block60": block_metrics(rows, regret_by_period, 60)}
    return {
        "policy": policy,
        "period_count": len(rows),
        "first_period": required_str(rows[0], "period"),
        "last_period": required_str(rows[-1], "period"),
        "windows": windows,
        "blocks": blocks,
        "variance_aware_score": variance_aware_score(windows, blocks),
    }


def variance_aware_score(windows: Mapping[str, Mapping[str, Any]], blocks: Mapping[str, Mapping[str, Any]]) -> float:
    w30 = windows["last30"]
    w60 = windows["last60"]
    w90 = windows["last90"]
    w120 = windows["last120"]
    block60 = blocks["block60"]
    score = (
        0.15 * float(w30["roi_no_hit5"])
        + 0.30 * float(w60["roi_no_hit5"])
        + 0.20 * float(w90["roi_no_hit5"])
        + 0.15 * float(w120["roi_no_hit5"])
        + 0.10 * float(block60["median_roi_no_hit5"])
        + 0.10 * float(block60["worst_two_avg_roi_no_hit5"])
        + 0.12 * hit4_rate(w60)
        - 0.18 * float(w60["std_roi_no_hit5"])
        - 0.25 * float(w60["regret_roi"])
        - 0.12 * float(w60["drawdown_roi_no_hit5"])
    )
    return round(float(score), 6)


def hit4_rate(metric: Mapping[str, Any]) -> float:
    return float(metric["hit4_plus_periods"]) / float(metric["period_count"])


def rank_policies(reports: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for policy, report in reports.items():
        row = {
            "policy": policy,
            "variance_aware_score": report["variance_aware_score"],
            "last30_roi_no_hit5": report["windows"]["last30"]["roi_no_hit5"],
            "last60_roi_no_hit5": report["windows"]["last60"]["roi_no_hit5"],
            "last90_roi_no_hit5": report["windows"]["last90"]["roi_no_hit5"],
            "last120_roi_no_hit5": report["windows"]["last120"]["roi_no_hit5"],
            "last60_hit4_plus": report["windows"]["last60"]["hit4_plus_periods"],
            "last60_dd_roi": report["windows"]["last60"]["drawdown_roi_no_hit5"],
            "last60_regret_roi": report["windows"]["last60"]["regret_roi"],
            "block60_median_roi_no_hit5": report["blocks"]["block60"]["median_roi_no_hit5"],
            "block60_worst_two_avg_roi_no_hit5": report["blocks"]["block60"]["worst_two_avg_roi_no_hit5"],
        }
        rows.append(row)
    return sorted(rows, key=lambda item: (item["variance_aware_score"], item["last60_roi_no_hit5"], -item["last60_regret_roi"]), reverse=True)


def regime_decision(reports: Mapping[str, Mapping[str, Any]], ranked: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    missing = [policy for policy in KEY_POLICIES if policy not in reports]
    if missing:
        raise KeyError(f"Stage25 regime detector requires key policies missing from rows: {missing}")

    front = reports["front8_top5"]
    top3 = reports["top3_fill2"]
    raw = reports["raw_top5"]

    front30 = float(front["windows"]["last30"]["roi_no_hit5"])
    front60 = float(front["windows"]["last60"]["roi_no_hit5"])
    front90 = float(front["windows"]["last90"]["roi_no_hit5"])
    top330 = float(top3["windows"]["last30"]["roi_no_hit5"])
    top360 = float(top3["windows"]["last60"]["roi_no_hit5"])
    top390 = float(top3["windows"]["last90"]["roi_no_hit5"])
    raw30 = float(raw["windows"]["last30"]["roi_no_hit5"])
    raw60 = float(raw["windows"]["last60"]["roi_no_hit5"])

    front_confirmed = (
        front30 - top330 >= 0.08
        and front60 - top360 >= -0.02
        and front90 - top390 >= -0.05
        and float(front["windows"]["last60"]["drawdown_roi_no_hit5"]) <= float(top3["windows"]["last60"]["drawdown_roi_no_hit5"])
        and int(front["windows"]["last60"]["hit4_plus_periods"]) >= int(top3["windows"]["last60"]["hit4_plus_periods"]) - 2
        and float(front["blocks"]["block60"]["median_roi_no_hit5"]) > 0.0
    )
    raw_overheat = raw30 - raw60 >= 0.12 and raw60 <= top360
    front_recent_spike = front30 - front60 >= 0.12 and front60 < top360
    top3_stable = (
        top360 >= front60
        and top390 >= front90
        and float(top3["windows"]["last60"]["regret_roi"]) <= float(front["windows"]["last60"]["regret_roi"])
    )

    if front_confirmed and not raw_overheat:
        policy = "front8_top5"
        regime = "front_confirmed"
        reason = "front8 leads in last30 and is confirmed by last60/last90 drawdown, hit4, and block60 median."
    elif top3_stable or raw_overheat or front_recent_spike:
        policy = "top3_fill2"
        regime = "top3_stable_or_front_overheat"
        reason = "short-window front/raw signal is not confirmed by longer no-hit5, regret, or drawdown checks."
    else:
        policy = str(ranked[0]["policy"])
        regime = "risk_adjusted_rank"
        reason = "no explicit regime rule fired; choose highest variance-aware score and record that fact."

    return {
        "selected_policy": policy,
        "regime": regime,
        "reason": reason,
        "signals": {
            "front30_minus_top330": round(front30 - top330, 6),
            "front60_minus_top360": round(front60 - top360, 6),
            "front90_minus_top390": round(front90 - top390, 6),
            "raw30_minus_raw60": round(raw30 - raw60, 6),
            "front_recent_spike": front_recent_spike,
            "raw_overheat": raw_overheat,
            "top3_stable": top3_stable,
            "front_confirmed": front_confirmed,
        },
    }


def current_tickets_from_stage24(report_path: Path) -> dict[str, Any]:
    if not report_path.exists():
        raise FileNotFoundError(f"required Stage24 report does not exist: {report_path}")
    report = read_json(report_path)
    tickets: dict[str, Any] = {}
    for selector in report.get("top_selectors", []):
        current = selector.get("current_selection", {})
        policy = current.get("selected_policy") or current.get("policy")
        ticket = current.get("ticket")
        if policy and ticket and policy not in tickets:
            tickets[str(policy)] = ticket
    return tickets


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage25 Regret Drawdown Selector", ""]
    lines.append(f"target: `{payload['target']['period']} / {payload['target']['date']}`")
    lines.append(f"input_rows: `{payload['input']['rows']}`")
    lines.append(f"selected_policy: `{payload['decision']['selected_policy']}`")
    lines.append(f"regime: `{payload['decision']['regime']}`")
    lines.append(f"reason: {payload['decision']['reason']}")
    lines.extend(["", "## Key policy ranking", ""])
    lines.append("| rank | policy | score | l30 no5 | l60 no5 | l90 no5 | l120 no5 | h4+60 | dd60 | regret60 | block60 med | worst2 block |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, row in enumerate(payload["ranked_policies"], start=1):
        lines.append(
            f"| {idx} | {row['policy']} | {row['variance_aware_score']} | {row['last30_roi_no_hit5']} | "
            f"{row['last60_roi_no_hit5']} | {row['last90_roi_no_hit5']} | {row['last120_roi_no_hit5']} | "
            f"{row['last60_hit4_plus']} | {row['last60_dd_roi']} | {row['last60_regret_roi']} | "
            f"{row['block60_median_roi_no_hit5']} | {row['block60_worst_two_avg_roi_no_hit5']} |"
        )
    lines.extend(["", "## Regime signals", ""])
    for key, value in payload["decision"]["signals"].items():
        lines.append(f"- `{key}`: `{value}`")
    return "\n".join(lines).rstrip() + "\n"


def run(args: Args) -> dict[str, Any]:
    loaded = read_json(args.rows)
    if not isinstance(loaded, list) or not loaded:
        raise ValueError(f"Stage24 rows cache must be a non-empty list: {args.rows}")
    rows = [dict(row) for row in loaded]
    grouped = group_by_policy(rows)
    regret_by_period = regret_index(rows)
    reports = {policy: policy_report(policy_rows, regret_by_period) for policy, policy_rows in sorted(grouped.items())}
    ranked = rank_policies(reports)
    decision = regime_decision(reports, ranked)
    current_tickets = current_tickets_from_stage24(args.stage24_report)
    payload: dict[str, Any] = {
        "stage": "stage25_regret_drawdown_selector",
        "target": {"period": args.current_draw, "date": args.current_date},
        "input": {"rows": str(args.rows), "stage24_report": str(args.stage24_report)},
        "policy_count": len(reports),
        "period_count": len({required_str(row, "period") for row in rows}),
        "windows": list(WINDOWS),
        "decision": decision,
        "current_tickets_seen_in_stage24_top_selectors": current_tickets,
        "ranked_policies": ranked,
        "key_policy_reports": {policy: reports[policy] for policy in KEY_POLICIES},
        "all_policy_reports": reports,
        "scoring_note": (
            "variance_aware_score combines last30/60/90/120 no-hit5 ROI, block60 median/worst-two, "
            "hit4+ rate, no-hit5 standard deviation, rolling regret, and drawdown."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "stage25_regret_drawdown_selector_report.json", payload)
    (args.output_dir / "stage25_regret_drawdown_selector_summary.md").write_text(markdown_report(payload), encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--stage24-report", type=Path, default=DEFAULT_STAGE24_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--current-draw", default="2026127")
    parser.add_argument("--current-date", default="2026-05-17")
    ns = parser.parse_args(argv)
    return Args(
        rows=ns.rows,
        stage24_report=ns.stage24_report,
        output_dir=ns.output_dir,
        current_draw=str(ns.current_draw),
        current_date=str(ns.current_date),
    )


if __name__ == "__main__":
    run(parse_args())
