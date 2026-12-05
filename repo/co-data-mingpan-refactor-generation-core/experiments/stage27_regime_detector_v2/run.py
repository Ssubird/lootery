"""Stage27: explicit regime detector v2 for xuan5 policy switching.

This rows-only experiment separates regime classification from Stage24/25 score
ranking. It requires positive evidence before promoting raw/front short-window
signals over the more stable top3_fill2 direction. If the evidence is unclear,
the detector keeps the conservative top3_fill2 direction instead of raw-default.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_STAGE24_REPORT = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_adaptive_policy_sweep_report.json"
DEFAULT_STAGE25_REPORT = ROOT / "reports" / "experiments" / "v35_regret_drawdown_selector_20260517" / "stage25_regret_drawdown_selector_report.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v37_regime_detector_v2_20260517"
KEY_POLICIES = ("raw_top5", "front8_top5", "top3_fill2")
WINDOWS = (30, 60, 90, 120, 240)


@dataclass(frozen=True)
class Args:
    rows: Path
    stage24_report: Path
    stage25_report: Path | None
    output_dir: Path
    current_draw: str
    current_date: str


def read_json(path: Path, *, required: bool = True) -> Any:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"required Stage27 input does not exist: {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def required(row: Mapping[str, Any], key: str) -> Any:
    if key not in row:
        raise KeyError(f"row is missing required key {key!r}: {row}")
    return row[key]


def period_key(period: str) -> tuple[int, str]:
    try:
        return (int(period), period)
    except ValueError:
        return (0, period)


def net_no5(row: Mapping[str, Any]) -> float:
    return float(required(row, "gross_prize")) - float(required(row, "hit5_gross")) - float(required(row, "stake"))


def ratio(num: float, den: float) -> float:
    if den == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return round(float(num) / float(den), 6)


def sigmoid(value: float) -> float:
    if value >= 40:
        return 1.0
    if value <= -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def max_drawdown(values: Iterable[float]) -> float:
    equity = peak = worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), 6)


def group_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(required(row, "policy")), []).append(row)
    for values in grouped.values():
        values.sort(key=lambda row: period_key(str(required(row, "period"))))
    return grouped


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        period = str(required(row, "period"))
        policy = str(required(row, "policy"))
        bucket = grouped.setdefault(period, {})
        if policy in bucket:
            raise ValueError(f"duplicate row for period={period}, policy={policy}")
        bucket[policy] = row
    return grouped


def validate_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Stage27 rows input is empty")
    grouped = group_by_policy(rows)
    missing = [policy for policy in KEY_POLICIES if policy not in grouped]
    if missing:
        raise KeyError(f"Stage27 requires key policies missing from rows: {missing}")


def last_rows(rows: Sequence[Mapping[str, Any]], window: int) -> list[Mapping[str, Any]]:
    if len(rows) < window:
        raise ValueError(f"policy has only {len(rows)} rows; cannot evaluate last{window}")
    return list(rows[-window:])


def metric(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    nets = [net_no5(row) for row in rows]
    stakes = [float(required(row, "stake")) for row in rows]
    hits = [int(required(row, "hits")) for row in rows]
    total_stake = sum(stakes)
    return {
        "period_count": len(rows),
        "first_period": str(required(rows[0], "period")),
        "last_period": str(required(rows[-1], "period")),
        "net_no_hit5": round(float(sum(nets)), 6),
        "roi_no_hit5": ratio(sum(nets), total_stake),
        "mean_net_no_hit5": round(float(mean(nets)), 6),
        "std_net_no_hit5": round(float(pstdev(nets)), 6) if len(nets) > 1 else 0.0,
        "hit3_periods": sum(hit == 3 for hit in hits),
        "hit4_periods": sum(hit == 4 for hit in hits),
        "hit4_plus_periods": sum(hit >= 4 for hit in hits),
        "hit5_periods": sum(hit == 5 for hit in hits),
        "avg_hits": round(float(mean(hits)), 6),
        "max_drawdown_no_hit5": max_drawdown(nets),
        "drawdown_roi_no_hit5": ratio(max_drawdown(nets), total_stake),
    }


def policy_windows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {f"last{window}": metric(last_rows(rows, window)) for window in WINDOWS}


def shift_signal(rows: Sequence[Mapping[str, Any]], recent: int = 30, prior: int = 120) -> dict[str, Any]:
    if len(rows) < recent + prior:
        raise ValueError(f"need at least {recent + prior} rows for shift_signal, got {len(rows)}")
    recent_rows = rows[-recent:]
    prior_rows = rows[-recent - prior : -recent]
    recent_nets = [net_no5(row) for row in recent_rows]
    prior_nets = [net_no5(row) for row in prior_rows]
    recent_hits = [int(required(row, "hits")) for row in recent_rows]
    prior_hits = [int(required(row, "hits")) for row in prior_rows]
    z = (mean(recent_nets) - mean(prior_nets)) / max(pstdev(prior_nets), 1.0)
    hit4_delta = (sum(hit >= 4 for hit in recent_hits) / len(recent_hits)) - (sum(hit >= 4 for hit in prior_hits) / len(prior_hits))
    dd_recent = max_drawdown(recent_nets)
    dd_prior = max_drawdown(prior_nets[-recent:])
    dd_improvement = (dd_prior - dd_recent) / max(dd_prior, 1.0)
    score = 0.55 * sigmoid(z - 0.6) + 0.25 * sigmoid(8.0 * hit4_delta) + 0.20 * sigmoid(2.0 * dd_improvement)
    return {
        "recent_window": recent,
        "prior_window": prior,
        "recent_mean_net_no_hit5": round(float(mean(recent_nets)), 6),
        "prior_mean_net_no_hit5": round(float(mean(prior_nets)), 6),
        "mean_shift_z": round(float(z), 6),
        "recent_hit4_plus_rate": round(sum(hit >= 4 for hit in recent_hits) / len(recent_hits), 6),
        "prior_hit4_plus_rate": round(sum(hit >= 4 for hit in prior_hits) / len(prior_hits), 6),
        "hit4_plus_rate_delta": round(float(hit4_delta), 6),
        "recent_drawdown_no_hit5": dd_recent,
        "prior_scaled_drawdown_no_hit5": dd_prior,
        "drawdown_improvement": round(float(dd_improvement), 6),
        "change_probability_proxy": round(float(score), 6),
    }


def oracle_regret(rows: Sequence[Mapping[str, Any]], policy: str, window: int) -> dict[str, Any]:
    by_period = group_by_period(rows)
    periods = sorted(by_period, key=period_key)[-window:]
    regrets: list[float] = []
    chosen: list[float] = []
    stakes: list[float] = []
    for period in periods:
        scores = {name: net_no5(row) for name, row in by_period[period].items()}
        selected = scores[policy]
        regrets.append(max(scores.values()) - selected)
        chosen.append(selected)
        stakes.append(float(required(by_period[period][policy], "stake")))
    total_stake = sum(stakes)
    return {
        "window": window,
        "regret_net": round(float(sum(regrets)), 6),
        "regret_roi": ratio(sum(regrets), total_stake),
        "chosen_roi_no_hit5": ratio(sum(chosen), total_stake),
    }


def ticket_overlap(rows_by_policy: Mapping[str, Sequence[Mapping[str, Any]]], window: int = 60) -> dict[str, Any]:
    tickets: dict[str, list[tuple[int, ...]]] = {}
    for policy in KEY_POLICIES:
        tickets[policy] = [tuple(sorted(int(x) for x in row.get("ticket", ()))) for row in last_rows(rows_by_policy[policy], window)]
    pairs: dict[str, float] = {}
    for left, right in (("raw_top5", "front8_top5"), ("raw_top5", "top3_fill2"), ("front8_top5", "top3_fill2")):
        overlap5 = []
        jaccards = []
        for a, b in zip(tickets[left], tickets[right]):
            if a and b:
                intersection = len(set(a) & set(b))
                union = len(set(a) | set(b))
                overlap5.append(intersection / 5.0)
                jaccards.append(intersection / union)
            else:
                overlap5.append(0.0)
                jaccards.append(0.0)
        pairs[f"{left}_vs_{right}_avg_overlap5"] = round(float(mean(overlap5)), 6)
        pairs[f"{left}_vs_{right}_avg_jaccard"] = round(float(mean(jaccards)), 6)
    return {"window": window, **pairs}


def parse_stage24_context(report: Mapping[str, Any]) -> dict[str, Any]:
    top = report.get("top_selectors")
    if not isinstance(top, list) or not top:
        raise KeyError("Stage24 report must contain non-empty top_selectors")
    first = top[0]
    return {
        "top_selector_name": first.get("name"),
        "top_selector_current_policy": first.get("current_selection", {}).get("selected_policy"),
        "top_selector_current_ticket": first.get("current_selection", {}).get("ticket"),
        "top_selector_rank_score": first.get("rank_score"),
        "top_selector_selection_counts": first.get("adaptive_summary", {}).get("selection_counts"),
    }


def regime_decision(policy_reports: Mapping[str, Any], shifts: Mapping[str, Any], regrets: Mapping[str, Any], overlaps: Mapping[str, Any]) -> dict[str, Any]:
    top3 = policy_reports["top3_fill2"]
    raw = policy_reports["raw_top5"]
    front = policy_reports["front8_top5"]
    raw_front_agreement = float(overlaps["raw_top5_vs_front8_top5_avg_overlap5"])
    raw_front_jaccard = float(overlaps["raw_top5_vs_front8_top5_avg_jaccard"])
    front_raw_shift = max(float(shifts["raw_top5"]["change_probability_proxy"]), float(shifts["front8_top5"]["change_probability_proxy"]))
    top3_shift = float(shifts["top3_fill2"]["change_probability_proxy"])
    top3_l60 = float(top3["windows"]["last60"]["roi_no_hit5"])
    raw_l60 = float(raw["windows"]["last60"]["roi_no_hit5"])
    front_l60 = float(front["windows"]["last60"]["roi_no_hit5"])
    top3_l90 = float(top3["windows"]["last90"]["roi_no_hit5"])
    raw_l90 = float(raw["windows"]["last90"]["roi_no_hit5"])
    front_l90 = float(front["windows"]["last90"]["roi_no_hit5"])
    front_raw_l60 = max(raw_l60, front_l60)
    front_raw_l90 = max(raw_l90, front_l90)
    top3_regret = float(regrets["top3_fill2"]["last60"]["regret_roi"])
    raw_regret = float(regrets["raw_top5"]["last60"]["regret_roi"])
    front_regret = float(regrets["front8_top5"]["last60"]["regret_roi"])
    front_raw_regret = min(raw_regret, front_regret)
    front_raw_confirmed = (
        front_raw_shift >= 0.62
        and raw_front_agreement >= 0.60
        and front_raw_l60 >= top3_l60 + 0.05
        and front_raw_l90 >= top3_l90 - 0.03
        and front_raw_regret <= top3_regret + 0.04
    )
    top3_stable = top3_l60 >= front_raw_l60 - 0.02 and top3_l90 >= front_raw_l90 - 0.02 and top3_regret <= front_raw_regret + 0.08
    raw_front_overheat = raw_front_agreement >= 0.70 and front_raw_shift < 0.62 and top3_l60 > front_raw_l60
    if front_raw_confirmed:
        selected = "raw_top5" if raw_l60 >= front_l60 else "front8_top5"
        regime = "front_raw_regime_confirmed"
        confidence = min(0.95, 0.55 + 0.30 * front_raw_shift + 0.15 * raw_front_agreement)
    elif top3_stable or raw_front_overheat:
        selected = "top3_fill2"
        regime = "top3_stable_or_front_overheat"
        confidence = min(0.95, 0.58 + 0.20 * top3_shift + 0.10 * max(0.0, top3_l60 - front_raw_l60))
    else:
        selected = "top3_fill2"
        regime = "uncertain_keep_conservative_top3"
        confidence = 0.50
    return {
        "regime": regime,
        "selected_policy": selected,
        "exploration_policy": "raw_top5" if selected == "top3_fill2" else "top3_fill2",
        "confidence": round(float(confidence), 6),
        "signals": {
            "front_raw_shift_score": round(float(front_raw_shift), 6),
            "top3_shift_score": round(float(top3_shift), 6),
            "raw_front_agreement": round(float(raw_front_agreement), 6),
            "raw_front_jaccard": round(float(raw_front_jaccard), 6),
            "top3_last60_roi_no_hit5": top3_l60,
            "front_raw_best_last60_roi_no_hit5": round(float(front_raw_l60), 6),
            "top3_last90_roi_no_hit5": top3_l90,
            "front_raw_best_last90_roi_no_hit5": round(float(front_raw_l90), 6),
            "top3_last60_regret_roi": top3_regret,
            "front_raw_best_last60_regret_roi": round(float(front_raw_regret), 6),
        },
        "rules": {
            "front_raw_confirmed": front_raw_confirmed,
            "top3_stable": top3_stable,
            "raw_front_overheat": raw_front_overheat,
        },
    }


def optional_stage25_context(report: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {"stage25_recommendation": report.get("recommendation"), "stage25_regime": report.get("regime"), "stage25_selected_policy": report.get("selected_policy")}


def build_payload(args: Args) -> dict[str, Any]:
    rows = read_json(args.rows)
    if not isinstance(rows, list):
        raise TypeError(f"Stage24 rows must be a JSON list, got {type(rows).__name__}")
    validate_rows(rows)
    stage24 = read_json(args.stage24_report)
    stage25 = read_json(args.stage25_report, required=False) if args.stage25_report else None
    by_policy = group_by_policy(rows)
    policy_reports = {policy: {"windows": policy_windows(by_policy[policy]), "first_period": str(required(by_policy[policy][0], "period")), "last_period": str(required(by_policy[policy][-1], "period"))} for policy in KEY_POLICIES}
    shifts = {policy: shift_signal(by_policy[policy]) for policy in KEY_POLICIES}
    regrets = {policy: {f"last{window}": oracle_regret(rows, policy, window) for window in (30, 60, 90, 120)} for policy in KEY_POLICIES}
    overlaps = ticket_overlap(by_policy, 60)
    decision = regime_decision(policy_reports, shifts, regrets, overlaps)
    return {
        "stage": "stage27_regime_detector_v2",
        "target": {"period": args.current_draw, "date": args.current_date},
        "inputs": {"rows": str(args.rows), "stage24_report": str(args.stage24_report), "stage25_report": str(args.stage25_report) if args.stage25_report else None},
        "method": {"recent_vs_prior_shift": "recent30 vs previous120 no-hit5 net, hit4+ rate, drawdown improvement", "ticket_overlap": "raw/front/top3 last60 average overlap", "regret": "oracle regret over Stage24 rows"},
        "stage24_context": parse_stage24_context(stage24),
        "stage25_context": optional_stage25_context(stage25),
        "policy_reports": policy_reports,
        "shift_signals": shifts,
        "regret_signals": regrets,
        "ticket_distance_signals": overlaps,
        "decision": decision,
    }


def markdown_report(payload: Mapping[str, Any]) -> str:
    decision = payload["decision"]
    lines = ["# Stage27 Regime Detector v2", ""]
    lines.append(f"target: `{payload['target']['period']} / {payload['target']['date']}`")
    lines.append(f"regime: `{decision['regime']}`")
    lines.append(f"selected_policy: `{decision['selected_policy']}`")
    lines.append(f"exploration_policy: `{decision['exploration_policy']}`")
    lines.append(f"confidence: `{decision['confidence']}`")
    lines.extend(["", "## Key signals", "", "| signal | value |", "|---|---:|"])
    for key, value in decision["signals"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(["", "## Policy windows", "", "| policy | last30 no5 | last60 no5 | last90 no5 | last60 hit4+ | last60 DD roi |", "|---|---:|---:|---:|---:|---:|"])
    for policy, report in payload["policy_reports"].items():
        w = report["windows"]
        lines.append(f"| {policy} | {w['last30']['roi_no_hit5']} | {w['last60']['roi_no_hit5']} | {w['last90']['roi_no_hit5']} | {w['last60']['hit4_plus_periods']} | {w['last60']['drawdown_roi_no_hit5']} |")
    lines.extend(["", "## Rules", ""])
    for key, value in decision["rules"].items():
        lines.append(f"- `{key}`: `{value}`")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--stage24-report", type=Path, default=DEFAULT_STAGE24_REPORT)
    parser.add_argument("--stage25-report", type=Path, default=DEFAULT_STAGE25_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--current-draw", default="2026127")
    parser.add_argument("--current-date", default="2026-05-17")
    ns = parser.parse_args(argv)
    return Args(rows=ns.rows, stage24_report=ns.stage24_report, stage25_report=ns.stage25_report, output_dir=ns.output_dir, current_draw=str(ns.current_draw), current_date=str(ns.current_date))


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    write_json(args.output_dir / "stage27_regime_detector_v2_report.json", payload)
    (args.output_dir / "stage27_regime_detector_v2_summary.md").write_text(markdown_report(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
