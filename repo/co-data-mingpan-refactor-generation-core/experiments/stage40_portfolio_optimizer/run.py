"""Stage40: portfolio optimizer with diversity gate and optional abstain context."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import BASE_STAKE, PAYOUT_TABLES
from co_data_mingpan.domain.selection import PRODUCTION_MAX_SHARED_NUMBERS

DEFAULT_VERIFIER_REPORT = ROOT / "reports" / "experiments" / "v67_stage39_expanded_ticket_verifier_20260520" / "stage39_report.json"
DEFAULT_STAGE37 = ROOT / "reports" / "experiments" / "v60_calibration_on_augmented_gpt_data_20260520" / "stage37_calibration_conformal_gate_report.json"
DEFAULT_HISTORY = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v68_stage40_portfolio_optimizer_20260520"
PLAY = "xuan5"
TRAILING_HIT4PLUS_WINDOW = 50


@dataclass(frozen=True)
class Stage40Config:
    verifier_report: Path
    stage37_calibration_report: Path | None
    history_path: Path
    output_dir: Path
    max_tickets: int = 3
    max_shared_numbers: int = PRODUCTION_MAX_SHARED_NUMBERS
    min_verifier_score_ratio: float = 0.3
    abstain_if_calibration_abstain: bool = True


def run(config: Stage40Config) -> dict[str, Any]:
    verifier = load_json(config.verifier_report)
    history = load_history(config.history_path)
    stage37 = load_json(config.stage37_calibration_report) if config.stage37_calibration_report else None
    portfolios = [period_portfolio(decision, config) for decision in verifier["decisions"]]
    metrics = portfolio_metrics(portfolios, history)
    trailing_rate = trailing_candidate_hit4plus_rate(
        verifier, history, str(portfolios[-1]["period"]), TRAILING_HIT4PLUS_WINDOW,
    )
    daily = daily_decision(portfolios[-1], stage37, trailing_rate)
    payload = {
        "stage": "stage40_portfolio_optimizer",
        "config": report_config(config),
        "stage37_calibration_state": stage37.get("winner") if stage37 else None,
        "portfolios": portfolios,
        "metrics": metrics,
        "daily_decision": daily,
    }
    write_outputs(payload, daily, config.output_dir)
    return payload


def load_json(path: Path | None) -> Any:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_history(path: Path) -> dict[str, set[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["period"]): set(map(int, row["numbers"])) for row in rows}


def period_portfolio(decision: Mapping[str, Any], config: Stage40Config) -> dict[str, Any]:
    top_k = [entry for entry in decision.get("top_k", []) if entry.get("ticket")]
    selected = select_portfolio(top_k, config)
    return {
        "period": str(decision["period"]),
        "abstain": not selected,
        "abstain_reason": "no_verifier_candidates" if not selected else None,
        "tickets": selected,
        "candidate_pool_size": len(top_k),
        "verifier_top1_score": float(top_k[0]["score"]) if top_k else None,
        "verifier_score_distribution_median": float(decision.get("score_median", 0.0)),
        "portfolio_avg_shared_numbers": avg_shared_numbers([entry["ticket"] for entry in selected]),
    }


def select_portfolio(top_k: Sequence[Mapping[str, Any]], config: Stage40Config) -> list[dict[str, Any]]:
    if not top_k:
        return []
    main_score = float(top_k[0]["score"])
    selected: list[dict[str, Any]] = []
    for entry in top_k:
        ticket = [int(n) for n in entry["ticket"]]
        score = float(entry["score"])
        if score < main_score * float(config.min_verifier_score_ratio):
            continue
        if any(len(set(ticket) & set(chosen["ticket"])) > config.max_shared_numbers for chosen in selected):
            continue
        selected.append({"ticket": ticket, "verifier_score": score, "source_layer": str(entry.get("source_layer", "unknown"))})
        if len(selected) >= int(config.max_tickets):
            break
    return selected


def portfolio_metrics(portfolios: Sequence[Mapping[str, Any]], history: Mapping[str, set[int]]) -> dict[str, Any]:
    rows = [portfolio_eval(portfolio, history[str(portfolio["period"])]) for portfolio in portfolios if str(portfolio["period"]) in history]
    return {f"last{window}": summarize(rows[-window:]) for window in (60, 120, 240)}


def portfolio_eval(portfolio: Mapping[str, Any], actual: set[int]) -> dict[str, Any]:
    tickets = [entry["ticket"] for entry in portfolio["tickets"]]
    if portfolio["abstain"] or not tickets:
        return {"hit4plus": 0, "stake": 0.0, "net": 0.0, "roi_no5_net": 0.0}
    gross = 0.0
    hit5_gross = 0.0
    hit4plus = 0
    for ticket in tickets:
        hits = len(set(ticket) & actual)
        gross += float(PAYOUT_TABLES[PLAY].get(hits, 0.0) * 5)
        hit5_gross += float(PAYOUT_TABLES[PLAY][5] * 5) if hits == 5 else 0.0
        hit4plus = max(hit4plus, 1 if hits >= 4 else 0)
    stake = float(BASE_STAKE * 5 * len(tickets))
    return {"hit4plus": hit4plus, "stake": stake, "net": gross - stake, "roi_no5_net": gross - hit5_gross - stake}


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stake = sum(float(row["stake"]) for row in rows)
    net_no5 = sum(float(row["roi_no5_net"]) for row in rows)
    return {
        "period_count": len(rows),
        "hit4plus_count": sum(int(row["hit4plus"]) for row in rows),
        "block5_wilson_lb": block5_lb(rows),
        "total_stake": round(stake, 4),
        "total_net_no5": round(net_no5, 4),
        "roi_no5": round(net_no5 / stake, 6) if stake else 0.0,
    }


def daily_decision(
    portfolio: Mapping[str, Any],
    stage37: Mapping[str, Any] | None,
    trailing_K50_hit4plus_rate: float | None = None,
) -> dict[str, Any]:
    tickets = list(portfolio["tickets"])
    main = tickets[0] if tickets else None
    exploration = tickets[1:] if len(tickets) > 1 else []
    return {
        "schema_version": "1.0",
        "period": str(portfolio["period"]),
        "decision_time": datetime.now(timezone.utc).isoformat(),
        "abstain": bool(portfolio["abstain"]),
        "abstain_reason": portfolio["abstain_reason"],
        "main": main_payload(main) if main else None,
        "exploration": [main_payload(entry) for entry in exploration],
        "diagnostics": {
            "candidate_pool_size": portfolio["candidate_pool_size"],
            "verifier_top1_score": portfolio["verifier_top1_score"],
            "verifier_score_distribution_median": portfolio["verifier_score_distribution_median"],
            "stage37_calibration_state": stage37.get("winner") if stage37 else None,
            "portfolio_avg_shared_numbers": portfolio["portfolio_avg_shared_numbers"],
            "trailing_K50_hit4plus_rate": trailing_K50_hit4plus_rate,
        },
    }


def trailing_candidate_hit4plus_rate(
    verifier: Mapping[str, Any],
    history: Mapping[str, set[int]],
    current_period: str,
    window: int,
) -> float | None:
    # Monitor-only — stage44 paired bootstrap (n=5000) p>0.24 证伪决策用途.
    decisions = verifier.get("decisions") or []
    periods = [str(item.get("period")) for item in decisions]
    try:
        cur_idx = periods.index(str(current_period))
    except ValueError:
        return None
    start = max(0, cur_idx - window)
    window_slice = decisions[start:cur_idx]
    if len(window_slice) < window:
        return None
    hits = 0
    for item in window_slice:
        actual = history.get(str(item.get("period")))
        if actual is None:
            continue
        tickets = [entry.get("ticket") for entry in item.get("top_k", []) if entry.get("ticket")]
        if not tickets:
            continue
        max_hit = max(len(set(int(n) for n in ticket) & actual) for ticket in tickets)
        if max_hit >= 4:
            hits += 1
    return round(hits / len(window_slice), 6)


def main_payload(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ticket": entry["ticket"],
        "verifier_score": entry["verifier_score"],
        "source_layer": entry["source_layer"],
        "rationale": "top by verifier with portfolio diversity gate",
    }


def avg_shared_numbers(tickets: Sequence[Sequence[int]]) -> float:
    if len(tickets) < 2:
        return 0.0
    values = [len(set(a) & set(b)) for idx, a in enumerate(tickets) for b in tickets[idx + 1 :]]
    return round(sum(values) / len(values), 6)


def block5_lb(rows: Sequence[Mapping[str, Any]]) -> float:
    blocks = len(rows) // 5
    if blocks <= 0:
        return 0.0
    successes = sum(1 for idx in range(blocks) if max(int(row["hit4plus"]) for row in rows[5 * idx : 5 * idx + 5]))
    p = successes / blocks
    z = 1.959963984540054
    denom = 1.0 + z * z / blocks
    centre = (p + z * z / (2 * blocks)) / denom
    half = (z / denom) * ((p * (1 - p) / blocks + z * z / (4 * blocks * blocks)) ** 0.5)
    return round(max(0.0, centre - half), 6)


def report_config(config: Stage40Config) -> dict[str, Any]:
    return {
        "verifier_report": str(config.verifier_report),
        "stage37_calibration_report": str(config.stage37_calibration_report) if config.stage37_calibration_report else None,
        "history_path": str(config.history_path),
        "max_tickets": config.max_tickets,
        "max_shared_numbers": config.max_shared_numbers,
        "min_verifier_score_ratio": config.min_verifier_score_ratio,
    }


def write_outputs(payload: Mapping[str, Any], daily: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage40_portfolio_report.json").write_text(json_dumps(payload), encoding="utf-8")
    (output_dir / "stage40_daily_decision.json").write_text(json_dumps(daily), encoding="utf-8")
    (output_dir / "stage40_portfolio_summary.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    daily = payload["daily_decision"]
    lines = ["# Stage40 Portfolio Optimizer", "", f"current_period: `{daily['period']}`", f"abstain: `{daily['abstain']}`", ""]
    for name, row in payload["metrics"].items():
        lines.append(f"- {name}: hit4+ `{row['hit4plus_count']}`, ROI no5 `{row['roi_no5']}`, Wilson LB `{row['block5_wilson_lb']}`")
    return "\n".join(lines).rstrip() + "\n"


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> Stage40Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier-report", type=Path, default=DEFAULT_VERIFIER_REPORT)
    parser.add_argument("--stage37-calibration", type=Path, default=DEFAULT_STAGE37)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-tickets", type=int, default=3)
    parser.add_argument("--max-shared-numbers", type=int, default=PRODUCTION_MAX_SHARED_NUMBERS)
    parser.add_argument("--min-verifier-score-ratio", type=float, default=0.3)
    args = parser.parse_args(argv)
    return Stage40Config(
        verifier_report=args.verifier_report,
        stage37_calibration_report=args.stage37_calibration,
        history_path=args.history,
        output_dir=args.output_dir,
        max_tickets=int(args.max_tickets),
        max_shared_numbers=int(args.max_shared_numbers),
        min_verifier_score_ratio=float(args.min_verifier_score_ratio),
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload["daily_decision"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
