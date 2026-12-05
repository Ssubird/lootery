"""Stage32: distill downstream experiment evidence into LotteryGPT memory tokens."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_STAGE25_REPORT = (
    ROOT / "reports" / "experiments" / "v35_regret_drawdown_selector_20260517" / "stage25_regret_drawdown_selector_report.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v42_lotterygpt_experiment_memory_20260518"
DEFAULT_POLICIES = (
    "raw_top5",
    "poisson_ev",
    "top3_fill2",
    "top4_fill1",
    "front8_top5",
    "hit4_stable",
    "anti_false_positive",
    "consensus_ticket",
)
SOURCE_NAMES = ("stage32_vote_blend", "stage32_policy_rank1", "stage32_policy_rank2")


@dataclass(frozen=True)
class Args:
    rows: Path
    stage25_report: Path | None
    output_dir: Path
    policies: tuple[str, ...]
    window: int
    min_history: int
    top_policy_count: int
    current_main_ticket: tuple[int, ...]
    current_exploration_ticket: tuple[int, ...]


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"required Stage32 input does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def need(row: Mapping[str, Any], key: str) -> Any:
    if key not in row:
        raise KeyError(f"row is missing required key {key!r}: {row}")
    return row[key]


def period_key(period: str) -> tuple[int, str]:
    try:
        return (int(period), period)
    except ValueError:
        return (0, period)


def ticket(row: Mapping[str, Any]) -> tuple[int, ...]:
    values = need(row, "ticket")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"ticket must be a sequence: {values!r}")
    result = tuple(sorted(int(value) for value in values))
    if len(result) != 5 or len(set(result)) != 5:
        raise ValueError(f"xuan5 ticket must contain five unique numbers: {values!r}")
    return result


def net_no5(row: Mapping[str, Any]) -> float:
    return float(need(row, "gross_prize")) - float(need(row, "hit5_gross")) - float(need(row, "stake"))


def ratio(num: float, den: float) -> float:
    if den == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return round(float(num) / float(den), 6)


def max_drawdown(values: Iterable[float]) -> float:
    equity = peak = worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), 6)


def group_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        period = str(need(row, "period"))
        policy = str(need(row, "policy"))
        bucket = grouped.setdefault(period, {})
        if policy in bucket:
            raise ValueError(f"duplicate row for period={period}, policy={policy}")
        bucket[policy] = row
    return grouped


def ordered_periods(by_period: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> tuple[str, ...]:
    return tuple(sorted(by_period, key=period_key))


def validate_rows(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> None:
    if not rows:
        raise ValueError("Stage32 rows input is empty")
    missing = {
        period: [policy for policy in policies if policy not in policy_rows]
        for period, policy_rows in group_by_period(rows).items()
        if any(policy not in policy_rows for policy in policies)
    }
    if missing:
        raise KeyError(f"Stage32 rows are missing requested policies in periods: {dict(list(missing.items())[:5])}")


def prior_policy_score(by_period, periods: Sequence[str], index: int, policy: str, *, window: int, min_history: int):
    train = list(periods[max(0, index - int(window)) : index])
    if len(train) < int(min_history):
        return None
    rows = [by_period[period][policy] for period in train]
    nets = [net_no5(row) for row in rows]
    hits = [int(need(row, "hits")) for row in rows]
    stake = sum(float(need(row, "stake")) for row in rows)
    roi = ratio(sum(nets), stake)
    hit4_rate = sum(hit >= 4 for hit in hits) / len(hits)
    dd_roi = ratio(max_drawdown(nets), stake)
    volatility = pstdev(nets) / max(1.0, mean(float(need(row, "stake")) for row in rows)) if len(nets) > 1 else 0.0
    score = 0.55 * roi + 0.30 * hit4_rate - 0.18 * dd_roi - 0.05 * volatility
    return {
        "policy": policy,
        "score": round(float(score), 6),
        "roi_no_hit5": roi,
        "hit4_plus_rate": round(float(hit4_rate), 6),
        "drawdown_roi": dd_roi,
        "volatility_roi": round(float(volatility), 6),
        "train_period_count": len(train),
        "first_train_period": train[0],
        "last_train_period": train[-1],
    }


def vote_blend(tickets: Sequence[Sequence[int]], ranked_policies: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    scores: dict[int, float] = {}
    policy_weight = {str(item["policy"]): 1.0 / (index + 1.0) for index, item in enumerate(ranked_policies)}
    for item, values in zip(ranked_policies, tickets):
        weight = policy_weight[str(item["policy"])]
        for position, number in enumerate(values):
            scores[int(number)] = scores.get(int(number), 0.0) + weight + 0.01 * (5 - position)
    return tuple(sorted(scores, key=lambda number: (-scores[number], number))[:20])


def ranked_policy_scores(args: Args, by_period, periods: Sequence[str], index: int) -> list[dict[str, Any]]:
    scored = [
        score
        for policy in args.policies
        if (score := prior_policy_score(by_period, periods, index, policy, window=args.window, min_history=args.min_history))
        is not None
    ]
    return sorted(
        scored,
        key=lambda item: (float(item["score"]), float(item["roi_no_hit5"]), float(item["hit4_plus_rate"])),
        reverse=True,
    )


def build_period_memory(by_period, period: str, selected: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    selected_tickets = [ticket(by_period[period][str(item["policy"])]) for item in selected[:2]]
    if len(selected_tickets) < 2:
        raise ValueError(f"Stage32 needs at least two selected tickets for period={period}")
    blend = vote_blend(selected_tickets, selected[:2])
    return [list(blend), list(selected_tickets[0]), list(selected_tickets[1])]


def build_memory(args: Args, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_period = group_by_period(rows)
    periods = ordered_periods(by_period)
    historical: dict[str, list[list[int]]] = {}
    decisions: list[dict[str, Any]] = []
    skipped: list[str] = []
    for index, period in enumerate(periods):
        ranked = ranked_policy_scores(args, by_period, periods, index)
        if len(ranked) < max(2, int(args.top_policy_count)):
            skipped.append(period)
            continue
        selected = ranked[: int(args.top_policy_count)]
        rankings = build_period_memory(by_period, period, selected)
        historical[period] = rankings
        decisions.append({"period": period, "ranked_policies": selected, "rankings": rankings})
    if not historical:
        raise ValueError("Stage32 produced no historical experiment-memory rankings")
    stage25 = stage25_decision(read_json(args.stage25_report)) if args.stage25_report else {}
    return payload(args=args, historical=historical, decisions=decisions, skipped=skipped, stage25=stage25)


def stage25_decision(report: Any) -> dict[str, Any]:
    if not isinstance(report, Mapping):
        raise TypeError(f"Stage25 report must be a mapping: {type(report).__name__}")
    raw = report.get("decision") if isinstance(report.get("decision"), Mapping) else report.get("recommendation")
    return dict(raw) if isinstance(raw, Mapping) else {}


def payload(**kwargs) -> dict[str, Any]:
    args = kwargs["args"]
    skipped = kwargs["skipped"]
    return {
        "stage": "stage32_lotterygpt_experiment_memory",
        "source_names": list(SOURCE_NAMES),
        "historical_rankings_by_period": kwargs["historical"],
        "current_rankings": current_memory(args),
        "metadata": metadata(args=args, skipped=skipped, historical=kwargs["historical"], stage25=kwargs["stage25"]),
        "decision_trace_tail": kwargs["decisions"][-20:],
    }


def metadata(**kwargs) -> dict[str, Any]:
    args = kwargs["args"]
    stage25 = kwargs["stage25"]
    return {
        "rows": str(args.rows),
        "stage25_report": str(args.stage25_report) if args.stage25_report else None,
        "stage25_selected_policy": stage25.get("selected_policy"),
        "stage25_regime": stage25.get("regime"),
        "policy_count": len(args.policies),
        "policies": list(args.policies),
        "window": args.window,
        "min_history": args.min_history,
        "top_policy_count": args.top_policy_count,
        "historical_period_count": len(kwargs["historical"]),
        "skipped_period_count": len(kwargs["skipped"]),
        "skipped_periods_head": kwargs["skipped"][:10],
        "leakage_guard": "Each period's memory ranking is selected using only prior settled periods.",
    }


def current_memory(args: Args) -> list[list[int]]:
    main = list(args.current_main_ticket)
    exploration = list(args.current_exploration_ticket)
    blend = list(vote_blend((main, exploration), ({"policy": "current_main"}, {"policy": "current_exploration"})))
    return [blend, main, exploration]


def markdown(payload_data: Mapping[str, Any]) -> str:
    meta = payload_data["metadata"]
    lines = ["# Stage32 LotteryGPT Experiment Memory", ""]
    lines.append(f"historical_period_count: `{meta['historical_period_count']}`")
    lines.append(f"skipped_period_count: `{meta['skipped_period_count']}`")
    lines.append(f"window: `{meta['window']}`, min_history: `{meta['min_history']}`")
    lines.extend(["", "## Current rankings", ""])
    for name, ranking in zip(payload_data["source_names"], payload_data["current_rankings"]):
        lines.append(f"- `{name}`: {' '.join(f'{int(n):02d}' for n in ranking)}")
    lines.extend(["", "## Tail decision trace", ""])
    for item in payload_data["decision_trace_tail"][-5:]:
        policies = ", ".join(f"{row['policy']}={row['score']}" for row in item["ranked_policies"][:3])
        lines.append(f"- `{item['period']}`: {policies}")
    return "\n".join(lines).rstrip() + "\n"


def parse_ticket(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.replace(" ", ",").split(",") if part.strip())
    if len(values) != 5 or len(set(values)) != 5:
        raise ValueError(f"ticket must contain five unique numbers: {raw}")
    return tuple(sorted(values))


def parse_policies(raw: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one policy is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--stage25-report", type=Path, default=DEFAULT_STAGE25_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--top-policy-count", type=int, default=3)
    parser.add_argument("--current-main-ticket", default="08,13,23,28,51")
    parser.add_argument("--current-exploration-ticket", default="13,14,28,51,71")
    ns = parser.parse_args(argv)
    if ns.window <= 0 or ns.min_history <= 0:
        raise ValueError("--window and --min-history must be positive")
    if ns.top_policy_count < 2:
        raise ValueError("--top-policy-count must be at least 2")
    return Args(
        rows=ns.rows,
        stage25_report=ns.stage25_report,
        output_dir=ns.output_dir,
        policies=parse_policies(ns.policies),
        window=int(ns.window),
        min_history=int(ns.min_history),
        top_policy_count=int(ns.top_policy_count),
        current_main_ticket=parse_ticket(ns.current_main_ticket),
        current_exploration_ticket=parse_ticket(ns.current_exploration_ticket),
    )


def run(args: Args) -> dict[str, Any]:
    rows = read_json(args.rows)
    if not isinstance(rows, list):
        raise TypeError(f"Stage24 rows must be a list, got {type(rows).__name__}")
    validate_rows(rows, args.policies)
    payload_data = build_memory(args, rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "stage32_lotterygpt_experiment_memory.json", payload_data)
    (args.output_dir / "stage32_lotterygpt_experiment_memory_summary.md").write_text(markdown(payload_data), encoding="utf-8")
    print(json.dumps(payload_data, ensure_ascii=False, indent=2, sort_keys=True))
    return payload_data


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
