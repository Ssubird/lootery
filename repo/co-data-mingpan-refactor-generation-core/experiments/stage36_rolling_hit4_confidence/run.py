"""Stage36: rolling hit4+ confidence and five-period success cadence.

This experiment formalizes the practical target discussed after Stage34/35:

    "In every 5-period cadence, get at least one hit4+ period."

It is rows-only by default and consumes the Stage24 xuan5 policy row cache.
It does not rebuild LotteryGPT candidates and it does not promote a policy by
ROI alone. It reports two complementary metrics:

1. rolling5_hit4plus_rate
   Overlapping windows: useful for operational cadence / visualization.
2. block5_hit4plus_rate
   Non-overlapping blocks: lower sample count, but better for confidence bounds
   because windows do not share periods.

The confidence bound uses a Wilson lower interval for the non-overlapping block
success rate. Hypergeometric random-ticket baselines are included for context.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

from co_data_mingpan.constants import KENO8_DRAW_SIZE, KENO8_MAX_NUMBER, PICK5_SIZE

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517" / "stage24_xuan5_policy_rows.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v47_rolling_hit4_confidence_20260518"
DEFAULT_POLICIES = (
    "top3_fill2",
    "raw_top5",
    "front8_top5",
    "poisson_ev",
    "hit4_stable",
    "anti_false_positive",
    "consensus_ticket",
    "top4_fill1",
)
DEFAULT_CADENCE = 5
DEFAULT_CONFIDENCE_Z = 1.64
HIT4PLUS_MIN_HITS = 4
TOP_PRIZE_HITS = 5
PROMOTION_MIN_WILSON_LOWER = 0.20
PROMOTION_WILSON_MARGIN = 0.05
PROMOTION_MIN_ROI_NO_HIT5 = -0.10
SCORE_WILSON60_WEIGHT = 0.40
SCORE_ROLLING60_WEIGHT = 0.25
SCORE_WILSON120_WEIGHT = 0.15
SCORE_HIT4PLUS_RATE_WEIGHT = 0.12
SCORE_ROI_WEIGHT = 0.08
SCORE_DROUGHT_PENALTY = 0.05
DROUGHT_SCALE = 10.0


@dataclass(frozen=True)
class Args:
    rows: Path
    output_dir: Path
    policies: tuple[str, ...]
    recent_windows: tuple[int, ...]
    cadence: int
    confidence_z: float
    main_policy: str
    exploration_policy: str


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"required Stage36 input does not exist: {path}")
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


def net_no5(row: Mapping[str, Any]) -> float:
    return float(need(row, "gross_prize")) - float(need(row, "hit5_gross")) - float(need(row, "stake"))


def stake(row: Mapping[str, Any]) -> float:
    return float(need(row, "stake"))


def ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return round(float(numerator) / float(denominator), 6)


def max_drawdown(values: Iterable[float]) -> float:
    equity = peak = worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), 6)


def wilson_lower(successes: int, trials: int, z: float) -> float:
    if trials <= 0:
        return 0.0
    phat = successes / trials
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / trials
    center = phat + z2 / (2.0 * trials)
    radius = float(z) * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * trials)) / trials)
    return round(max(0.0, (center - radius) / denom), 6)


def hypergeometric_hit4plus() -> dict[str, float]:
    misses = KENO8_MAX_NUMBER - KENO8_DRAW_SIZE
    total = math.comb(KENO8_MAX_NUMBER, PICK5_SIZE)
    hit4 = math.comb(KENO8_DRAW_SIZE, HIT4PLUS_MIN_HITS) * math.comb(misses, 1) / total
    hit5 = math.comb(KENO8_DRAW_SIZE, TOP_PRIZE_HITS) / total
    hit4plus = hit4 + hit5
    return {
        "single_ticket_hit4": round(float(hit4), 10),
        "single_ticket_hit5": round(float(hit5), 10),
        "single_ticket_hit4plus": round(float(hit4plus), 10),
        "random_cadence5_at_least_one_hit4plus": round(float(1.0 - (1.0 - hit4plus) ** DEFAULT_CADENCE), 10),
    }


def group_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(need(row, "policy")), []).append(row)
    for values in grouped.values():
        values.sort(key=lambda row: period_key(str(need(row, "period"))))
    return grouped


def validate_rows(rows: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> None:
    if not rows:
        raise ValueError("Stage36 rows input is empty")
    required = {"period", "policy", "stake", "gross_prize", "hit5_gross", "hits"}
    missing = [sorted(required - set(row)) for row in rows[:20] if required - set(row)]
    if missing:
        raise KeyError(f"rows are missing required keys: {missing[:3]}")
    grouped = group_by_policy(rows)
    missing_policies = [policy for policy in policies if policy not in grouped]
    if missing_policies:
        raise KeyError(f"requested policies missing from rows: {missing_policies}")


def hit4plus_flags(rows: Sequence[Mapping[str, Any]]) -> list[int]:
    return [1 if int(need(row, "hits")) >= HIT4PLUS_MIN_HITS else 0 for row in rows]


def rolling_cadence(flags: Sequence[int], cadence: int) -> list[int]:
    if len(flags) < cadence:
        return []
    return [1 if any(flags[index : index + cadence]) else 0 for index in range(0, len(flags) - cadence + 1)]


def non_overlapping_blocks(flags: Sequence[int], cadence: int) -> list[int]:
    blocks = [flags[index : index + cadence] for index in range(0, len(flags), cadence)]
    return [1 if any(block) else 0 for block in blocks if len(block) == cadence]


def last_rows(rows: Sequence[Mapping[str, Any]], window: int) -> list[Mapping[str, Any]]:
    if len(rows) < window:
        raise ValueError(f"policy has only {len(rows)} rows; cannot evaluate last{window}")
    return list(rows[-window:])


def basic_metric(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    nets = [net_no5(row) for row in rows]
    stakes = [stake(row) for row in rows]
    hits = [int(need(row, "hits")) for row in rows]
    total_stake = sum(stakes)
    return {
        "period_count": len(rows),
        "first_period": str(need(rows[0], "period")),
        "last_period": str(need(rows[-1], "period")),
        "roi_no_hit5": ratio(sum(nets), total_stake),
        "hit4plus_periods": sum(hit >= HIT4PLUS_MIN_HITS for hit in hits),
        "hit4plus_rate": round(sum(hit >= HIT4PLUS_MIN_HITS for hit in hits) / len(rows), 6),
        "hit5_periods": sum(hit == TOP_PRIZE_HITS for hit in hits),
        "avg_hits": round(float(mean(hits)), 6),
        "max_drawdown_no_hit5": max_drawdown(nets),
        "std_net_no_hit5": round(float(pstdev(nets)), 6) if len(nets) > 1 else 0.0,
    }


def cadence_metric(rows: Sequence[Mapping[str, Any]], *, cadence: int, z: float) -> dict[str, Any]:
    flags = hit4plus_flags(rows)
    roll = rolling_cadence(flags, cadence)
    blocks = non_overlapping_blocks(flags, cadence)
    block_success = sum(blocks)
    block_count = len(blocks)
    rolling_success = sum(roll)
    rolling_count = len(roll)
    per_period_p = sum(flags) / len(flags) if flags else 0.0
    implied_independent_cadence = 1.0 - (1.0 - per_period_p) ** cadence
    return {
        "cadence": cadence,
        "period_count": len(rows),
        "per_period_hit4plus_rate": round(float(per_period_p), 6),
        "implied_independent_cadence_success_rate": round(float(implied_independent_cadence), 6),
        "rolling_window_count": rolling_count,
        "rolling_success_count": rolling_success,
        "rolling_success_rate": ratio(rolling_success, rolling_count) if rolling_count else 0.0,
        "block_count": block_count,
        "block_success_count": block_success,
        "block_success_rate": ratio(block_success, block_count) if block_count else 0.0,
        "block_success_wilson_lower": wilson_lower(block_success, block_count, z),
        "longest_hit4plus_drought": longest_zero_run(flags),
    }


def longest_zero_run(flags: Sequence[int]) -> int:
    longest = current = 0
    for flag in flags:
        if int(flag):
            current = 0
            continue
        current += 1
        longest = max(longest, current)
    return int(longest)


def policy_window_report(rows: Sequence[Mapping[str, Any]], args: Args) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for window in args.recent_windows:
        scoped = last_rows(rows, window)
        windows[f"last{window}"] = {
            "basic": basic_metric(scoped),
            "cadence": cadence_metric(scoped, cadence=args.cadence, z=args.confidence_z),
        }
    return {
        "period_count": len(rows),
        "first_period": str(need(rows[0], "period")),
        "last_period": str(need(rows[-1], "period")),
        "all": {"basic": basic_metric(rows), "cadence": cadence_metric(rows, cadence=args.cadence, z=args.confidence_z)},
        "windows": windows,
    }


def cadence_score(policy_report: Mapping[str, Any]) -> float:
    w60 = policy_report["windows"].get("last60") or policy_report["all"]
    w120 = policy_report["windows"].get("last120") or policy_report["all"]
    c60 = w60["cadence"]
    c120 = w120["cadence"]
    b60 = w60["basic"]
    score = (
        SCORE_WILSON60_WEIGHT * float(c60["block_success_wilson_lower"])
        + SCORE_ROLLING60_WEIGHT * float(c60["rolling_success_rate"])
        + SCORE_WILSON120_WEIGHT * float(c120["block_success_wilson_lower"])
        + SCORE_HIT4PLUS_RATE_WEIGHT * float(b60["hit4plus_rate"])
        + SCORE_ROI_WEIGHT * float(b60["roi_no_hit5"])
        - SCORE_DROUGHT_PENALTY * float(c60["longest_hit4plus_drought"]) / DROUGHT_SCALE
    )
    return round(float(score), 6)


def ranking(policy_reports: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for policy, report in policy_reports.items():
        w60 = report["windows"].get("last60") or report["all"]
        w120 = report["windows"].get("last120") or report["all"]
        rows.append(
            {
                "policy": policy,
                "cadence_confidence_score": cadence_score(report),
                "last60_rolling5_rate": w60["cadence"]["rolling_success_rate"],
                "last60_block5_rate": w60["cadence"]["block_success_rate"],
                "last60_block5_wilson_lower": w60["cadence"]["block_success_wilson_lower"],
                "last60_hit4plus": w60["basic"]["hit4plus_periods"],
                "last60_drought": w60["cadence"]["longest_hit4plus_drought"],
                "last120_block5_wilson_lower": w120["cadence"]["block_success_wilson_lower"],
                "last60_roi_no_hit5": w60["basic"]["roi_no_hit5"],
            }
        )
    return sorted(rows, key=lambda row: (row["cadence_confidence_score"], row["last60_block5_wilson_lower"], row["last60_hit4plus"]), reverse=True)


def recommendation(ranked: Sequence[Mapping[str, Any]], args: Args) -> dict[str, Any]:
    top = ranked[0]
    main = next((row for row in ranked if row["policy"] == args.main_policy), None)
    exploration = next((row for row in ranked if row["policy"] == args.exploration_policy), None)
    promote = False
    reason = "keep_main_policy_until_cadence_confidence_improves"
    if top["policy"] != args.main_policy:
        promote = bool(
            float(top["last60_block5_wilson_lower"]) >= PROMOTION_MIN_WILSON_LOWER
            and float(top["last60_block5_wilson_lower"]) > float(main["last60_block5_wilson_lower"] if main else 0.0) + PROMOTION_WILSON_MARGIN
            and float(top["last60_roi_no_hit5"]) >= PROMOTION_MIN_ROI_NO_HIT5
        )
        reason = "candidate_policy_has_stronger_rolling5_confidence" if promote else reason
    return {
        "selected_policy": str(top["policy"]) if promote else args.main_policy,
        "exploration_policy": args.exploration_policy,
        "cadence_winner": str(top["policy"]),
        "promote_cadence_winner": promote,
        "reason": reason,
        "main_policy_snapshot": main,
        "exploration_policy_snapshot": exploration,
    }


def build_payload(args: Args) -> dict[str, Any]:
    rows = read_json(args.rows)
    if not isinstance(rows, list):
        raise TypeError(f"rows must be a list, got {type(rows).__name__}")
    validate_rows(rows, args.policies)
    by_policy = group_by_policy(rows)
    reports = {policy: policy_window_report(by_policy[policy], args) for policy in args.policies}
    ranked = ranking(reports)
    return {
        "stage": "stage36_rolling_hit4_confidence",
        "inputs": {"rows": str(args.rows)},
        "config": {
            "policies": list(args.policies),
            "recent_windows": list(args.recent_windows),
            "cadence": args.cadence,
            "confidence_z": args.confidence_z,
            "main_policy": args.main_policy,
            "exploration_policy": args.exploration_policy,
        },
        "random_baseline": hypergeometric_hit4plus(),
        "policy_reports": reports,
        "ranking": ranked,
        "recommendation": recommendation(ranked, args),
        "interpretation": {
            "rolling5": "Operational cadence metric: overlapping windows; useful but statistically dependent.",
            "block5": "Confidence metric: non-overlapping 5-period blocks with Wilson lower bound.",
            "promotion_rule": "Do not promote a cadence winner unless its lower bound beats the current main policy and no-hit5 risk is acceptable.",
        },
    }


def markdown(payload: Mapping[str, Any]) -> str:
    rec = payload["recommendation"]
    lines = ["# Stage36 Rolling Hit4+ Confidence", ""]
    lines.append(f"selected_policy: `{rec['selected_policy']}`")
    lines.append(f"cadence_winner: `{rec['cadence_winner']}`")
    lines.append(f"promote_cadence_winner: `{rec['promote_cadence_winner']}`")
    lines.append(f"reason: `{rec['reason']}`")
    lines.extend(["", "## Random baseline", ""])
    rb = payload["random_baseline"]
    lines.append(f"random single-ticket hit4+ probability: `{rb['single_ticket_hit4plus']}`")
    lines.append(f"random 5-period at-least-one hit4+ probability: `{rb['random_cadence5_at_least_one_hit4plus']}`")
    lines.extend(["", "## Policy cadence ranking", ""])
    lines.append("| rank | policy | score | l60 rolling5 | l60 block5 | l60 lower | l60 hit4+ | drought | l60 no5 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for index, row in enumerate(payload["ranking"], start=1):
        lines.append(
            f"| {index} | {row['policy']} | {row['cadence_confidence_score']} | {row['last60_rolling5_rate']} | "
            f"{row['last60_block5_rate']} | {row['last60_block5_wilson_lower']} | {row['last60_hit4plus']} | "
            f"{row['last60_drought']} | {row['last60_roi_no_hit5']} |"
        )
    lines.extend(["", "## Notes", ""])
    for value in payload["interpretation"].values():
        lines.append(f"- {value}")
    return "\n".join(lines).rstrip() + "\n"


def parse_policies(raw: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one policy is required")
    return values


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one integer is required")
    return values

def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--recent-windows", default="60,120,240")
    parser.add_argument("--cadence", type=int, default=DEFAULT_CADENCE)
    parser.add_argument("--confidence-z", type=float, default=DEFAULT_CONFIDENCE_Z, help="Wilson lower-bound z; 1.64 is about one-sided 95% / two-sided 90%.")
    parser.add_argument("--main-policy", default="top3_fill2")
    parser.add_argument("--exploration-policy", default="raw_top5")
    ns = parser.parse_args(argv)
    if ns.cadence <= 0:
        raise ValueError("--cadence must be positive")
    if ns.confidence_z <= 0:
        raise ValueError("--confidence-z must be positive")
    return Args(
        rows=ns.rows,
        output_dir=ns.output_dir,
        policies=parse_policies(ns.policies),
        recent_windows=parse_ints(ns.recent_windows),
        cadence=int(ns.cadence),
        confidence_z=float(ns.confidence_z),
        main_policy=str(ns.main_policy),
        exploration_policy=str(ns.exploration_policy),
    )


def run(args: Args) -> dict[str, Any]:
    payload = build_payload(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "stage36_rolling_hit4_confidence_report.json", payload)
    (args.output_dir / "stage36_rolling_hit4_confidence_summary.md").write_text(markdown(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload["recommendation"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
