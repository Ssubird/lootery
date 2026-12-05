"""Stage37: calibration audit + conformal abstain gate.

Stage36 v3 confirmed the 10-policy basis caps the verifier. Stage33b
confirmed the base ranking is the deeper ceiling. Stage37 attacks a
different lever: **abstain on bad days**.

Each ticket comes with `features.prob_ge4` (probability of `>= 4` hits
under the policy's internal calibration). If `prob_ge4` is poorly calibrated
- the predicted probability does not match the realized hit-rate over a
recent window - we have no business playing that period.

The gate works as follows:

```text
for each evaluated period P:
    select policy via simple rolling rule (same set as Stage25):
        best policy on last `calibration_window` periods by `roi_without_hit5`.

    compute rolling Brier(prob_ge4, hit4_indicator) over the same window
    for that policy. Also compute mean predicted prob_ge4 over the window.

    abstain if:
        rolling_brier   > brier_max     (calibration is too noisy)
        OR mean_prob_ge4 < confidence_min (the policy itself is unsure)
        OR realized hit4-rate < realized_min (recent realised rate is bad)
```

Played periods accrue `gross_prize - stake`. Abstained periods accrue `0`
(stake saved). We compare gated vs unconditional metrics on last60 / 120 /
240 windows and sweep the three thresholds to find a useful operating point.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.roi import BASE_STAKE

DEFAULT_POLICY_ROWS = (
    ROOT
    / "reports"
    / "experiments"
    / "v34_adaptive_policy_sweep_20260517"
    / "stage24_xuan5_policy_rows.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "reports"
    / "experiments"
    / "v52_calibration_conformal_gate_20260519"
)
DEFAULT_CALIBRATION_WINDOW = 60
DEFAULT_MIN_HISTORY = 40
BASELINE_POLICIES = ("raw_top5", "top3_fill2", "hit4_stable", "front8_top5", "top4_fill1")
DEFAULT_BRIER_GRID = (0.04, 0.06, 0.08, 0.10, 0.15)
DEFAULT_CONFIDENCE_GRID = (0.0, 0.02, 0.04, 0.06)
DEFAULT_REALIZED_GRID = (0.0, 0.02, 0.04, 0.08)
LAST_WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage37Config:
    policy_rows: Path
    output_dir: Path
    calibration_window: int
    min_history: int
    multiplier: int
    brier_grid: tuple[float, ...]
    confidence_grid: tuple[float, ...]
    realized_grid: tuple[float, ...]


def run(config: Stage37Config) -> dict[str, Any]:
    rows = load_rows(config.policy_rows)
    periods = sorted({str(row["period"]) for row in rows}, key=int)
    by_period = group_by_period(rows)
    policy_history = build_policy_history(periods, by_period)
    selections = adaptive_selection(periods, policy_history, config)
    calibration_diag = calibration_diagnostics(policy_history)
    variants = []
    for brier_max, confidence_min, realized_min in product(
        config.brier_grid,
        config.confidence_grid,
        config.realized_grid,
    ):
        variants.append(
            evaluate_variant(
                selections=selections,
                policy_history=policy_history,
                brier_max=brier_max,
                confidence_min=confidence_min,
                realized_min=realized_min,
                multiplier=config.multiplier,
                calibration_window=config.calibration_window,
                min_history=config.min_history,
            )
        )
    baseline = baseline_metrics(selections, policy_history, config.multiplier)
    ranked = sorted(variants, key=variant_sort_key, reverse=True)
    payload = {
        "stage": "stage37_calibration_conformal_gate",
        "config": report_config(config),
        "calibration_diagnostics": calibration_diag,
        "baseline_metrics": baseline,
        "variants": ranked,
        "winner": variant_to_winner(ranked[0], baseline) if ranked else None,
    }
    write_outputs(payload, config.output_dir)
    return payload


def load_rows(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, list):
        raise TypeError(f"expected list at {path}")
    return data


def group_by_period(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["period"]), {})[str(row["policy"])] = dict(row)
    return grouped


def build_policy_history(
    periods: Sequence[str],
    by_period: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    history: dict[str, list[dict[str, Any]]] = {}
    for period in periods:
        for policy, row in by_period[period].items():
            history.setdefault(policy, []).append(
                {
                    "period": period,
                    "policy": policy,
                    "ticket": list(row["ticket"]),
                    "hits": int(row["hits"]),
                    "stake": float(row.get("stake", BASE_STAKE)),
                    "gross_prize": float(row.get("gross_prize", 0.0)),
                    "net_profit": float(row.get("net_profit", 0.0)),
                    "prob_ge4": float((row.get("features") or {}).get("prob_ge4", 0.0)),
                    "prob_hit5": float((row.get("features") or {}).get("prob_hit5", 0.0)),
                    "hit4_indicator": 1.0 if int(row["hits"]) >= 4 else 0.0,
                }
            )
    return history


def adaptive_selection(
    periods: Sequence[str],
    policy_history: Mapping[str, Sequence[Mapping[str, Any]]],
    config: Stage37Config,
) -> list[dict[str, Any]]:
    period_to_index = {period: idx for idx, period in enumerate(periods)}
    selections: list[dict[str, Any]] = []
    for idx, period in enumerate(periods):
        if idx < config.min_history:
            continue
        window_periods = set(periods[max(0, idx - int(config.calibration_window)) : idx])
        best_policy = pick_best_policy(window_periods, policy_history)
        if best_policy is None:
            continue
        selections.append(
            {
                "period": period,
                "selected_policy": best_policy,
                "index": idx,
                "window_periods": sorted(window_periods, key=int),
            }
        )
    return selections


def pick_best_policy(
    window_periods: set[str],
    policy_history: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str | None:
    best_policy = None
    best_score = -1e18
    for policy in BASELINE_POLICIES:
        rows = [row for row in policy_history.get(policy, ()) if row["period"] in window_periods]
        if not rows:
            continue
        score = sum(row["net_profit"] - (row["gross_prize"] if int(row["hits"]) == 5 else 0.0) for row in rows)
        if score > best_score:
            best_score = score
            best_policy = policy
    return best_policy


def evaluate_variant(
    *,
    selections: Sequence[Mapping[str, Any]],
    policy_history: Mapping[str, Sequence[Mapping[str, Any]]],
    brier_max: float,
    confidence_min: float,
    realized_min: float,
    multiplier: int,
    calibration_window: int,
    min_history: int,
) -> dict[str, Any]:
    rows = []
    abstained_count = 0
    for entry in selections:
        period = entry["period"]
        policy = entry["selected_policy"]
        window = set(entry["window_periods"])
        policy_rows = [row for row in policy_history[policy] if row["period"] in window]
        if not policy_rows:
            continue
        brier = brier_score(policy_rows)
        confidence = mean_prob_ge4(policy_rows)
        realized = realized_hit4_rate(policy_rows)
        abstain = (
            brier > float(brier_max)
            or confidence < float(confidence_min)
            or realized < float(realized_min)
        )
        current_rows = [row for row in policy_history[policy] if row["period"] == period]
        if not current_rows:
            continue
        current = current_rows[0]
        stake = float(current["stake"]) * (0 if abstain else 1)
        gross = float(current["gross_prize"]) * (0 if abstain else 1)
        net = gross - stake
        if abstain:
            abstained_count += 1
        rows.append(
            {
                "period": period,
                "selected_policy": policy,
                "abstain": bool(abstain),
                "brier": round(float(brier), 6),
                "confidence": round(float(confidence), 6),
                "realized": round(float(realized), 6),
                "hits": int(current["hits"]),
                "stake": stake,
                "gross_prize": gross,
                "net_profit": net,
            }
        )
    full_metrics = window_metrics(rows)
    by_window = {f"last{window}": window_metrics(rows[-int(window):]) for window in LAST_WINDOWS}
    return {
        "brier_max": float(brier_max),
        "confidence_min": float(confidence_min),
        "realized_min": float(realized_min),
        "abstain_count": int(abstained_count),
        "abstain_rate": round(abstained_count / max(1, len(rows)), 6),
        "full": full_metrics,
        **by_window,
    }


def brier_score(rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        return 1.0
    return sum((float(row["prob_ge4"]) - float(row["hit4_indicator"])) ** 2 for row in rows) / len(rows)


def mean_prob_ge4(rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(float(row["prob_ge4"]) for row in rows) / len(rows)


def realized_hit4_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(float(row["hit4_indicator"]) for row in rows) / len(rows)


def window_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "period_count": 0,
            "played_count": 0,
            "hit4_count": 0,
            "hit5_count": 0,
            "total_stake": 0.0,
            "total_net": 0.0,
            "roi_without_hit5": 0.0,
            "max_drawdown": 0.0,
        }
    played_rows = [row for row in rows if not row["abstain"]]
    hits = [int(row["hits"]) for row in played_rows]
    stakes = [float(row["stake"]) for row in played_rows]
    nets = [float(row["net_profit"]) for row in rows]
    gross_no5 = [
        float(row["gross_prize"]) if int(row["hits"]) != 5 else 0.0
        for row in played_rows
    ]
    total_stake = sum(stakes)
    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0
    for net in nets:
        cumulative += net
        if cumulative > peak:
            peak = cumulative
        max_dd = max(max_dd, peak - cumulative)
    return {
        "period_count": n,
        "played_count": len(played_rows),
        "hit4_count": int(sum(1 for value in hits if value >= 4)),
        "hit5_count": int(sum(1 for value in hits if value >= 5)),
        "total_stake": round(total_stake, 4),
        "total_net": round(sum(nets), 4),
        "roi_without_hit5": round(
            (sum(gross_no5) - total_stake) / total_stake, 6
        ) if total_stake else 0.0,
        "max_drawdown": round(max_dd, 4),
    }


def baseline_metrics(
    selections: Sequence[Mapping[str, Any]],
    policy_history: Mapping[str, Sequence[Mapping[str, Any]]],
    multiplier: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for entry in selections:
        period = entry["period"]
        policy = entry["selected_policy"]
        current_rows = [row for row in policy_history[policy] if row["period"] == period]
        if not current_rows:
            continue
        current = current_rows[0]
        rows.append(
            {
                "period": period,
                "selected_policy": policy,
                "abstain": False,
                "hits": int(current["hits"]),
                "stake": float(current["stake"]),
                "gross_prize": float(current["gross_prize"]),
                "net_profit": float(current["net_profit"]),
            }
        )
    return {
        "full": window_metrics(rows),
        **{f"last{window}": window_metrics(rows[-int(window):]) for window in LAST_WINDOWS},
    }


def calibration_diagnostics(
    policy_history: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for policy, rows in policy_history.items():
        diagnostics[policy] = {
            "period_count": len(rows),
            "predicted_mean_prob_ge4": round(mean_prob_ge4(rows), 6),
            "realized_hit4_rate": round(realized_hit4_rate(rows), 6),
            "brier_score": round(brier_score(rows), 6),
            "calibration_gap": round(
                float(realized_hit4_rate(rows)) - float(mean_prob_ge4(rows)), 6
            ),
        }
    return diagnostics


def variant_sort_key(variant: Mapping[str, Any]) -> tuple[float, float, float]:
    last120 = variant.get("last120", {})
    last60 = variant.get("last60", {})
    min_played_threshold = 30
    last120_played = int(last120.get("played_count", 0))
    last60_played = int(last60.get("played_count", 0))
    if last120_played < min_played_threshold or last60_played < min_played_threshold // 2:
        return (-1e9, -1e9, -1e9)
    return (
        float(last120.get("roi_without_hit5", -1.0)),
        float(last60.get("roi_without_hit5", -1.0)),
        -float(last120.get("max_drawdown", 1e9)),
    )


def variant_to_winner(variant: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    last120 = variant.get("last120", {})
    base_last120 = baseline.get("last120", {})
    return {
        "brier_max": variant["brier_max"],
        "confidence_min": variant["confidence_min"],
        "realized_min": variant["realized_min"],
        "abstain_rate": variant["abstain_rate"],
        "last120_roi_no5": last120.get("roi_without_hit5"),
        "baseline_last120_roi_no5": base_last120.get("roi_without_hit5"),
        "delta_roi_no5_last120": round(
            float(last120.get("roi_without_hit5", 0.0))
            - float(base_last120.get("roi_without_hit5", 0.0)),
            6,
        ),
        "last120_dd": last120.get("max_drawdown"),
        "baseline_last120_dd": base_last120.get("max_drawdown"),
        "delta_dd_last120": round(
            float(last120.get("max_drawdown", 0.0))
            - float(base_last120.get("max_drawdown", 0.0)),
            4,
        ),
        "recommendation": (
            "promote_gate"
            if float(last120.get("roi_without_hit5", 0.0))
            > float(base_last120.get("roi_without_hit5", 0.0))
            and float(last120.get("max_drawdown", 0.0))
            <= float(base_last120.get("max_drawdown", 0.0))
            else "hold"
        ),
    }


def report_config(config: Stage37Config) -> dict[str, Any]:
    return {
        "policy_rows": str(config.policy_rows),
        "output_dir": str(config.output_dir),
        "calibration_window": int(config.calibration_window),
        "min_history": int(config.min_history),
        "multiplier": int(config.multiplier),
        "brier_grid": list(config.brier_grid),
        "confidence_grid": list(config.confidence_grid),
        "realized_grid": list(config.realized_grid),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage37_calibration_conformal_gate_report.json", dict(payload))
    (output_dir / "stage37_calibration_conformal_gate_summary.md").write_text(
        markdown_report(payload), encoding="utf-8"
    )


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage37 calibration + conformal gate", ""]
    lines.append("## Policy-level calibration diagnostics")
    lines.append("")
    lines.append("| policy | n | mean prob_ge4 | realized hit4 rate | Brier | gap |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    diag = payload["calibration_diagnostics"]
    for policy, row in sorted(diag.items()):
        lines.append(
            f"| {policy} | {row['period_count']} | {row['predicted_mean_prob_ge4']} | "
            f"{row['realized_hit4_rate']} | {row['brier_score']} | {row['calibration_gap']} |"
        )
    base = payload["baseline_metrics"]
    lines.extend(["", "## Baseline (no gate, rolling-best policy)", ""])
    lines.append("| window | played | hit4 | hit5 | ROI no5 | DD | total stake | total net |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for window_name in ("full", "last60", "last120", "last240"):
        row = base[window_name]
        lines.append(metric_md(window_name, row))
    lines.extend(["", "## Gate variants ranked by last120 ROI no5", ""])
    lines.append("| brier_max | conf_min | real_min | abstain_rate | last120 ROI no5 | last120 DD | hit4 | hit5 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for variant in payload["variants"][:12]:
        last120 = variant.get("last120", {})
        lines.append(
            f"| {variant['brier_max']} | {variant['confidence_min']} | "
            f"{variant['realized_min']} | {variant['abstain_rate']} | "
            f"{last120.get('roi_without_hit5', 0.0)} | {last120.get('max_drawdown', 0.0)} | "
            f"{last120.get('hit4_count', 0)} | {last120.get('hit5_count', 0)} |"
        )
    winner = payload.get("winner") or {}
    lines.extend(["", "## Winner", ""])
    for key in (
        "brier_max",
        "confidence_min",
        "realized_min",
        "abstain_rate",
        "last120_roi_no5",
        "baseline_last120_roi_no5",
        "delta_roi_no5_last120",
        "last120_dd",
        "baseline_last120_dd",
        "delta_dd_last120",
        "recommendation",
    ):
        lines.append(f"- {key}: `{winner.get(key)}`")
    return "\n".join(lines) + "\n"


def metric_md(window: str, row: Mapping[str, Any]) -> str:
    return (
        f"| {window} | {row['played_count']} | {row['hit4_count']} | {row['hit5_count']} | "
        f"{row['roi_without_hit5']} | {row['max_drawdown']} | {row['total_stake']} | "
        f"{row['total_net']} |"
    )


def parse_args(argv: list[str] | None = None) -> Stage37Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-rows", type=Path, default=DEFAULT_POLICY_ROWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--calibration-window", type=int, default=DEFAULT_CALIBRATION_WINDOW)
    parser.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--brier-grid", default=",".join(f"{g:.2f}" for g in DEFAULT_BRIER_GRID))
    parser.add_argument("--confidence-grid", default=",".join(f"{g:.2f}" for g in DEFAULT_CONFIDENCE_GRID))
    parser.add_argument("--realized-grid", default=",".join(f"{g:.2f}" for g in DEFAULT_REALIZED_GRID))
    args = parser.parse_args(argv)
    return Stage37Config(
        policy_rows=args.policy_rows,
        output_dir=args.output_dir,
        calibration_window=args.calibration_window,
        min_history=args.min_history,
        multiplier=args.multiplier,
        brier_grid=parse_floats(args.brier_grid),
        confidence_grid=parse_floats(args.confidence_grid),
        realized_grid=parse_floats(args.realized_grid),
    )


def parse_floats(raw: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one value required")
    return values


def main(argv: list[str] | None = None) -> int:
    payload = run(parse_args(argv))
    summary = {
        "winner": payload.get("winner"),
        "baseline_last120": payload["baseline_metrics"].get("last120"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
