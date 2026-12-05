"""Stage24: sweep rolling adaptive xuan5 selector configurations."""

from __future__ import annotations

import argparse
import importlib.util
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

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.adaptive_ticket_policy import (
    AdaptiveTicketPolicyConfig,
    adaptive_summary,
    build_adaptive_rows,
    choose_current_policy,
)
from co_data_mingpan.evaluation.deflated_sharpe import deflated_sharpe_ratio, probability_of_backtest_overfitting
from co_data_mingpan.evaluation.xuan5_ticket_policy import (
    actual_index,
    build_policy_decisions,
    current_xuan5_policy_tickets,
    evaluate_decision,
    score_table,
    summarize_rows,
)

STAGE22_PATH = ROOT / "experiments" / "stage22_xuan5_ticket_policy" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v34_adaptive_policy_sweep_20260517"
WINDOWS = (60, 120, 240)
SWEEP_CALIBRATION_WINDOWS = (30, 45, 60, 90, 120)
SWEEP_MIN_HISTORY = (20, 30, 40, 60)
SWEEP_MARGINS = (0.0, 0.5, 1.0, 2.0)
TOP_SELECTOR_COUNT = 20
DRAWDOWN_PENALTY = 0.0001
WINDOW_SCORE_WEIGHTS = (("last60", 0.45), ("last120", 0.35), ("last240", 0.20))
CANDIDATE_SETS = (
    ("front_controlled", ("raw_top5", "poisson_ev", "top3_fill2", "top4_fill1", "front8_top5")),
    (
        "stable_plus",
        (
            "raw_top5",
            "poisson_ev",
            "top3_fill2",
            "top4_fill1",
            "front8_top5",
            "hit4_stable",
            "anti_false_positive",
            "consensus_ticket",
        ),
    ),
    (
        "wide_all",
        (
            "raw_top5",
            "poisson_ev",
            "top3_fill2",
            "top4_fill1",
            "front8_top5",
            "hit4_stable",
            "anti_false_positive",
            "consensus_ticket",
            "anchor_spread",
            "neighbor_ticket",
        ),
    ),
)


@dataclass(frozen=True)
class Stage24Config:
    config_path: str
    output_dir: Path
    candidate_mode: str
    multiplier: int
    windows: tuple[int, ...]
    top_selectors: int
    stage22_calibration_window: int
    stage22_min_history: int


@dataclass(frozen=True)
class SelectorSpec:
    name: str
    candidate_set: str
    candidate_policies: tuple[str, ...]
    calibration_window: int
    min_history: int
    margin: float


def load_stage22():
    spec = importlib.util.spec_from_file_location("stage22_for_stage24", STAGE22_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Stage22 from {STAGE22_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage22_for_stage24"] = module
    spec.loader.exec_module(module)
    return module


def run(config: Stage24Config) -> dict[str, Any]:
    stage22 = load_stage22()
    stage22_config = build_stage22_config(stage22, config)
    events_by_name, current_by_name, diagnostics = stage22.build_enriched_candidates(stage22_config)
    policy_config = stage22.xuan5_config(stage22_config)
    decisions = build_policy_decisions(events_by_name, config=policy_config)
    rows = evaluated_rows(decisions, events_by_name=events_by_name, base_model=policy_config.base_model, multiplier=config.multiplier)
    current_tickets = current_tickets_by_policy(events_by_name, current_by_name, policy_config, config.multiplier)
    selector_rows = [evaluate_selector(spec, rows, current_tickets, config.windows) for spec in selector_specs()]
    selector_rows, overfit = attach_selector_overfit(selector_rows, rows)
    payload = build_payload(config, diagnostics, rows, selector_rows, overfit)
    write_outputs(payload, rows, config.output_dir)
    return payload


def build_stage22_config(stage22: Any, config: Stage24Config):
    args = [
        "--config",
        config.config_path,
        "--candidate-mode",
        config.candidate_mode,
        "--multiplier",
        str(config.multiplier),
        "--windows",
        ",".join(str(window) for window in config.windows),
        "--calibration-window",
        str(config.stage22_calibration_window),
        "--min-history",
        str(config.stage22_min_history),
        "--output-dir",
        str(config.output_dir / "_stage22_reference"),
    ]
    return stage22.parse_args(args)


def evaluated_rows(
    decisions: Sequence[Any],
    *,
    events_by_name: Mapping[str, Sequence[Any]],
    base_model: str,
    multiplier: int,
) -> list[dict[str, Any]]:
    actual = actual_index(events_by_name, base_model)
    return [evaluate_decision(decision, actual[decision.period], multiplier) for decision in decisions]


def current_tickets_by_policy(
    events_by_name: Mapping[str, Sequence[Any]],
    current_by_name: Mapping[str, Sequence[int]],
    policy_config: Any,
    multiplier: int,
) -> dict[str, dict[str, Any]]:
    tickets = current_xuan5_policy_tickets(events_by_name, current_by_name, config=policy_config, multiplier=multiplier)
    return {str(ticket["policy"]): dict(ticket) for ticket in tickets}


def selector_specs() -> tuple[SelectorSpec, ...]:
    specs = []
    for candidate_set, window, min_history, margin in product(
        CANDIDATE_SETS,
        SWEEP_CALIBRATION_WINDOWS,
        SWEEP_MIN_HISTORY,
        SWEEP_MARGINS,
    ):
        if min_history > window:
            continue
        set_name, policies = candidate_set
        specs.append(
            SelectorSpec(
                name=selector_name(set_name, window, min_history, margin),
                candidate_set=set_name,
                candidate_policies=tuple(policies),
                calibration_window=int(window),
                min_history=int(min_history),
                margin=float(margin),
            )
        )
    return tuple(specs)


def selector_name(candidate_set: str, calibration_window: int, min_history: int, margin: float) -> str:
    margin_token = str(float(margin)).replace(".", "p")
    return f"{candidate_set}_cw{calibration_window}_mh{min_history}_m{margin_token}"


def evaluate_selector(
    spec: SelectorSpec,
    rows: Sequence[Mapping[str, Any]],
    current_tickets: Mapping[str, Mapping[str, Any]],
    windows: Sequence[int],
) -> dict[str, Any]:
    config = selector_config(spec)
    selected = build_adaptive_rows(rows, config=config)
    metrics = {f"last{window}": selector_metric(selected, window, spec.name) for window in windows}
    current_policy = choose_current_policy(rows, config=config)
    return {
        "name": spec.name,
        "candidate_set": spec.candidate_set,
        "candidate_policies": list(spec.candidate_policies),
        "calibration_window": spec.calibration_window,
        "min_history": spec.min_history,
        "margin": spec.margin,
        "rank_score": rank_score(metrics),
        "metrics": metrics,
        "adaptive_summary": adaptive_summary(selected),
        "current_selection": current_selection(current_policy, current_tickets),
    }


def attach_selector_overfit(
    selector_rows: Sequence[Mapping[str, Any]],
    policy_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    returns = selector_returns(selector_rows, policy_rows)
    audit = selector_overfit_report(returns)
    stats = {row["name"]: row for row in audit["selector_rows"]}
    enriched = []
    for row in selector_rows:
        copy = dict(row)
        copy["overfit"] = stats[str(row["name"])]
        enriched.append(copy)
    public_audit = dict(audit)
    public_audit.pop("selector_rows")
    return enriched, public_audit


def selector_returns(
    selector_rows: Sequence[Mapping[str, Any]],
    policy_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[float]]:
    result = {}
    for row in selector_rows:
        config = AdaptiveTicketPolicyConfig(
            output_policy=str(row["name"]),
            candidate_policies=tuple(str(policy) for policy in row["candidate_policies"]),
            calibration_window=int(row["calibration_window"]),
            min_history=int(row["min_history"]),
            margin=float(row["margin"]),
        )
        result[str(row["name"])] = [net_no5(selected) for selected in build_adaptive_rows(policy_rows, config=config)]
    return result


def selector_overfit_report(returns_by_selector: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    names = tuple(sorted(returns_by_selector))
    if len(names) < 2:
        raise ValueError("Stage24 selector overfit audit needs at least two selectors")
    rows = [selector_overfit_row(name, returns_by_selector[name], len(names)) for name in names]
    return {
        "selector_count": len(names),
        "period_count": len(next(iter(returns_by_selector.values()))),
        "pbo": selector_pbo(returns_by_selector, names),
        "top_by_deflated_sharpe": sorted(rows, key=lambda row: row["deflated_sharpe"], reverse=True)[:TOP_SELECTOR_COUNT],
        "selector_rows": rows,
    }


def selector_overfit_row(name: str, values: Sequence[float], n_trials: int) -> dict[str, Any]:
    sharpe = sharpe_ratio(values)
    skewness = skew(values)
    kurtosis_value = kurtosis(values)
    return {
        "name": name,
        "sharpe": round(sharpe, 6),
        "skewness": round(skewness, 6),
        "kurtosis": round(kurtosis_value, 6),
        "deflated_sharpe": deflated_sharpe_ratio(
            sr_observed=sharpe,
            n_trials=n_trials,
            skewness=skewness,
            kurtosis=kurtosis_value,
            n_samples=len(values),
        ),
    }


def selector_pbo(returns_by_selector: Mapping[str, Sequence[float]], names: Sequence[str]) -> float:
    length = len(returns_by_selector[names[0]])
    half = length // 2
    if half == 0:
        raise ValueError("Stage24 selector PBO needs at least two periods")
    first = [[float(returns_by_selector[name][index]) for name in names] for index in range(half)]
    second = [[float(returns_by_selector[name][index]) for name in names] for index in range(length - half, length)]
    return probability_of_backtest_overfitting(first, second, n_partitions=16)


def net_no5(row: Mapping[str, Any]) -> float:
    return float(row["gross_prize"]) - float(row["hit5_gross"]) - float(row["stake"])


def sharpe_ratio(values: Sequence[float]) -> float:
    avg = sum(float(value) for value in values) / len(values)
    variance = sum((float(value) - avg) ** 2 for value in values) / len(values)
    std = variance**0.5
    return 0.0 if std == 0.0 else float(avg / std)


def skew(values: Sequence[float]) -> float:
    avg = sum(float(value) for value in values) / len(values)
    std = (sum((float(value) - avg) ** 2 for value in values) / len(values)) ** 0.5
    if std == 0.0:
        return 0.0
    return sum(((float(value) - avg) / std) ** 3 for value in values) / len(values)


def kurtosis(values: Sequence[float]) -> float:
    avg = sum(float(value) for value in values) / len(values)
    std = (sum((float(value) - avg) ** 2 for value in values) / len(values)) ** 0.5
    if std == 0.0:
        return 3.0
    return max(1.01, sum(((float(value) - avg) / std) ** 4 for value in values) / len(values))


def selector_config(spec: SelectorSpec) -> AdaptiveTicketPolicyConfig:
    return AdaptiveTicketPolicyConfig(
        output_policy=spec.name,
        candidate_policies=spec.candidate_policies,
        calibration_window=spec.calibration_window,
        min_history=spec.min_history,
        margin=spec.margin,
    )


def selector_metric(rows: Sequence[Mapping[str, Any]], window: int, policy: str) -> dict[str, Any]:
    scoped = recent_rows(rows, window)
    summary = summarize_rows(scoped)
    return dict(summary[policy])


def recent_rows(rows: Sequence[Mapping[str, Any]], window: int) -> list[Mapping[str, Any]]:
    periods = tuple(sorted({str(row["period"]) for row in rows}, key=int))[-int(window) :]
    keep = set(periods)
    return [row for row in rows if str(row["period"]) in keep]


def current_selection(current_policy: str, current_tickets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    selected = dict(current_tickets[current_policy])
    selected["selected_policy"] = current_policy
    return selected


def rank_score(metrics: Mapping[str, Mapping[str, Any]]) -> float:
    weighted_roi = sum(float(metrics[name]["roi_without_hit5"]) * weight for name, weight in WINDOW_SCORE_WEIGHTS)
    max_dd = max(float(row["max_drawdown"]) for row in metrics.values())
    return round(float(weighted_roi - DRAWDOWN_PENALTY * max_dd), 6)


def build_payload(
    config: Stage24Config,
    diagnostics: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    selector_rows: Sequence[Mapping[str, Any]],
    overfit: Mapping[str, Any],
) -> dict[str, Any]:
    ranked = sorted(selector_rows, key=selector_sort_key, reverse=True)
    return {
        "stage": "stage24_adaptive_policy_sweep",
        "config": report_config(config),
        "candidate_diagnostics": diagnostics,
        "baseline_reports": baseline_reports(rows, config.windows),
        "selector_overfit_audit": dict(overfit),
        "selector_count": len(ranked),
        "top_selectors": ranked[: int(config.top_selectors)],
        "best_by_window": best_by_window(ranked, config.windows, config.top_selectors),
        "current_policy_counts": current_policy_counts(ranked),
    }


def selector_sort_key(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    last120 = row["metrics"].get("last120", {})
    last240 = row["metrics"].get("last240", {})
    return (
        float(row["rank_score"]),
        float(last120.get("roi_without_hit5", 0.0)),
        float(last240.get("roi_without_hit5", 0.0)),
        -float(last240.get("max_drawdown", 0.0)),
    )


def baseline_reports(rows: Sequence[Mapping[str, Any]], windows: Sequence[int]) -> dict[str, Any]:
    reports = {}
    for window in windows:
        summary = summarize_rows(recent_rows(rows, window))
        reports[f"last{window}"] = {"summary": summary, "score_table": score_table(summary)}
    return reports


def best_by_window(
    ranked: Sequence[Mapping[str, Any]],
    windows: Sequence[int],
    top_count: int,
) -> dict[str, list[dict[str, Any]]]:
    result = {}
    for window in windows:
        key = f"last{window}"
        rows = sorted(ranked, key=lambda row: window_sort_key(row, key), reverse=True)
        result[key] = [selector_table_row(row, (key,)) for row in rows[: int(top_count)]]
    return result


def window_sort_key(row: Mapping[str, Any], window_key: str) -> tuple[float, int, float, float]:
    metric = row["metrics"][window_key]
    return (
        float(metric["roi_without_hit5"]),
        int(metric["hit4_periods"]),
        float(metric["roi"]),
        -float(metric["max_drawdown"]),
    )


def selector_table_row(row: Mapping[str, Any], windows: Sequence[str] = ("last60", "last120", "last240")) -> dict[str, Any]:
    result = {
        "name": row["name"],
        "candidate_set": row["candidate_set"],
        "calibration_window": row["calibration_window"],
        "min_history": row["min_history"],
        "margin": row["margin"],
        "rank_score": row["rank_score"],
        "current_policy": row["current_selection"]["selected_policy"],
        "selection_counts": row["adaptive_summary"]["selection_counts"],
    }
    if "overfit" in row:
        result["deflated_sharpe"] = row["overfit"]["deflated_sharpe"]
        result["sharpe"] = row["overfit"]["sharpe"]
    for window in windows:
        metric = row["metrics"][window]
        result[f"{window}_roi_no_hit5"] = metric["roi_without_hit5"]
        result[f"{window}_roi"] = metric["roi"]
        result[f"{window}_hit4"] = metric["hit4_periods"]
        result[f"{window}_dd"] = metric["max_drawdown"]
    return result


def current_policy_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        policy = str(row["current_selection"]["selected_policy"])
        counts[policy] = counts.get(policy, 0) + 1
    return dict(sorted(counts.items()))


def report_config(config: Stage24Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "candidate_mode": config.candidate_mode,
        "multiplier": config.multiplier,
        "windows": list(config.windows),
        "top_selectors": config.top_selectors,
        "stage22_calibration_window": config.stage22_calibration_window,
        "stage22_min_history": config.stage22_min_history,
        "sweep_calibration_windows": list(SWEEP_CALIBRATION_WINDOWS),
        "sweep_min_history": list(SWEEP_MIN_HISTORY),
        "sweep_margins": list(SWEEP_MARGINS),
        "candidate_sets": {name: list(policies) for name, policies in CANDIDATE_SETS},
        "rank_score_weights": dict(WINDOW_SCORE_WEIGHTS),
        "drawdown_penalty": DRAWDOWN_PENALTY,
    }


def write_outputs(payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage24_adaptive_policy_sweep_report.json", dict(payload))
    write_json(output_dir / "stage24_xuan5_policy_rows.json", list(rows))
    (output_dir / "stage24_adaptive_policy_sweep_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage24 Adaptive Policy Sweep", ""]
    lines.append(f"selector_count: `{payload['selector_count']}`")
    if payload.get("selector_overfit_audit"):
        lines.append(f"selector_pbo: `{payload['selector_overfit_audit']['pbo']}`")
    lines.extend(["", "## Top Selectors", ""])
    lines.append("| rank | name | current | score | DSR | l60 no5 | l120 no5 | l240 no5 | l240 DD | counts |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---|")
    for index, row in enumerate(payload["top_selectors"], start=1):
        lines.append(selector_md(index, selector_table_row(row)))
    lines.extend(["", "## Baseline Top", ""])
    for name, report in payload["baseline_reports"].items():
        lines.extend(["", f"### {name}", ""])
        lines.append("| rank | policy | ROI no5 | ROI | hit4 | DD |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for index, row in enumerate(report["score_table"][:8], start=1):
            lines.append(policy_md(index, row))
    return "\n".join(lines).rstrip() + "\n"


def selector_md(index: int, row: Mapping[str, Any]) -> str:
    counts = json.dumps(row["selection_counts"], ensure_ascii=False, separators=(",", ":"))
    return (
        f"| {index} | {row['name']} | {row['current_policy']} | {row['rank_score']} | "
        f"{row.get('deflated_sharpe', 'n/a')} | "
        f"{row['last60_roi_no_hit5']} | {row['last120_roi_no_hit5']} | {row['last240_roi_no_hit5']} | "
        f"{row['last240_dd']} | `{counts}` |"
    )


def policy_md(index: int, row: Mapping[str, Any]) -> str:
    return (
        f"| {index} | {row['policy']} | {row['roi_without_hit5']} | {row['roi']} | "
        f"{row['hit4_periods']} | {row['max_drawdown']} |"
    )


def parse_windows(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one window is required")
    return values


def parse_args(argv: list[str] | None = None) -> Stage24Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--top-selectors", type=int, default=TOP_SELECTOR_COUNT)
    parser.add_argument("--stage22-calibration-window", type=int, default=120)
    parser.add_argument("--stage22-min-history", type=int, default=40)
    args = parser.parse_args(argv)
    return Stage24Config(
        config_path=args.config,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        multiplier=args.multiplier,
        windows=parse_windows(args.windows),
        top_selectors=args.top_selectors,
        stage22_calibration_window=args.stage22_calibration_window,
        stage22_min_history=args.stage22_min_history,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
