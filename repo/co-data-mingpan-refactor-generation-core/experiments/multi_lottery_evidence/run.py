"""Multi-lottery evidence study: frequency, cost, and window stability.

This is deliberately separate from the production prediction ledger.  It
replays the deterministic play catalog on settled history and asks a narrower
question than "which numbers win": how much does extra coverage buy in payout
frequency, and how stable is that trade-off across windows?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.multi_lottery import backtest, history, plays  # noqa: E402
from co_data_mingpan.multi_lottery.specs import SPECS  # noqa: E402


LOTTERY_KEYS = ("ssq", "dlt", "7lc", "3d", "pl3", "pl5")
WINDOWS = (100, 300, 500)
DEFAULT_NULL_REPLICATES = 200
SIGNIFICANCE_ALPHA = 0.05
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _history_path(lottery: str) -> Path:
    return DATA_DIR / f"{lottery}_history.json"


def _load_history(lottery: str, minimum_rows: int) -> tuple[Path, list[dict[str, Any]]]:
    path = _history_path(lottery)
    if not path.exists():
        raise FileNotFoundError(f"missing settled history: {path}")
    rows = history.load_existing(path)
    if len(rows) < minimum_rows:
        raise ValueError(
            f"{lottery}: need at least {minimum_rows} settled rows, got {len(rows)}"
        )
    return path, rows


def _metric(config: Mapping[str, Any]) -> dict[str, Any]:
    periods = int(config["period_count"])
    stake = float(config["total_stake"])
    cost = stake / periods if periods else 0.0
    payout_rate = float(config["payout_rate"])
    return {
        "play": str(config["play"]),
        "mode": str(config["mode"]),
        "ticket_count_per_period": int(config["ticket_count_per_period"]),
        "period_count": periods,
        "cost_per_period": round(cost, 6),
        "payout_periods": int(config["payout_periods"]),
        "payout_rate": round(payout_rate, 6),
        "payout_rate_per_yuan": round(payout_rate / cost, 9) if cost else 0.0,
        "roi": float(config["roi"]),
        "total_stake": float(config["total_stake"]),
        "total_gross": float(config["total_gross"]),
        "best_period_net": float(config["best_period_net"]),
        "tier_distribution": dict(config.get("tier_distribution") or {}),
        "single_hit_dominated": bool(
            config["roi"] > 0 and int(config["payout_periods"]) <= 1
        ),
    }


def pareto_frontier(configs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated cost/frequency points.

    A point is dominated when another play costs no more and wins in at least
    as many periods, with one strict improvement.  ROI is reported but is not
    used to define this frequency-versus-cost frontier.
    """
    frontier = []
    for candidate in configs:
        dominated = any(
            _dominates(other, candidate) for other in configs if other is not candidate
        )
        if not dominated:
            frontier.append(dict(candidate))
    return sorted(
        frontier,
        key=lambda row: (row["cost_per_period"], -row["payout_rate"], row["play"]),
    )


def _dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    no_more_cost = float(left["cost_per_period"]) <= float(right["cost_per_period"])
    no_less_frequency = float(left["payout_rate"]) >= float(right["payout_rate"])
    strict = float(left["cost_per_period"]) < float(right["cost_per_period"]) or float(
        left["payout_rate"]
    ) > float(right["payout_rate"])
    return no_more_cost and no_less_frequency and strict


def select_balanced(frontier: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pick one cost-efficient frontier point for the compact report."""
    if not frontier:
        raise ValueError("cannot select from an empty Pareto frontier")
    return dict(
        max(
            frontier,
            key=lambda row: (
                row["payout_rate_per_yuan"],
                row["payout_rate"],
                -row["cost_per_period"],
            ),
        )
    )


def _window_result(
    lottery: str, rows: Sequence[dict[str, Any]], window: int
) -> dict[str, Any]:
    replay = backtest.run_lottery(
        lottery, rows, window=window, multiplier=1, null_top_n=0
    )
    configs = [_metric(config) for config in replay["configs"]]
    frontier = pareto_frontier(configs)
    selected = select_balanced(frontier)
    highest_frequency = max(
        configs,
        key=lambda row: (row["payout_rate"], -row["cost_per_period"], row["play"]),
    )
    return {
        "window": window,
        "config_count": len(configs),
        "configs": configs,
        "pareto_frontier": [row["play"] for row in frontier],
        "selected": selected["play"],
        "highest_frequency": highest_frequency["play"],
    }


def _by_play(window_result: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(row["play"]): row for row in window_result["configs"]}


def _stability(windows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    labels = set().union(*(_by_play(value) for value in windows.values()))
    flips = []
    for label in sorted(labels):
        values = {window: _by_play(windows[window]).get(label) for window in windows}
        roi_values = {
            window: (row["roi"] if row else None) for window, row in values.items()
        }
        for short, long in (("100", "300"), ("300", "500")):
            short_roi = roi_values.get(short)
            long_roi = roi_values.get(long)
            if (
                short_roi is not None
                and long_roi is not None
                and short_roi > 0
                and long_roi < 0
            ):
                flips.append(
                    {
                        "play": label,
                        "from_window": int(short),
                        "to_window": int(long),
                        "roi": roi_values,
                    }
                )
    return {
        "positive_roi_flips": flips,
        "single_hit_positive": [
            {
                "window": int(window),
                "play": row["play"],
                "roi": row["roi"],
                "payout_periods": row["payout_periods"],
            }
            for window, result in windows.items()
            for row in result["configs"]
            if row["single_hit_dominated"]
        ],
    }


def _null_result(
    lottery: str,
    rows: Sequence[dict[str, Any]],
    selected: str,
    window: int,
    replicates: int,
) -> dict[str, Any]:
    cfg = next(config for config in plays.plays_for(lottery) if config.play == selected)
    model = backtest.backtest_config(cfg, rows, window=window, multiplier=1)
    if model is None:
        raise ValueError(f"{lottery}/{selected}: no backtest result for null gate")
    gate = backtest.null_gate(
        cfg, rows, model["roi"], window=window, replicates=replicates, multiplier=1
    )
    if gate is None:
        raise ValueError(f"{lottery}/{selected}: null gate is not applicable")
    return {"play": selected, "window": window, "model_roi": model["roi"], **gate}


def _apply_familywise_null(
    reports: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not reports:
        return []
    threshold = SIGNIFICANCE_ALPHA / len(reports)
    output = []
    for report in reports:
        gate = dict(report["null_gate"])
        gate["familywise_alpha"] = round(threshold, 9)
        gate["familywise_pass"] = bool(float(gate["null_p_value"]) < threshold)
        output.append({**report, "null_gate": gate})
    return output


def run_experiment(
    *,
    lotteries: Sequence[str] = LOTTERY_KEYS,
    windows: Sequence[int] = WINDOWS,
    null_replicates: int = DEFAULT_NULL_REPLICATES,
) -> dict[str, Any]:
    if null_replicates <= 0:
        raise ValueError("null_replicates must be positive")
    if not windows or any(window <= 0 for window in windows):
        raise ValueError("windows must contain positive values")
    reports = []
    for lottery in lotteries:
        key = SPECS[lottery].key
        path, rows = _load_history(key, max(windows) + 1)
        window_results = {
            str(window): _window_result(key, rows, window) for window in windows
        }
        stability = _stability(window_results)
        chosen_window = "300" if "300" in window_results else str(windows[0])
        frozen_plan = window_results[chosen_window]["selected"]
        frozen_metrics = {
            window: _by_play(result)[frozen_plan]
            for window, result in window_results.items()
        }
        null = _null_result(key, rows, frozen_plan, int(chosen_window), null_replicates)
        reports.append(
            {
                "lottery": key,
                "lottery_name": SPECS[key].name,
                "history": {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "rows": len(rows),
                    "latest_period": str(rows[0]["period"]),
                },
                "windows": window_results,
                "frozen_plan": frozen_plan,
                "frozen_plan_window": int(chosen_window),
                "frozen_plan_metrics": frozen_metrics,
                "stability": stability,
                "null_gate": null,
            }
        )
    corrected_reports = _apply_familywise_null(reports)
    return {
        "experiment": "multi_lottery_frequency_cost_evidence",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "windows": list(windows),
        "null_replicates": null_replicates,
        "lotteries": corrected_reports,
        "decision": "exploratory_no_production_promotion",
        "decision_reason": "coverage raises hit frequency while cost rises; no stable number edge or positive long-window ROI was established",
    }


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# Multi-lottery frequency/cost evidence",
        "",
        "> 本实验只比较确定性覆盖的成本与中奖期率，不预测号码，也不把正 ROI 当作可复制收益。",
        "",
        f"- 窗口: {', '.join(str(value) for value in result['windows'])} 期",
        f"- null-gate: 每种彩票仅对一个平衡候选运行 {result['null_replicates']} 次",
        "",
    ]
    for lottery in result["lotteries"]:
        lines.extend(_lottery_markdown(lottery))
    lines.extend(
        [
            "## 统一结论",
            "",
            "- 中奖频率的提升来自覆盖注数，单位成本中奖频率和 ROI 没有稳定正向证据。",
            "- 短窗口正 ROI 若在长窗口翻负，或只有 1 个中奖期，标记为离群/不可复制。",
            "- null-gate 未通过的候选不进入生产推荐；本实验不改变当前主线。",
            "",
        ]
    )
    return "\n".join(lines)


def _lottery_markdown(lottery: Mapping[str, Any]) -> list[str]:
    windows = lottery["windows"]
    frozen_plan = lottery["frozen_plan"]
    selected = windows[str(lottery["frozen_plan_window"])]
    lines = [
        f"## {lottery['lottery_name']} ({lottery['lottery']})",
        "",
        f"- 历史: {lottery['history']['rows']} 期，最新 {lottery['history']['latest_period']}",
        f"- 300期冻结候选: **{frozen_plan}**（成本-中奖频率前沿中单位成本中奖频率最高）",
        "",
        "| 窗口 | 冻结候选成本/期 | 中奖期率 | 中奖期率/元 | ROI | 最高频玩法 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for window, result in windows.items():
        row = lottery["frozen_plan_metrics"][window]
        lines.append(
            f"| {window} | {row['cost_per_period']:.0f} | {row['payout_rate']:.1%} | {row['payout_rate_per_yuan']:.5f} | {row['roi']:+.1%} | {result['highest_frequency']} |"
        )
    frontier = selected["pareto_frontier"]
    gate = lottery["null_gate"]
    lines.extend(
        [
            "",
            f"- 300期成本-频率前沿: {', '.join(frontier)}",
            f"- null-gate: p={gate['null_p_value']:.3f}，原始通过={gate['null_pass']}，六彩种校正后通过={gate['familywise_pass']}",
        ]
    )
    flips = lottery["stability"]["positive_roi_flips"]
    if flips:
        lines.append(f"- 短窗正 ROI 翻转: {', '.join(item['play'] for item in flips)}")
    singles = lottery["stability"]["single_hit_positive"]
    if singles:
        lines.append(
            f"- 单期命中主导正 ROI: {', '.join(item['play'] for item in singles)}"
        )
    lines.append("")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-lottery frequency/cost evidence"
    )
    parser.add_argument("--lotteries", default=",".join(LOTTERY_KEYS))
    parser.add_argument("--null-replicates", type=int, default=DEFAULT_NULL_REPLICATES)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "experiments" / "multi_lottery_evidence",
    )
    args = parser.parse_args(argv)
    keys = tuple(item.strip() for item in args.lotteries.split(",") if item.strip())
    unknown = sorted(set(keys) - set(SPECS))
    if unknown:
        raise ValueError(f"unknown lotteries: {unknown}")
    result = run_experiment(lotteries=keys, null_replicates=args.null_replicates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "multi_lottery_frequency_cost.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "multi_lottery_frequency_cost.md").write_text(
        render_markdown(result), encoding="utf-8"
    )
    print(
        json.dumps(
            {"decision": result["decision"], "lotteries": len(result["lotteries"])},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
