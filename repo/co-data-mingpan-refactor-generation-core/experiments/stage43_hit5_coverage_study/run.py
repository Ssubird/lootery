"""Stage43 — Hit5 Coverage Study (探索目标可行性 5 小时实验).

User goal: "5 期内至少 1 次 hit5"。本实验:
  1. 把 Stage42 HGBT 的 label 从 hit4+ 切换到 hit5，测 OOS lift
  2. 同时尝试 hit3+ / hit4+ / hit5 三个 label，对比
  3. 给定 budget N 张/期，用模型 top-N 做 ensemble，计算 K 期至少 1 次 hit5 的概率
  4. 报告：5 期保证 hit5 需要多少张/期，或多少期才能 ≥95% 概率
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Re-use Stage42 feature extractor via direct import
import importlib.util
_st42_path = ROOT / "experiments" / "stage42_set_ticket_model" / "run.py"
_spec = importlib.util.spec_from_file_location("_stage42", _st42_path)
_stage42 = importlib.util.module_from_spec(_spec)
sys.modules["_stage42"] = _stage42
_spec.loader.exec_module(_stage42)

KENO8_MAX = 80
LABEL_FUNCS = {
    "hit5": lambda h: 1 if h == 5 else 0,
    "hit4_plus": lambda h: 1 if h >= 4 else 0,
    "hit3_plus": lambda h: 1 if h >= 3 else 0,
}


@dataclass(frozen=True)
class Stage43Config:
    history_path: Path
    base_report_path: Path
    output_dir: Path
    train_frac: float = 0.6
    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 5


def _build_dataset_for_label(
    decisions: list[dict[str, Any]],
    history: list[tuple[str, set[int]]],
    label_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Same features as Stage42; label per `label_name`. Returns (X, y, periods, hits)."""
    history_idx = {p: draw for p, draw in history}
    freq_history = _stage42._build_number_freq_history(history)
    label_fn = LABEL_FUNCS[label_name]
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    hits_rows: list[int] = []
    periods: list[str] = []
    for d in decisions:
        period = str(d.get("period"))
        actual = history_idx.get(period)
        freq = freq_history.get(period)
        if actual is None or freq is None:
            continue
        for entry in d.get("top_k", []):
            ticket = entry.get("ticket")
            if not ticket:
                continue
            try:
                feats = _stage42._ticket_features(ticket, entry.get("score") or 0.0, freq)
            except ValueError:
                continue
            hits = len(set(int(n) for n in ticket) & actual)
            X_rows.append(feats)
            y_rows.append(label_fn(hits))
            hits_rows.append(hits)
            periods.append(period)
    if not X_rows:
        return np.empty((0, 13)), np.empty(0, dtype=int), [], np.empty(0, dtype=int)
    return (
        np.vstack(X_rows),
        np.asarray(y_rows, dtype=int),
        periods,
        np.asarray(hits_rows, dtype=int),
    )


def _train_hgbt(X_train, y_train, config: Stage43Config):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        max_iter=config.n_estimators,
        learning_rate=config.learning_rate,
        max_depth=config.max_depth,
        random_state=0,
    )
    clf.fit(X_train, y_train)
    return clf


def _evaluate_top_n_per_period(
    clf, X_test, hits_test, periods_test, top_n_options: list[int]
) -> dict[str, Any]:
    """For each period, take the model's top-N candidates and count whether
    any of them hit5. Compute period coverage and K-period accumulator."""
    proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X_test)
    by_period: dict[str, list[tuple[float, int]]] = {}
    for p, h, score in zip(periods_test, hits_test, proba):
        by_period.setdefault(p, []).append((float(score), int(h)))
    n_periods = len(by_period)
    out = {"n_periods": n_periods, "top_n": {}}
    for n in top_n_options:
        period_hit5 = 0
        period_hit4plus = 0
        for p, items in by_period.items():
            items.sort(key=lambda x: x[0], reverse=True)
            top = items[:n]
            hits_in_top = [h for _, h in top]
            if any(h == 5 for h in hits_in_top):
                period_hit5 += 1
            if any(h >= 4 for h in hits_in_top):
                period_hit4plus += 1
        # K-period at-least-one probability assuming i.i.d periods
        p_period_hit5 = period_hit5 / n_periods
        out["top_n"][str(n)] = {
            "n_per_period": n,
            "period_hit5_count": period_hit5,
            "period_hit5_rate": p_period_hit5,
            "period_hit4plus_count": period_hit4plus,
            "period_hit4plus_rate": period_hit4plus / n_periods,
            "p_at_least_1_in_5_periods": 1 - (1 - p_period_hit5) ** 5,
            "p_at_least_1_in_10_periods": 1 - (1 - p_period_hit5) ** 10,
            "p_at_least_1_in_20_periods": 1 - (1 - p_period_hit5) ** 20,
            "expected_periods_to_first_hit5": 1.0 / p_period_hit5 if p_period_hit5 > 0 else float("inf"),
        }
    return out


def run(config: Stage43Config) -> dict[str, Any]:
    history = _stage42._load_history_asc(config.history_path)
    decisions = _stage42._load_decisions(config.base_report_path)

    # Build datasets per label
    reports = {}
    for label in LABEL_FUNCS:
        X, y, periods, hits = _build_dataset_for_label(decisions, history, label)
        if len(X) == 0:
            reports[label] = {"verdict": "no_data"}
            continue
        unique_periods = sorted({p for p in periods}, key=lambda p: int(p))
        split_idx = int(len(unique_periods) * config.train_frac)
        train_periods = set(unique_periods[:split_idx])
        train_mask = np.array([p in train_periods for p in periods])
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[~train_mask], y[~train_mask]
        hits_test = hits[~train_mask]
        periods_test = [p for p, m in zip(periods, ~train_mask) if m]
        if len(X_train) == 0 or len(X_test) == 0 or y_train.sum() == 0:
            reports[label] = {"verdict": "insufficient_label", "n_train_pos": int(y_train.sum())}
            continue
        clf = _train_hgbt(X_train, y_train, config)
        eval_res = _evaluate_top_n_per_period(
            clf, X_test, hits_test, periods_test,
            top_n_options=[1, 3, 5, 10],
        )
        reports[label] = {
            "n_train": int(train_mask.sum()),
            "n_test": int((~train_mask).sum()),
            "n_train_pos": int(y_train.sum()),
            "n_test_pos": int(y_test.sum()),
            "top_n_eval": eval_res,
        }

    payload = {
        "stage": "stage43_hit5_coverage_study",
        "config": {
            "history": str(config.history_path),
            "base_report": str(config.base_report_path),
            "train_frac": config.train_frac,
            "n_estimators": config.n_estimators,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label_reports": reports,
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage43_hit5_coverage_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = ["# Stage43 — Hit5 Coverage Study", "", "## Per-label HGBT walk-forward results", ""]
    for label, rep in payload["label_reports"].items():
        lines.append(f"### Label: `{label}`")
        if "verdict" in rep:
            lines.append(f"- verdict: {rep['verdict']}")
            lines.append("")
            continue
        lines.append(f"- train: n={rep['n_train']} pos={rep['n_train_pos']}")
        lines.append(f"- test:  n={rep['n_test']} pos={rep['n_test_pos']}")
        lines.append("")
        eval_ = rep.get("top_n_eval", {})
        lines.append(f"  n_test_periods = {eval_.get('n_periods', '?')}")
        lines.append("")
        lines.append("  | top-N | period_hit5_count | period_hit5_rate | p(5期≥1次) | p(10期≥1次) | p(20期≥1次) | E[periods] |")
        lines.append("  |---|---|---|---|---|---|---|")
        for n, info in eval_.get("top_n", {}).items():
            exp_t = info["expected_periods_to_first_hit5"]
            exp_str = "∞" if math.isinf(exp_t) else f"{exp_t:.1f}"
            lines.append(
                f"  | {n} | {info['period_hit5_count']} | "
                f"{info['period_hit5_rate']:.4f} | "
                f"{info['p_at_least_1_in_5_periods']:.4f} | "
                f"{info['p_at_least_1_in_10_periods']:.4f} | "
                f"{info['p_at_least_1_in_20_periods']:.4f} | "
                f"{exp_str} |"
            )
        lines.append("")
    (output_dir / "stage43_hit5_coverage_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage43Config:
    parser = argparse.ArgumentParser(description="Stage43 hit5 coverage study")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args(argv)
    return Stage43Config(
        history_path=args.history,
        base_report_path=args.base_report,
        output_dir=args.output_dir,
        train_frac=args.train_frac,
        n_estimators=args.n_estimators,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    payload = run(config)
    for label, rep in payload["label_reports"].items():
        if "top_n_eval" in rep:
            top5 = rep["top_n_eval"]["top_n"].get("5", {})
            print(f"label={label} n_test_pos={rep['n_test_pos']} top5_hit5_rate={top5.get('period_hit5_rate', 0):.4f} p_5periods={top5.get('p_at_least_1_in_5_periods', 0):.4f}")
        else:
            print(f"label={label} verdict={rep.get('verdict')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
