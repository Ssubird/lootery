"""Stage42 — Set-level ticket model, HGBT first version (claude_方案 v7 Phase J, pro §12).

Per pro §12: "第一版 DeepSets / HGBT，不直接上 Set Transformer". Only upgrade
to a Set Transformer if this lightweight version shows lift.

Input
-----
- Stage39-shaped report (`top_k` per period, each entry has `ticket` + a base
  `score` from the v3 verifier)
- History (period → 20-num draw)

Per-candidate features (permutation-invariant; 5-number ticket reduced to a
fixed-length vector via order-statistics):

    f1: min / max / mean / std of the 5 numbers
    f2: sum, range
    f3: parity_count, low_half_count (≤40), high_half_count (>40)
    f4: pairwise_min_gap, pairwise_max_gap
    f5: base verifier score (v3 score)
    f6: cumulative observation frequency per number (averaged across the 5),
        causal: uses only history up to t-1

Label
-----
- hit4_plus on the *actual* draw at period t (binary)
- Walk-forward train/test split: train on first 60% of periods, evaluate on
  the held-out tail

This is honest research code: the lift is reported, not fabricated. If
val_hit4_lift < 1.05 the artifact is registered as `research` only; future
shadow promotion requires manual run with a richer feature set.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

KENO8_MAX = 80
DRAW_SIZE = 20


@dataclass(frozen=True)
class Stage42Config:
    history_path: Path
    base_report_path: Path
    output_dir: Path
    train_frac: float = 0.6
    n_estimators: int = 200
    learning_rate: float = 0.05
    max_depth: int = 4


def _load_history_asc(path: Path) -> list[tuple[str, set[int]]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: int(r["period"]))
    return [(str(r["period"]), {int(n) for n in r["numbers"]}) for r in rows]


def _load_decisions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "decisions" not in payload:
        raise ValueError(f"base report missing decisions: {path}")
    return list(payload["decisions"])


def _build_number_freq_history(
    history: list[tuple[str, set[int]]],
) -> dict[str, np.ndarray]:
    """Per-period 80-dim vector: cumulative count of each number divided by
    periods seen so far. Causal (uses only history < current period)."""
    counts = np.zeros(KENO8_MAX + 1, dtype=np.float64)
    n_seen = 0
    out: dict[str, np.ndarray] = {}
    for period, draw in history:
        # Snapshot BEFORE update
        if n_seen > 0:
            out[period] = counts / n_seen
        else:
            out[period] = np.zeros(KENO8_MAX + 1, dtype=np.float64)
        for n in draw:
            counts[n] += 1.0
        n_seen += 1
    return out


def _ticket_features(
    ticket: Sequence[int],
    base_score: float,
    freq_vec: np.ndarray,
) -> np.ndarray:
    arr = sorted(int(n) for n in ticket)
    if len(arr) != 5:
        raise ValueError(f"ticket must have 5 numbers, got {len(arr)}")
    diffs = [arr[i + 1] - arr[i] for i in range(4)]
    mean = sum(arr) / 5.0
    std = math.sqrt(sum((x - mean) ** 2 for x in arr) / 5.0)
    feats = [
        arr[0],                      # min
        arr[-1],                     # max
        mean,
        std,
        sum(arr),
        arr[-1] - arr[0],            # range
        sum(1 for n in arr if n % 2 == 0),  # even count
        sum(1 for n in arr if n <= 40),
        sum(1 for n in arr if n > 40),
        min(diffs),
        max(diffs),
        float(base_score),
        float(freq_vec[arr].mean()),  # cumulative observation freq of these 5
    ]
    return np.asarray(feats, dtype=np.float64)


def _hit4_plus_label(ticket: Sequence[int], actual: set[int]) -> int:
    overlap = len(set(int(n) for n in ticket) & actual)
    return 1 if overlap >= 4 else 0


def _build_dataset(
    decisions: list[dict[str, Any]],
    history: list[tuple[str, set[int]]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    history_idx = {p: draw for p, draw in history}
    freq_history = _build_number_freq_history(history)

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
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
                feats = _ticket_features(ticket, entry.get("score") or 0.0, freq)
            except ValueError:
                continue
            X_rows.append(feats)
            y_rows.append(_hit4_plus_label(ticket, actual))
            periods.append(period)
    if not X_rows:
        return np.empty((0, 13)), np.empty(0, dtype=int), []
    return np.vstack(X_rows), np.asarray(y_rows, dtype=int), periods


def _train_hgbt(
    X_train: np.ndarray, y_train: np.ndarray, config: Stage42Config
) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        max_iter=config.n_estimators,
        learning_rate=config.learning_rate,
        max_depth=config.max_depth,
        random_state=0,
    )
    clf.fit(X_train, y_train)
    return clf


def _evaluate(
    clf: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    periods_test: list[str],
) -> dict[str, Any]:
    proba = clf.predict_proba(X_test)[:, 1]
    # Lift over baseline: top-decile vs overall hit4+ rate
    overall_rate = float(y_test.mean()) if len(y_test) else 0.0
    if not len(proba):
        return {"lift_top_decile": 0.0, "overall_hit4_rate": 0.0, "n_test": 0}
    threshold = np.quantile(proba, 0.9)
    top_mask = proba >= threshold
    top_rate = float(y_test[top_mask].mean()) if top_mask.sum() else 0.0
    lift = top_rate / overall_rate if overall_rate > 0 else 0.0
    return {
        "n_test": int(len(y_test)),
        "overall_hit4_rate": overall_rate,
        "top_decile_hit4_rate": top_rate,
        "lift_top_decile": lift,
        "n_top": int(top_mask.sum()),
        "threshold": float(threshold),
    }


def run(config: Stage42Config) -> dict[str, Any]:
    history = _load_history_asc(config.history_path)
    decisions = _load_decisions(config.base_report_path)
    X, y, periods = _build_dataset(decisions, history)
    if len(X) == 0:
        return {"stage": "stage42_set_ticket_model", "verdict": "no_data"}

    # Walk-forward split by period (NOT shuffled — strict ordering)
    unique_periods = sorted({p for p in periods}, key=lambda p: int(p))
    split_idx = int(len(unique_periods) * config.train_frac)
    train_periods = set(unique_periods[:split_idx])
    train_mask = np.array([p in train_periods for p in periods])
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[~train_mask], y[~train_mask]
    test_periods = [p for p, mask in zip(periods, ~train_mask) if mask]

    if len(X_train) == 0 or len(X_test) == 0:
        return {"stage": "stage42_set_ticket_model", "verdict": "insufficient_split"}

    clf = _train_hgbt(X_train, y_train, config)
    eval_metrics = _evaluate(clf, X_test, y_test, test_periods)
    train_eval = _evaluate(clf, X_train, y_train, list(train_periods))

    lift = eval_metrics["lift_top_decile"]
    if lift >= 1.10:
        verdict = "shadow_candidate"  # ready for Phase H protocol
    elif lift >= 1.05:
        verdict = "research_with_signal"
    else:
        verdict = "research_no_signal"

    payload = {
        "stage": "stage42_set_ticket_model",
        "config": {
            "history": str(config.history_path),
            "base_report": str(config.base_report_path),
            "train_frac": config.train_frac,
            "n_estimators": config.n_estimators,
            "learning_rate": config.learning_rate,
            "max_depth": config.max_depth,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train_periods": len(train_periods),
        "n_test_periods": len(unique_periods) - len(train_periods),
        "n_train_rows": int(train_mask.sum()),
        "n_test_rows": int((~train_mask).sum()),
        "train_metrics": train_eval,
        "test_metrics": eval_metrics,
        "verdict": verdict,
        "promotion_status_hint": "shadow" if verdict == "shadow_candidate" else "research",
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage42_set_ticket_model_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Stage42 — Set-level ticket model (HGBT first version)",
        "",
        f"verdict = **{payload['verdict']}**",
        "",
        f"- train: {payload['n_train_periods']} periods / {payload['n_train_rows']} rows",
        f"- test: {payload['n_test_periods']} periods / {payload['n_test_rows']} rows",
        "",
        "## Test metrics (walk-forward)",
        "",
    ]
    for k, v in payload["test_metrics"].items():
        if isinstance(v, float):
            lines.append(f"- `{k}` = {v:.4f}")
        else:
            lines.append(f"- `{k}` = {v}")
    lines.append("")
    lines.append("## Train metrics (in-sample sanity)")
    lines.append("")
    for k, v in payload["train_metrics"].items():
        if isinstance(v, float):
            lines.append(f"- `{k}` = {v:.4f}")
        else:
            lines.append(f"- `{k}` = {v}")
    (output_dir / "stage42_set_ticket_model_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage42Config:
    parser = argparse.ArgumentParser(description="Stage42 set-level ticket model (HGBT v1)")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=4)
    args = parser.parse_args(argv)
    return Stage42Config(
        history_path=args.history,
        base_report_path=args.base_report,
        output_dir=args.output_dir,
        train_frac=args.train_frac,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    payload = run(config)
    print(
        f"verdict={payload['verdict']}",
        f"test_lift={payload['test_metrics']['lift_top_decile']:.3f}",
        f"n_test_rows={payload['n_test_rows']}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
