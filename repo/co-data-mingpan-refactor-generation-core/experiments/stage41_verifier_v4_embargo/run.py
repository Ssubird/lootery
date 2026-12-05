"""Stage41 — Verifier v4 with cadence_future5_success + embargo 5 (Phase G, pro §8).

PREF_WEIGHTS_V4 ::

    {
        "hit4_plus":             0.35,
        "hits_ratio":            0.20,
        "roi_no5_normalized":    0.20,
        "cadence_future5_success": 0.15,    # NEW
        "drawdown_proxy":       -0.05,
        # risk_shape_penalty:    0.0 (intentionally absent)
    }

Strict embargo 5 (pro §8):

  - For training period ``t``, the label is ``max(actual_hit4plus[t+1..t+5])``
  - Training the classifier for the P-th period: ``train_max_label_period = P - 6``
  - Each refit must record ``train_max_label_period`` and ``current_period``
  - ``assert train_max_label_period <= current_period - 6``

This runner consumes a Stage39-shaped report (with per-period ``top_k`` and
``ticket``) and re-scores each candidate using v4 weights + future-5 cadence
label, then re-ranks. Output is registered as a *shadow* candidate; promotion
requires manual review + ≥20 paper-trade periods (Phase H).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EMBARGO_PERIODS = 5
LABEL_HORIZON = 5  # max(hit4plus over t+1..t+5)

PREF_WEIGHTS_V4 = {
    "hit4_plus": 0.35,
    "hits_ratio": 0.20,
    "roi_no5_normalized": 0.20,
    "cadence_future5_success": 0.15,
    "drawdown_proxy": -0.05,
}


class EmbargoViolation(RuntimeError):
    """Raised when training would consume labels past the embargo cutoff."""


@dataclass(frozen=True)
class Stage41Config:
    history_path: Path
    base_report_path: Path
    current_period: str
    output_dir: Path


def _load_history(path: Path) -> dict[str, set[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(r["period"]): {int(n) for n in r["numbers"]} for r in rows}


def _load_decisions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "decisions" not in payload:
        raise ValueError(f"base report missing decisions: {path}")
    return list(payload["decisions"])


def _ticket_hits(ticket: Sequence[int], actual: set[int]) -> int:
    return len(set(int(n) for n in ticket) & actual)


def _net_no_hit5(hits: int) -> float:
    # Per xuan5 payout (canonical PAYOUT_TABLES): 1000/20/3 minus stake 2
    if hits == 4:
        return 20.0 - 2.0
    if hits == 3:
        return 3.0 - 2.0
    return -2.0


def _drawdown_proxy(hits: int) -> float:
    if hits == 0:
        return 0.5
    if hits == 1:
        return 0.2
    return 0.0


def _max_hit4_future(
    current: str,
    history: dict[str, set[int]],
    ticket: Sequence[int],
    horizon: int = LABEL_HORIZON,
) -> int:
    """Return max ticket-hits over t+1..t+horizon. Returns -1 if any future
    period is missing — caller must respect embargo."""
    base = int(current)
    hits = []
    for offset in range(1, horizon + 1):
        period = str(base + offset)
        if period not in history:
            return -1
        hits.append(_ticket_hits(ticket, history[period]))
    return max(hits)


def _cadence_future5_label(
    current: str,
    history: dict[str, set[int]],
    ticket: Sequence[int],
) -> float:
    mx = _max_hit4_future(current, history, ticket)
    if mx < 0:
        return 0.0
    return 1.0 if mx >= 4 else 0.0


def _enforce_embargo(train_max_label_period: int, current_period: int) -> None:
    if train_max_label_period > current_period - EMBARGO_PERIODS - 1:
        raise EmbargoViolation(
            f"embargo violated: train_max_label_period={train_max_label_period} "
            f"> current_period - {EMBARGO_PERIODS + 1} = {current_period - EMBARGO_PERIODS - 1}"
        )


def _score_v4(
    ticket: Sequence[int],
    actual: set[int],
    cadence_label: float,
    roi_mean: float,
    roi_std: float,
) -> tuple[float, dict[str, float]]:
    hits = _ticket_hits(ticket, actual)
    hit4_plus = 1.0 if hits >= 4 else 0.0
    hits_ratio = hits / 5.0
    if hits == 5:
        roi_norm = 0.0
        drawdown = 0.0
    else:
        net = _net_no_hit5(hits)
        roi_norm = (net - roi_mean) / max(roi_std, 1e-6)
        drawdown = _drawdown_proxy(hits)
    parts = {
        "hit4_plus": PREF_WEIGHTS_V4["hit4_plus"] * hit4_plus,
        "hits_ratio": PREF_WEIGHTS_V4["hits_ratio"] * hits_ratio,
        "roi_no5_normalized": PREF_WEIGHTS_V4["roi_no5_normalized"] * roi_norm,
        "cadence_future5_success": PREF_WEIGHTS_V4["cadence_future5_success"] * cadence_label,
        "drawdown_proxy": PREF_WEIGHTS_V4["drawdown_proxy"] * drawdown,
    }
    return sum(parts.values()), parts


def run(config: Stage41Config) -> dict[str, Any]:
    history = _load_history(config.history_path)
    decisions = _load_decisions(config.base_report_path)
    current_period = int(config.current_period)
    train_max_label_period = current_period - EMBARGO_PERIODS - 1
    _enforce_embargo(train_max_label_period, current_period)

    # Estimate roi mean/std from settled periods only
    settled_nets: list[float] = []
    for d in decisions:
        period = str(d.get("period"))
        actual = history.get(period)
        if not actual:
            continue
        for entry in d.get("top_k", []):
            ticket = entry.get("ticket")
            if not ticket:
                continue
            h = _ticket_hits(ticket, actual)
            if h != 5:
                settled_nets.append(_net_no_hit5(h))
    roi_mean = statistics.mean(settled_nets) if settled_nets else 0.0
    roi_std = statistics.pstdev(settled_nets) if len(settled_nets) > 1 else 1.0

    rescored: list[dict[str, Any]] = []
    embargo_skipped = 0
    for d in decisions:
        period = str(d.get("period"))
        period_int = int(period)
        if period_int > train_max_label_period:
            embargo_skipped += 1
            continue
        actual = history.get(period)
        if not actual:
            continue
        top_k = d.get("top_k", [])
        new_top_k: list[dict[str, Any]] = []
        for entry in top_k:
            ticket = entry.get("ticket")
            if not ticket:
                continue
            cadence = _cadence_future5_label(period, history, ticket)
            score, parts = _score_v4(ticket, actual, cadence, roi_mean, roi_std)
            new_top_k.append(
                {
                    "ticket": ticket,
                    "source_layer": entry.get("source_layer"),
                    "score_v3": entry.get("score"),
                    "score_v4": score,
                    "score_parts_v4": parts,
                    "cadence_future5_success": cadence,
                }
            )
        new_top_k.sort(key=lambda e: e["score_v4"], reverse=True)
        rescored.append({
            "period": period,
            "top_k_v4": new_top_k,
            "top1_v3_vs_v4_same": (
                bool(top_k) and bool(new_top_k) and top_k[0].get("ticket") == new_top_k[0]["ticket"]
            ),
        })

    same_count = sum(1 for r in rescored if r["top1_v3_vs_v4_same"])
    payload = {
        "stage": "stage41_verifier_v4_embargo",
        "config": {
            "history": str(config.history_path),
            "base_report": str(config.base_report_path),
            "current_period": str(current_period),
            "train_max_label_period": str(train_max_label_period),
            "embargo_periods": EMBARGO_PERIODS,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights_v4": PREF_WEIGHTS_V4,
        "n_periods_scored": len(rescored),
        "n_periods_skipped_embargo": embargo_skipped,
        "top1_v3_vs_v4_same_count": same_count,
        "top1_v3_vs_v4_same_rate": same_count / len(rescored) if rescored else 0.0,
        "roi_no5_mean": roi_mean,
        "roi_no5_std": roi_std,
        "rescored": rescored,
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage41_verifier_v4_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Stage41 — Verifier v4 with embargo 5",
        "",
        f"current_period = {payload['config']['current_period']}",
        f"train_max_label_period = {payload['config']['train_max_label_period']} (embargo {EMBARGO_PERIODS})",
        f"periods scored: {payload['n_periods_scored']} (skipped {payload['n_periods_skipped_embargo']} inside embargo)",
        f"top1 v3 = v4 in {payload['top1_v3_vs_v4_same_count']} / {payload['n_periods_scored']} ({payload['top1_v3_vs_v4_same_rate']:.1%})",
        "",
        "## Weights v4",
        "",
    ]
    for k, v in PREF_WEIGHTS_V4.items():
        lines.append(f"- `{k}` = {v}")
    (output_dir / "stage41_verifier_v4_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage41Config:
    parser = argparse.ArgumentParser(description="Stage41 verifier v4 with embargo 5")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--current-period", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return Stage41Config(
        history_path=args.history,
        base_report_path=args.base_report,
        current_period=args.current_period,
        output_dir=args.output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    payload = run(config)
    print(
        f"n_scored={payload['n_periods_scored']}",
        f"skipped_embargo={payload['n_periods_skipped_embargo']}",
        f"top1_same={payload['top1_v3_vs_v4_same_rate']:.2%}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
