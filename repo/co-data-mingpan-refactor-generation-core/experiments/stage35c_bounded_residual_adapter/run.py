"""Stage35c — bounded residual adapter with epsilon sweep (claude_方案 v7 Phase F, pro §7).

Two routes, both gated by epsilon so the base model can't be moved off by more
than a few percent per number:

  F1 (logit-space):
      final_logits = base_logits + clamp(delta, -epsilon, epsilon)
  F2 (ranking-space):
      base_score   = 1.0 / (rank + 1)            # reciprocal rank
      delta_score  = ema_under_score(state, number)
      final_score  = base_score + clamp(delta_score, -epsilon, epsilon)

For each epsilon the runner reports:
  - num_clipped_positive / num_clipped_negative
  - mean_abs_delta / max_abs_delta
  - top-K reordering diff vs base

Input: a JSON file with per-period base rankings + actual draws (history).
Output: stage35c_bounded_residual_report.json + summary md.

We use a deterministic EMA "under-prediction" signal (target minus base
probability) so the residual is real, not noise.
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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_EPSILONS = (0.01, 0.02, 0.05, 0.10)
DEFAULT_EMA_DECAY = 0.95
NUMBERS = list(range(1, 81))
DRAW_SIZE = 20


@dataclass(frozen=True)
class Stage35cConfig:
    base_report_path: Path
    history_path: Path
    output_dir: Path
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS
    ema_decay: float = DEFAULT_EMA_DECAY
    top_k: int = 20


def _load_history_asc(path: Path) -> list[tuple[str, list[int]]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return sorted(
        [(str(r["period"]), list(r["numbers"])) for r in rows],
        key=lambda x: int(x[0]),
    )


def _load_base_decisions(path: Path) -> list[dict[str, Any]]:
    """Reads a stage39-shaped report; falls back to {decisions: [...]} dict."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "decisions" not in payload:
        raise ValueError(f"base report missing decisions: {path}")
    return list(payload["decisions"])


def _base_ranking_from_top_k(top_k: list[dict[str, Any]]) -> list[int]:
    """Flatten top_k tickets into a ranking over numbers (first appearance wins)."""
    seen: list[int] = []
    for entry in top_k:
        for n in entry.get("ticket") or []:
            n = int(n)
            if n not in seen:
                seen.append(n)
    # Fill the rest with the remaining numbers in natural order
    rest = [n for n in NUMBERS if n not in seen]
    return seen + rest


def _reciprocal_rank_scores(ranking: list[int]) -> dict[int, float]:
    return {n: 1.0 / (i + 1) for i, n in enumerate(ranking)}


def _logit_scores(ranking: list[int]) -> dict[int, float]:
    """Approximate logits by log of reciprocal-rank score."""
    return {n: math.log((1.0 / (i + 1)) + 1e-9) for i, n in enumerate(ranking)}


def _ema_under_score(
    history: list[tuple[str, list[int]]],
    decay: float,
) -> dict[str, dict[int, float]]:
    """Per-period EMA of (observed - uniform_prob) for each number.

    Returns ``period -> {number: delta_score}``. The delta is bounded in the
    adapter; here we just compute the raw signal.
    """
    state: dict[int, float] = {n: 0.0 for n in NUMBERS}
    uniform = DRAW_SIZE / 80.0
    out: dict[str, dict[int, float]] = {}
    for period, draw in history:
        # Snapshot BEFORE update — so it's causal for next period
        out[period] = dict(state)
        observed = {n: 1.0 if n in draw else 0.0 for n in NUMBERS}
        for n in NUMBERS:
            state[n] = decay * state[n] + (1 - decay) * (observed[n] - uniform)
    return out


def _clip_and_report(
    base_scores: dict[int, float],
    delta: dict[int, float],
    epsilon: float,
) -> tuple[dict[int, float], dict[str, Any]]:
    clipped = {}
    n_pos = n_neg = 0
    abs_deltas: list[float] = []
    for n, d in delta.items():
        if d > epsilon:
            clipped[n] = epsilon
            n_pos += 1
        elif d < -epsilon:
            clipped[n] = -epsilon
            n_neg += 1
        else:
            clipped[n] = d
        abs_deltas.append(abs(clipped[n]))
    adjusted = {n: base_scores[n] + clipped[n] for n in NUMBERS}
    stats = {
        "epsilon": epsilon,
        "num_clipped_positive": n_pos,
        "num_clipped_negative": n_neg,
        "mean_abs_delta": statistics.mean(abs_deltas) if abs_deltas else 0.0,
        "max_abs_delta": max(abs_deltas) if abs_deltas else 0.0,
    }
    return adjusted, stats


def _ranking_from_scores(scores: dict[int, float]) -> list[int]:
    return [n for n, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def _top_k_diff(base: list[int], adapted: list[int], k: int) -> dict[str, int]:
    base_top = set(base[:k])
    adapted_top = set(adapted[:k])
    return {
        "top_k": k,
        "added": len(adapted_top - base_top),
        "removed": len(base_top - adapted_top),
        "intersection": len(base_top & adapted_top),
    }


def run(config: Stage35cConfig) -> dict[str, Any]:
    history = _load_history_asc(config.history_path)
    base_decisions = _load_base_decisions(config.base_report_path)
    delta_signal = _ema_under_score(history, config.ema_decay)

    per_period: list[dict[str, Any]] = []
    epsilon_aggregates: dict[float, list[dict[str, Any]]] = {e: [] for e in config.epsilons}

    for decision in base_decisions:
        period = str(decision["period"])
        top_k = decision.get("top_k") or []
        if not top_k:
            continue
        ranking = _base_ranking_from_top_k(top_k)
        base_logits = _logit_scores(ranking)
        base_rrs = _reciprocal_rank_scores(ranking)
        delta = delta_signal.get(period)
        if delta is None:
            continue

        period_payload = {"period": period, "epsilons": {}}
        for eps in config.epsilons:
            logit_adj, logit_stats = _clip_and_report(base_logits, delta, eps)
            rank_adj, rank_stats = _clip_and_report(base_rrs, delta, eps)
            adapted_logit = _ranking_from_scores(logit_adj)
            adapted_rank = _ranking_from_scores(rank_adj)
            period_payload["epsilons"][str(eps)] = {
                "logit_stats": logit_stats,
                "ranking_stats": rank_stats,
                "logit_top_k_diff": _top_k_diff(ranking, adapted_logit, config.top_k),
                "ranking_top_k_diff": _top_k_diff(ranking, adapted_rank, config.top_k),
            }
            epsilon_aggregates[eps].append(period_payload["epsilons"][str(eps)])
        per_period.append(period_payload)

    aggregated = _aggregate(epsilon_aggregates, config.epsilons)

    payload = {
        "stage": "stage35c_bounded_residual_adapter",
        "config": {
            "base_report": str(config.base_report_path),
            "history": str(config.history_path),
            "epsilons": list(config.epsilons),
            "ema_decay": config.ema_decay,
            "top_k": config.top_k,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_periods": len(per_period),
        "per_epsilon_summary": aggregated,
        # Skip per-period verbose payload in main report — keep file small
        "sample_periods": per_period[:3],
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _aggregate(
    by_eps: dict[float, list[dict[str, Any]]],
    epsilons: Sequence[float],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for eps in epsilons:
        rows = by_eps[eps]
        if not rows:
            out[str(eps)] = {"n": 0}
            continue
        logit_stats = [r["logit_stats"] for r in rows]
        rank_stats = [r["ranking_stats"] for r in rows]
        logit_diffs = [r["logit_top_k_diff"] for r in rows]
        rank_diffs = [r["ranking_top_k_diff"] for r in rows]

        def _avg(records: list[dict[str, Any]], key: str) -> float:
            return statistics.mean(float(r[key]) for r in records) if records else 0.0

        out[str(eps)] = {
            "epsilon": eps,
            "n": len(rows),
            "logit": {
                "mean_num_clipped_positive": _avg(logit_stats, "num_clipped_positive"),
                "mean_num_clipped_negative": _avg(logit_stats, "num_clipped_negative"),
                "mean_abs_delta": _avg(logit_stats, "mean_abs_delta"),
                "mean_max_abs_delta": _avg(logit_stats, "max_abs_delta"),
                "mean_top_k_added": _avg(logit_diffs, "added"),
            },
            "ranking": {
                "mean_num_clipped_positive": _avg(rank_stats, "num_clipped_positive"),
                "mean_num_clipped_negative": _avg(rank_stats, "num_clipped_negative"),
                "mean_abs_delta": _avg(rank_stats, "mean_abs_delta"),
                "mean_max_abs_delta": _avg(rank_stats, "max_abs_delta"),
                "mean_top_k_added": _avg(rank_diffs, "added"),
            },
        }
    return out


def _write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage35c_bounded_residual_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Stage35c — Bounded Residual Adapter",
        "",
        f"n_periods = {payload['n_periods']}",
        "",
        "## Epsilon sweep (mean across periods)",
        "",
        "| epsilon | route | clipped+ | clipped- | mean_abs_delta | top-K added |",
        "|---|---|---|---|---|---|",
    ]
    for eps_str, agg in payload["per_epsilon_summary"].items():
        if agg.get("n", 0) == 0:
            continue
        for route in ("logit", "ranking"):
            r = agg[route]
            lines.append(
                f"| {eps_str} | {route} | {r['mean_num_clipped_positive']:.1f} | "
                f"{r['mean_num_clipped_negative']:.1f} | {r['mean_abs_delta']:.4f} | "
                f"{r['mean_top_k_added']:.2f} |"
            )
    (output_dir / "stage35c_bounded_residual_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage35cConfig:
    parser = argparse.ArgumentParser(description="Stage35c bounded residual adapter (logit + ranking)")
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epsilon", action="append", type=float, default=None)
    parser.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args(argv)
    eps = tuple(args.epsilon) if args.epsilon else DEFAULT_EPSILONS
    return Stage35cConfig(
        base_report_path=args.base_report,
        history_path=args.history,
        output_dir=args.output_dir,
        epsilons=eps,
        ema_decay=args.ema_decay,
        top_k=args.top_k,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    payload = run(config)
    print(f"n_periods={payload['n_periods']}", f"epsilons={list(payload['per_epsilon_summary'].keys())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
