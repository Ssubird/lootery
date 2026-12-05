"""Stage40b — motif memory lookahead audit (claude_方案 v7 Phase E, pro §6).

For each candidate motif extracted by a pattern_mining run, this audit walks
forward window-by-window and asks: does this motif predict above the Poisson
baseline?

If ``lookahead_lift @ window=20 < 1.05`` OR p-value not significant OR
``walk-forward 11 windows mean lift < 1.10``, then the motif is **rejected**
and the runner records this in ``verdict.status = "rejected"``. The webapp/
worker is expected to honor this and never inject the motif into Stage1
LotteryGPT training (claude_方案 v7 §7).

Input:
  - pattern_mining report (e.g. v66 stage38) with `top10_hubs` and `pair_count`
  - history JSON (period → 20-num draw)

Output:
  - stage40b_motif_lookahead_report.json
  - stage40b_motif_lookahead_summary.md
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REJECT_LIFT_THRESHOLD = 1.05
WALK_FORWARD_LIFT_THRESHOLD = 1.10
WALK_FORWARD_WINDOWS = 11
DEFAULT_LOOKAHEAD = 20


@dataclass(frozen=True)
class Stage40bConfig:
    history_path: Path
    pattern_report_path: Path
    output_dir: Path
    lookahead_window: int = DEFAULT_LOOKAHEAD


def _load_history_sorted_desc(path: Path) -> list[tuple[str, set[int]]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    pairs = [(str(r["period"]), {int(n) for n in r["numbers"]}) for r in rows]
    pairs.sort(key=lambda p: int(p[0]), reverse=True)
    return pairs


def _load_pattern_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"pattern report must be dict: {path}")
    return payload


def _top_pairs_from_hubs(report: dict[str, Any], k: int = 50) -> list[tuple[int, int]]:
    """Build candidate hot pairs from `top10_hubs` × `top10_hubs`.

    Forensic note (memory: hot_historical_ticket_no_oos_edge): pair lift / hub
    signals have already failed walk-forward OOS at ~0.89×. This audit will
    reconfirm the rejection on current data.
    """
    hubs = [int(h["number"]) for h in report.get("top10_hubs", [])][:10]
    pairs = list(combinations(sorted(hubs), 2))
    return pairs[:k]


def _expected_pair_rate(report: dict[str, Any]) -> float:
    """Pair co-occurrence baseline from hypergeometric expectation."""
    val = report.get("expected_pair_rate")
    if val is None:
        # 20 draws of 80 → C(20,2)/C(80,2) ≈ 0.0601
        return 0.060126582278481014
    return float(val)


def _pair_in_draw(pair: tuple[int, int], draw: set[int]) -> bool:
    return pair[0] in draw and pair[1] in draw


def _audit_window(
    pairs: list[tuple[int, int]],
    history_desc: list[tuple[str, set[int]]],
    window: int,
    expected_rate: float,
) -> dict[str, Any]:
    """For the LAST `window` draws, compute observed pair-hit rate and lift."""
    sample = history_desc[:window]
    if not sample or not pairs:
        return {"window": window, "n_periods": 0, "lift": 0.0, "p_value": 1.0}
    hits = 0
    trials = 0
    for _, draw in sample:
        for pair in pairs:
            trials += 1
            if _pair_in_draw(pair, draw):
                hits += 1
    observed_rate = hits / trials if trials else 0.0
    lift = observed_rate / expected_rate if expected_rate > 0 else 0.0
    p_value = _binomial_one_sided_p(hits, trials, expected_rate)
    return {
        "window": window,
        "n_periods": len(sample),
        "n_pairs": len(pairs),
        "trials": trials,
        "hits": hits,
        "observed_rate": observed_rate,
        "expected_rate": expected_rate,
        "lift": lift,
        "p_value": p_value,
    }


def _binomial_one_sided_p(k: int, n: int, p: float) -> float:
    """Normal-approximation one-sided p-value (upper tail) for k≥observed."""
    if n <= 0 or p <= 0:
        return 1.0
    mu = n * p
    sigma = math.sqrt(n * p * (1 - p))
    if sigma <= 0:
        return 1.0 if k <= mu else 0.0
    z = (k - mu - 0.5) / sigma  # continuity correction
    # one-sided upper p ≈ 0.5 * erfc(z/√2)
    return 0.5 * math.erfc(z / math.sqrt(2))


def _walk_forward(
    pairs: list[tuple[int, int]],
    history_desc: list[tuple[str, set[int]]],
    window: int,
    n_windows: int,
    expected_rate: float,
) -> list[dict[str, Any]]:
    """Slide an `window`-period window across the most recent
    `n_windows * window` periods, reporting lift per slice."""
    results = []
    for i in range(n_windows):
        slice_ = history_desc[i * window : (i + 1) * window]
        if len(slice_) < window:
            break
        hits = sum(1 for _, draw in slice_ for pair in pairs if _pair_in_draw(pair, draw))
        trials = len(slice_) * len(pairs)
        observed = hits / trials if trials else 0.0
        lift = observed / expected_rate if expected_rate > 0 else 0.0
        results.append(
            {
                "start_period": slice_[0][0],
                "end_period": slice_[-1][0],
                "lift": lift,
                "hits": hits,
                "trials": trials,
            }
        )
    return results


def run(config: Stage40bConfig) -> dict[str, Any]:
    history = _load_history_sorted_desc(config.history_path)
    pattern = _load_pattern_report(config.pattern_report_path)
    pairs = _top_pairs_from_hubs(pattern)
    expected = _expected_pair_rate(pattern)

    primary = _audit_window(pairs, history, config.lookahead_window, expected)
    wf = _walk_forward(pairs, history, config.lookahead_window, WALK_FORWARD_WINDOWS, expected)
    wf_mean = statistics.mean(r["lift"] for r in wf) if wf else 0.0

    primary_pass = primary["lift"] >= REJECT_LIFT_THRESHOLD and primary["p_value"] <= 0.05
    wf_pass = wf_mean >= WALK_FORWARD_LIFT_THRESHOLD
    status = "candidate" if primary_pass and wf_pass else "rejected"
    reasons: list[str] = []
    if primary["lift"] < REJECT_LIFT_THRESHOLD:
        reasons.append(f"primary lift {primary['lift']:.3f} < {REJECT_LIFT_THRESHOLD}")
    if primary["p_value"] > 0.05:
        reasons.append(f"primary p_value {primary['p_value']:.3f} > 0.05")
    if wf_mean < WALK_FORWARD_LIFT_THRESHOLD:
        reasons.append(f"walk-forward mean lift {wf_mean:.3f} < {WALK_FORWARD_LIFT_THRESHOLD}")

    payload = {
        "stage": "stage40b_motif_lookahead_audit",
        "config": {
            "history": str(config.history_path),
            "pattern_report": str(config.pattern_report_path),
            "lookahead_window": config.lookahead_window,
            "walk_forward_windows": WALK_FORWARD_WINDOWS,
            "reject_lift_threshold": REJECT_LIFT_THRESHOLD,
            "walk_forward_lift_threshold": WALK_FORWARD_LIFT_THRESHOLD,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_pairs_audited": len(pairs),
        "primary": primary,
        "walk_forward": wf,
        "walk_forward_mean_lift": wf_mean,
        "verdict": {
            "status": status,
            "reasons": reasons,
            "promotion_status_hint": "rejected" if status == "rejected" else "shadow",
            "training_injection_allowed": status != "rejected",
        },
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage40b_motif_lookahead_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    v = payload["verdict"]
    primary = payload["primary"]
    lines = [
        "# Stage40b — Motif Lookahead Audit",
        "",
        f"**Verdict: {v['status']}** (training_injection_allowed = {v['training_injection_allowed']})",
        "",
        f"- Pairs audited: {payload['n_pairs_audited']}",
        f"- Primary lookahead window: {payload['config']['lookahead_window']} periods",
        f"- Primary lift: {primary['lift']:.3f} (threshold {payload['config']['reject_lift_threshold']})",
        f"- Primary p-value: {primary['p_value']:.4f}",
        f"- Walk-forward mean lift ({len(payload['walk_forward'])} windows): {payload['walk_forward_mean_lift']:.3f}",
        "",
        "## Reasons" if v["reasons"] else "## No rejection reasons",
    ]
    for r in v["reasons"]:
        lines.append(f"- {r}")
    lines.append("")
    lines.append("## Walk-forward per-window lift")
    lines.append("")
    lines.append("| start | end | lift | hits | trials |")
    lines.append("|---|---|---|---|---|")
    for r in payload["walk_forward"]:
        lines.append(f"| {r['start_period']} | {r['end_period']} | {r['lift']:.3f} | {r['hits']} | {r['trials']} |")
    (output_dir / "stage40b_motif_lookahead_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage40bConfig:
    parser = argparse.ArgumentParser(description="Stage40b motif lookahead audit (strict exit gate)")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--pattern-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lookahead", type=int, default=DEFAULT_LOOKAHEAD)
    args = parser.parse_args(argv)
    return Stage40bConfig(
        history_path=args.history,
        pattern_report_path=args.pattern_report,
        output_dir=args.output_dir,
        lookahead_window=args.lookahead,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    payload = run(config)
    status = payload["verdict"]["status"]
    print(f"verdict={status}", f"primary_lift={payload['primary']['lift']:.3f}", f"wf_mean={payload['walk_forward_mean_lift']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
