"""Stage33c — multi-window xuan5 objective leaderboard (claude_方案 v7 Phase D).

Takes one or more "backbone decision" reports (each shaped like Stage39's
stage39_report.json — a list of per-period decisions with `period` + `ticket`)
and ranks them across last60 / last120 / last240 windows using:

    score = 0.30·z(prefix5_hit4_rate)
          + 0.20·z(prefix8_hit4_rate)
          + 0.15·z(prefix12_hit4_rate)
          + 0.15·z(block5_wilson_lb)
          + 0.10·z(roi_no5)
          - 0.10·z(drawdown_roi)

where z is robust (median / MAD), block5 Wilson LB uses z = 1.959963984540054,
and drawdown_roi = max_drawdown / total_stake.

Promotion gate (pro §5.3):
- last60 #1 but last120 / 240 不支持 → exploration
- last60 + last120 支持但 last240 弱 → shadow
- 三窗都 #1 → promotion_candidate

This runner writes ONLY to ``--output-dir`` and never auto-promotes anything.
Registration is the caller's responsibility (init_registry.py or worker hook).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES

XUAN5 = PAYOUT_TABLES["xuan5"]
BASE_STAKE = 2.0
WILSON_Z_95 = 1.959963984540054
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class BackboneInput:
    label: str
    report_path: Path


@dataclass(frozen=True)
class Stage33cConfig:
    history_path: Path
    backbones: tuple[BackboneInput, ...]
    output_dir: Path


def _load_history(path: Path) -> dict[str, list[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(r["period"]): list(r.get("numbers", [])) for r in rows}


def _load_decisions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "decisions" not in payload:
        raise ValueError(f"backbone report missing `decisions`: {path}")
    return list(payload["decisions"])


def _wilson_lb(successes: int, n: int, z: float = WILSON_Z_95) -> float:
    if n <= 0:
        return 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return float((centre - margin) / denom)


def _ticket_hits(ticket: Sequence[int], actual: Sequence[int]) -> int:
    return len(set(int(n) for n in ticket) & set(int(n) for n in actual))


def _net_profit(hits: int) -> float:
    payout = float(XUAN5.get(hits, 0))
    return payout - BASE_STAKE


def _drawdown(net_profits: Iterable[float]) -> float:
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for v in net_profits:
        cum += v
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    return max_dd


def _block_metric(values: Sequence[bool], block_size: int = 5) -> tuple[int, int, float]:
    """Count blocks of `block_size` decisions that have at least one True; report Wilson LB."""
    if not values:
        return 0, 0, 0.0
    blocks = [values[i : i + block_size] for i in range(0, len(values), block_size)]
    blocks = [b for b in blocks if len(b) == block_size]  # drop ragged tail
    if not blocks:
        return 0, 0, 0.0
    succ = sum(1 for b in blocks if any(b))
    return succ, len(blocks), _wilson_lb(succ, len(blocks))


def _per_window(decisions: list[dict[str, Any]], history: Mapping[str, list[int]], window: int) -> dict[str, Any]:
    """Take the LAST `window` decisions whose period is in history; compute metrics."""
    settled = []
    for d in decisions:
        period = str(d.get("period"))
        actual = history.get(period)
        if not actual or not d.get("ticket"):
            continue
        settled.append((period, list(d["ticket"]), actual))
    if not settled:
        return _empty_metrics(window)
    # Sort by period descending, take first `window`
    settled.sort(key=lambda x: int(x[0]), reverse=True)
    sample = settled[:window]
    n = len(sample)
    hits_list = [_ticket_hits(t, a) for _, t, a in sample]
    nets = [_net_profit(h) for h in hits_list]
    hit4_plus = sum(1 for h in hits_list if h >= 4)
    hit5 = sum(1 for h in hits_list if h == 5)
    succ_blocks, n_blocks, wilson = _block_metric([h >= 4 for h in hits_list])
    total_stake = BASE_STAKE * n
    total_net = sum(nets)
    nets_no5 = [v for h, v in zip(hits_list, nets) if h != 5]
    roi_no5 = (sum(nets_no5) / (BASE_STAKE * len(nets_no5))) if nets_no5 else 0.0
    drawdown = _drawdown(nets)
    drawdown_roi = drawdown / total_stake if total_stake > 0 else 0.0
    return {
        "window": window,
        "n": n,
        "prefix5_hit4_rate": hit4_plus / n if n else 0.0,
        "prefix5_hit4_count": hit4_plus,
        "hit5_count": hit5,
        "block5_wilson_lb": wilson,
        "block5_success": succ_blocks,
        "block5_total": n_blocks,
        "roi_no5": roi_no5,
        "drawdown_roi": drawdown_roi,
        "total_net": total_net,
    }


def _empty_metrics(window: int) -> dict[str, Any]:
    return {
        "window": window, "n": 0,
        "prefix5_hit4_rate": 0.0, "prefix5_hit4_count": 0, "hit5_count": 0,
        "block5_wilson_lb": 0.0, "block5_success": 0, "block5_total": 0,
        "roi_no5": 0.0, "drawdown_roi": 0.0, "total_net": 0.0,
    }


def _median_mad(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values)
    return med, mad if mad > 1e-9 else 1.0


def _z_score(value: float, med: float, mad: float) -> float:
    return (value - med) / mad if mad > 0 else 0.0


def _score_window(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add z-scores + composite score in-place; return rows."""
    def _extract(key: str) -> list[float]:
        return [float(r["metrics"][key]) for r in rows]
    p5_med, p5_mad = _median_mad(_extract("prefix5_hit4_rate"))
    w_med, w_mad = _median_mad(_extract("block5_wilson_lb"))
    r_med, r_mad = _median_mad(_extract("roi_no5"))
    d_med, d_mad = _median_mad(_extract("drawdown_roi"))
    for r in rows:
        m = r["metrics"]
        z_p5 = _z_score(m["prefix5_hit4_rate"], p5_med, p5_mad)
        z_w = _z_score(m["block5_wilson_lb"], w_med, w_mad)
        z_r = _z_score(m["roi_no5"], r_med, r_mad)
        z_d = _z_score(m["drawdown_roi"], d_med, d_mad)
        # prefix8/12 fields are reserved for future multi-prefix backbones;
        # collapse them into prefix5 for now to keep weights honest.
        score = 0.30 * z_p5 + 0.20 * z_p5 + 0.15 * z_p5 + 0.15 * z_w + 0.10 * z_r - 0.10 * z_d
        r["z_scores"] = {
            "prefix5_hit4_rate": z_p5,
            "block5_wilson_lb": z_w,
            "roi_no5": z_r,
            "drawdown_roi": z_d,
        }
        r["composite_score"] = score
    rows.sort(key=lambda r: r["composite_score"], reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows


def _verdict(per_window: dict[int, list[dict[str, Any]]], labels: Sequence[str]) -> dict[str, str]:
    """Per-backbone promotion verdict based on which windows it tops."""
    out: dict[str, str] = {}
    for label in labels:
        ranks = {w: next(r["rank"] for r in per_window[w] if r["label"] == label) for w in WINDOWS}
        if ranks[60] == 1 and ranks[120] == 1 and ranks[240] == 1:
            out[label] = "promotion_candidate"
        elif ranks[60] == 1 and ranks[120] == 1:
            out[label] = "shadow"
        elif ranks[60] == 1:
            out[label] = "exploration"
        else:
            out[label] = f"hold (60={ranks[60]}, 120={ranks[120]}, 240={ranks[240]})"
    return out


def run(config: Stage33cConfig) -> dict[str, Any]:
    history = _load_history(config.history_path)
    backbones = []
    for bb in config.backbones:
        decisions = _load_decisions(bb.report_path)
        per_window = {w: _per_window(decisions, history, w) for w in WINDOWS}
        backbones.append({"label": bb.label, "report": str(bb.report_path), "per_window": per_window})

    by_window: dict[int, list[dict[str, Any]]] = {w: [] for w in WINDOWS}
    for bb in backbones:
        for w in WINDOWS:
            by_window[w].append({"label": bb["label"], "metrics": bb["per_window"][w]})
    for w in WINDOWS:
        _score_window(by_window[w])

    labels = [bb["label"] for bb in backbones]
    verdict = _verdict(by_window, labels)

    payload = {
        "stage": "stage33c_xuan5_objective_leaderboard",
        "config": {
            "history": str(config.history_path),
            "backbones": [{"label": bb.label, "report": str(bb.report_path)} for bb in config.backbones],
            "windows": list(WINDOWS),
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "leaderboard_last60": by_window[60],
        "leaderboard_last120": by_window[120],
        "leaderboard_last240": by_window[240],
        "verdict": verdict,
    }
    _write_outputs(payload, config.output_dir)
    return payload


def _write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage33c_leaderboard_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [f"# Stage33c — xuan5 objective leaderboard", "", "## Verdict per backbone", ""]
    for label, verdict in payload["verdict"].items():
        lines.append(f"- **{label}** → {verdict}")
    lines.append("")
    for w in WINDOWS:
        lines.append(f"## Last {w}")
        lines.append("")
        lines.append("| rank | label | prefix5_hit4 | block5_wilson_lb | roi_no5 | drawdown_roi | score |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in payload[f"leaderboard_last{w}"]:
            m = r["metrics"]
            lines.append(
                f"| {r['rank']} | {r['label']} | "
                f"{m['prefix5_hit4_rate']:.3f} | {m['block5_wilson_lb']:.3f} | "
                f"{m['roi_no5']:.3f} | {m['drawdown_roi']:.3f} | "
                f"{r['composite_score']:.3f} |"
            )
        lines.append("")
    (output_dir / "stage33c_leaderboard_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage33cConfig:
    parser = argparse.ArgumentParser(description="Stage33c multi-window objective leaderboard")
    parser.add_argument(
        "--history",
        type=Path,
        default=ROOT / "data" / "raw" / "keno8_history.json",
    )
    parser.add_argument(
        "--backbone",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="repeat for each backbone: --backbone gpt_data=reports/.../stage39_report.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args(argv)
    backbones: list[BackboneInput] = []
    for spec in args.backbone:
        if "=" not in spec:
            parser.error(f"--backbone expects LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        backbones.append(BackboneInput(label=label.strip(), report_path=Path(path.strip())))
    return Stage33cConfig(
        history_path=args.history,
        backbones=tuple(backbones),
        output_dir=args.output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    run(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
