"""Stage44 — 短期均值回归 ROI 模拟 (Phase 3).

Phase 2 发现：K=30 trailing hit4+ rate ≤10% 时，next-period top-10 hit4+ = 28.6%；
                ≥25% 时仅 18.9%。强烈均值回归信号。

Phase 3 目标：把这个信号转成实际 ROI / Sharpe / drawdown / win-rate 模拟。
策略：trailing_K=30 hit4+ rate ≤ THRESH_COLD → 全注；≥ THRESH_HOT → 弃注。
对比基线：always-bet。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Keno8 xuan5 canonical payout (must match src/lottery_predict/_constants.py)
PAYOUTS_XUAN5 = {5: 1000, 4: 20, 3: 3}
TICKET_COST = 2.0


@dataclass(frozen=True)
class Stage44Config:
    history_path: Path
    base_report: Path
    output_dir: Path
    k_trailing: int = 30
    thresh_cold: float = 0.10
    thresh_hot: float = 0.25
    n_top: int = 10
    n_bootstrap: int = 1000


def _load_history(path: Path) -> dict[str, set[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, set[int]] = {}
    for row in data:
        per = str(row.get("period") or row.get("issue") or row.get("draw_id"))
        nums = row.get("numbers") or row.get("draw") or row.get("balls") or []
        if per and nums:
            out[per] = set(int(n) for n in nums)
    return out


def _load_decisions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    decs = payload.get("decisions") if isinstance(payload, dict) else payload
    if decs is None:
        return []
    return sorted(decs, key=lambda d: int(d.get("period", 0)))


def _ticket_hits(ticket: list[int], actual: set[int]) -> int:
    return len(set(int(n) for n in ticket) & actual)


def _ticket_net(hits: int) -> float:
    return PAYOUTS_XUAN5.get(hits, 0) - TICKET_COST


def _trailing_top10_hit4plus_rate(
    past_decisions: list[dict[str, Any]], history: dict[str, set[int]], k: int
) -> float | None:
    if len(past_decisions) < k:
        return None
    window = past_decisions[-k:]
    hits = 0
    for d in window:
        actual = history.get(str(d.get("period")))
        if actual is None:
            continue
        top_k = d.get("top_k") or []
        has_hit4 = False
        for entry in top_k[:10]:
            tk = entry.get("ticket") or []
            if _ticket_hits(tk, actual) >= 4:
                has_hit4 = True
                break
        if has_hit4:
            hits += 1
    return hits / k


def _evaluate_strategy(
    decisions: list[dict[str, Any]],
    history: dict[str, set[int]],
    config: Stage44Config,
) -> dict[str, Any]:
    """Simulate 3 strategies in parallel over the same period axis:
       - baseline_always: every period bet top-10
       - reversion: bet only when trailing K hit4+ rate ≤ thresh_cold, abstain ≥ thresh_hot
       - reversion_strict: bet only when ≤ thresh_cold (abstain everything else)
    """
    per_period: list[dict[str, Any]] = []
    cum_baseline = 0.0
    cum_reversion = 0.0
    cum_strict = 0.0
    peak_baseline = 0.0
    peak_reversion = 0.0
    peak_strict = 0.0
    dd_baseline = 0.0
    dd_reversion = 0.0
    dd_strict = 0.0
    n_bet_reversion = 0
    n_bet_strict = 0
    hit5_baseline = 0
    hit5_reversion = 0
    hit5_strict = 0
    hit4plus_baseline = 0
    hit4plus_reversion = 0
    hit4plus_strict = 0

    for i, d in enumerate(decisions):
        period = str(d.get("period"))
        actual = history.get(period)
        if actual is None:
            continue
        top_k = (d.get("top_k") or [])[:config.n_top]
        if not top_k:
            continue
        period_hits = [_ticket_hits(t["ticket"], actual) for t in top_k if t.get("ticket")]
        if not period_hits:
            continue
        n_tickets = len(period_hits)
        period_net = sum(_ticket_net(h) for h in period_hits)
        period_hit5 = any(h == 5 for h in period_hits)
        period_hit4plus = any(h >= 4 for h in period_hits)

        # trailing window from decisions[:i]
        rate = _trailing_top10_hit4plus_rate(decisions[:i], history, config.k_trailing)

        bet_reversion = False
        bet_strict = False
        if rate is not None:
            if rate <= config.thresh_cold:
                bet_reversion = True
                bet_strict = True
            elif rate < config.thresh_hot:
                bet_reversion = True

        cum_baseline += period_net
        if bet_reversion:
            cum_reversion += period_net
            n_bet_reversion += 1
            if period_hit5:
                hit5_reversion += 1
            if period_hit4plus:
                hit4plus_reversion += 1
        if bet_strict:
            cum_strict += period_net
            n_bet_strict += 1
            if period_hit5:
                hit5_strict += 1
            if period_hit4plus:
                hit4plus_strict += 1

        if period_hit5:
            hit5_baseline += 1
        if period_hit4plus:
            hit4plus_baseline += 1

        peak_baseline = max(peak_baseline, cum_baseline)
        peak_reversion = max(peak_reversion, cum_reversion)
        peak_strict = max(peak_strict, cum_strict)
        dd_baseline = min(dd_baseline, cum_baseline - peak_baseline)
        dd_reversion = min(dd_reversion, cum_reversion - peak_reversion)
        dd_strict = min(dd_strict, cum_strict - peak_strict)

        per_period.append({
            "period": period,
            "trailing_rate": rate,
            "n_tickets": n_tickets,
            "max_hit": max(period_hits) if period_hits else 0,
            "period_net": period_net,
            "period_hit5": period_hit5,
            "period_hit4plus": period_hit4plus,
            "bet_reversion": bet_reversion,
            "bet_strict": bet_strict,
            "cum_baseline": cum_baseline,
            "cum_reversion": cum_reversion,
            "cum_strict": cum_strict,
        })

    n_periods = len(per_period)
    # Cost per always-bet period = n_top * 2; we already netted that out per ticket.
    cost_baseline = sum(p["n_tickets"] * TICKET_COST for p in per_period)
    cost_reversion = sum(p["n_tickets"] * TICKET_COST for p in per_period if p["bet_reversion"])
    cost_strict = sum(p["n_tickets"] * TICKET_COST for p in per_period if p["bet_strict"])

    revenue_baseline = cum_baseline + cost_baseline
    revenue_reversion = cum_reversion + cost_reversion
    revenue_strict = cum_strict + cost_strict

    return {
        "n_periods_with_trailing": sum(1 for p in per_period if p["trailing_rate"] is not None),
        "n_periods": n_periods,
        "baseline_always": {
            "net": cum_baseline,
            "revenue": revenue_baseline,
            "cost": cost_baseline,
            "roi": (revenue_baseline / cost_baseline - 1) if cost_baseline > 0 else 0.0,
            "max_drawdown": dd_baseline,
            "n_bet": n_periods,
            "hit5_count": hit5_baseline,
            "hit4plus_count": hit4plus_baseline,
            "hit5_rate": hit5_baseline / n_periods if n_periods else 0,
            "hit4plus_rate": hit4plus_baseline / n_periods if n_periods else 0,
        },
        "reversion": {
            "net": cum_reversion,
            "revenue": revenue_reversion,
            "cost": cost_reversion,
            "roi": (revenue_reversion / cost_reversion - 1) if cost_reversion > 0 else 0.0,
            "max_drawdown": dd_reversion,
            "n_bet": n_bet_reversion,
            "abstain_rate": 1 - n_bet_reversion / n_periods if n_periods else 0,
            "hit5_count": hit5_reversion,
            "hit4plus_count": hit4plus_reversion,
            "hit5_rate_per_bet": hit5_reversion / n_bet_reversion if n_bet_reversion else 0,
            "hit4plus_rate_per_bet": hit4plus_reversion / n_bet_reversion if n_bet_reversion else 0,
        },
        "reversion_strict": {
            "net": cum_strict,
            "revenue": revenue_strict,
            "cost": cost_strict,
            "roi": (revenue_strict / cost_strict - 1) if cost_strict > 0 else 0.0,
            "max_drawdown": dd_strict,
            "n_bet": n_bet_strict,
            "abstain_rate": 1 - n_bet_strict / n_periods if n_periods else 0,
            "hit5_count": hit5_strict,
            "hit4plus_count": hit4plus_strict,
            "hit5_rate_per_bet": hit5_strict / n_bet_strict if n_bet_strict else 0,
            "hit4plus_rate_per_bet": hit4plus_strict / n_bet_strict if n_bet_strict else 0,
        },
        "per_period": per_period,
    }


def _bootstrap_roi_ci(
    per_period: list[dict[str, Any]],
    field_net: str,
    field_cost_n_tickets_only_when_bet: str | None,
    n_bootstrap: int = 1000,
    rng_seed: int = 0,
) -> dict[str, float]:
    """Block bootstrap (block size = 5) on per-period series.
       field_net: per-period net to sum (e.g. 'period_net' or conditionally 0)
       field_cost_n_tickets_only_when_bet: per-period n_tickets count (cost)
    """
    rng = np.random.default_rng(rng_seed)
    n = len(per_period)
    if n < 10:
        return {"roi_p05": float("nan"), "roi_p50": float("nan"), "roi_p95": float("nan")}
    block_size = 5
    n_blocks = max(1, n // block_size)
    rois: list[float] = []
    for _ in range(n_bootstrap):
        idxs = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        net_sum = 0.0
        cost_sum = 0.0
        for s in idxs:
            block = per_period[int(s):int(s) + block_size]
            for p in block:
                net_sum += float(p[field_net])
                if field_cost_n_tickets_only_when_bet:
                    cost_sum += float(p["n_tickets"]) * TICKET_COST
        if cost_sum > 0:
            rev = net_sum + cost_sum
            rois.append(rev / cost_sum - 1)
    if not rois:
        return {"roi_p05": float("nan"), "roi_p50": float("nan"), "roi_p95": float("nan")}
    return {
        "roi_p05": float(np.percentile(rois, 5)),
        "roi_p50": float(np.percentile(rois, 50)),
        "roi_p95": float(np.percentile(rois, 95)),
    }


def _sweep_thresholds(decisions, history, k_trailing: int, n_top: int) -> dict[str, Any]:
    """Grid search over (thresh_cold, thresh_hot) to find robust operating points."""
    results = []
    for tc in [0.05, 0.08, 0.10, 0.12, 0.15]:
        for th in [0.20, 0.22, 0.25, 0.28, 0.30, 0.35]:
            if th <= tc:
                continue
            cfg = Stage44Config(
                history_path=Path("dummy"), base_report=Path("dummy"), output_dir=Path("dummy"),
                k_trailing=k_trailing, thresh_cold=tc, thresh_hot=th, n_top=n_top,
            )
            res = _evaluate_strategy(decisions, history, cfg)
            results.append({
                "thresh_cold": tc,
                "thresh_hot": th,
                "n_bet_reversion": res["reversion"]["n_bet"],
                "abstain_rate": res["reversion"]["abstain_rate"],
                "roi_reversion": res["reversion"]["roi"],
                "roi_baseline": res["baseline_always"]["roi"],
                "hit4plus_rate_baseline": res["baseline_always"]["hit4plus_rate"],
                "hit4plus_rate_reversion": res["reversion"]["hit4plus_rate_per_bet"],
                "lift_hit4plus": (
                    (res["reversion"]["hit4plus_rate_per_bet"] /
                     res["baseline_always"]["hit4plus_rate"])
                    if res["baseline_always"]["hit4plus_rate"] > 0 else 0
                ),
                "max_drawdown_reversion": res["reversion"]["max_drawdown"],
                "n_bet_strict": res["reversion_strict"]["n_bet"],
                "roi_strict": res["reversion_strict"]["roi"],
                "hit4plus_rate_strict": res["reversion_strict"]["hit4plus_rate_per_bet"],
                "lift_strict": (
                    (res["reversion_strict"]["hit4plus_rate_per_bet"] /
                     res["baseline_always"]["hit4plus_rate"])
                    if res["baseline_always"]["hit4plus_rate"] > 0 else 0
                ),
            })
    return {"sweep": results}


def _sweep_k(decisions, history, n_top: int) -> dict[str, Any]:
    """K_trailing sensitivity."""
    out = []
    for k in [10, 15, 20, 25, 30, 40, 50, 60]:
        cfg = Stage44Config(
            history_path=Path("dummy"), base_report=Path("dummy"), output_dir=Path("dummy"),
            k_trailing=k, thresh_cold=0.10, thresh_hot=0.25, n_top=n_top,
        )
        res = _evaluate_strategy(decisions, history, cfg)
        out.append({
            "k_trailing": k,
            "roi_reversion": res["reversion"]["roi"],
            "lift_hit4plus": (
                (res["reversion"]["hit4plus_rate_per_bet"] /
                 res["baseline_always"]["hit4plus_rate"])
                if res["baseline_always"]["hit4plus_rate"] > 0 else 0
            ),
            "n_bet_reversion": res["reversion"]["n_bet"],
            "roi_strict": res["reversion_strict"]["roi"],
            "n_bet_strict": res["reversion_strict"]["n_bet"],
            "lift_strict": (
                (res["reversion_strict"]["hit4plus_rate_per_bet"] /
                 res["baseline_always"]["hit4plus_rate"])
                if res["baseline_always"]["hit4plus_rate"] > 0 else 0
            ),
        })
    return {"k_sweep": out}


def run(config: Stage44Config) -> dict[str, Any]:
    history = _load_history(config.history_path)
    decisions = _load_decisions(config.base_report)
    print(f"[stage44] loaded {len(decisions)} decisions, {len(history)} history rows", flush=True)
    main = _evaluate_strategy(decisions, history, config)
    sweep = _sweep_thresholds(decisions, history, config.k_trailing, config.n_top)
    k_sweep = _sweep_k(decisions, history, config.n_top)

    # Bootstrap CIs for reversion strategy
    pp = main["per_period"]
    # baseline net: every period
    baseline_ci = _bootstrap_roi_ci(
        [{"period_net": p["period_net"], "n_tickets": p["n_tickets"]} for p in pp],
        "period_net", "n_tickets", config.n_bootstrap,
    )
    reversion_ci = _bootstrap_roi_ci(
        [{
            "period_net": p["period_net"] if p["bet_reversion"] else 0,
            "n_tickets": p["n_tickets"] if p["bet_reversion"] else 0,
        } for p in pp if p["trailing_rate"] is not None],
        "period_net", "n_tickets", config.n_bootstrap, rng_seed=1,
    )
    strict_ci = _bootstrap_roi_ci(
        [{
            "period_net": p["period_net"] if p["bet_strict"] else 0,
            "n_tickets": p["n_tickets"] if p["bet_strict"] else 0,
        } for p in pp if p["trailing_rate"] is not None],
        "period_net", "n_tickets", config.n_bootstrap, rng_seed=2,
    )

    payload = {
        "stage": "stage44_short_term_reversion_roi",
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(config).items()},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "main_result": {k: v for k, v in main.items() if k != "per_period"},
        "bootstrap_ci": {
            "baseline_always": baseline_ci,
            "reversion": reversion_ci,
            "reversion_strict": strict_ci,
        },
        "threshold_sweep": sweep,
        "k_sweep": k_sweep,
        "verdict": _verdict(main, reversion_ci, strict_ci),
    }
    _write_outputs(payload, main, config.output_dir)
    return payload


def _verdict(main, rev_ci, strict_ci) -> str:
    base_roi = main["baseline_always"]["roi"]
    rev_roi = main["reversion"]["roi"]
    strict_roi = main["reversion_strict"]["roi"]
    if rev_roi > base_roi + 0.05 or strict_roi > base_roi + 0.05:
        if rev_ci.get("roi_p05", -999) > base_roi or strict_ci.get("roi_p05", -999) > base_roi:
            return "promising_signal_lower_bound_above_baseline"
        return "promising_signal_but_bootstrap_overlaps"
    if rev_roi > base_roi:
        return "marginal_lift"
    return "no_lift_over_baseline"


def _write_outputs(payload, main_full, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage44_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    # Per-period series for visualization
    (output_dir / "stage44_per_period.json").write_text(
        json.dumps(main_full["per_period"], ensure_ascii=False, indent=2), encoding="utf-8",
    )

    mr = payload["main_result"]
    ci = payload["bootstrap_ci"]
    lines = [
        "# Stage44 — 短期均值回归 ROI 模拟",
        "",
        f"- created_at: {payload['created_at']}",
        f"- n_periods: {mr['n_periods']}",
        f"- n_periods_with_trailing: {mr['n_periods_with_trailing']}",
        f"- config: K_trailing={payload['config']['k_trailing']}, cold≤{payload['config']['thresh_cold']}, hot≥{payload['config']['thresh_hot']}",
        f"- **verdict: `{payload['verdict']}`**",
        "",
        "## 主结果（K=30, cold≤0.10, hot≥0.25）",
        "",
        "| 策略 | n_bet | abstain | ROI | net | hit5 | hit4+ | max_dd | ROI 90% CI |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| baseline_always | {mr['baseline_always']['n_bet']} | 0% | {mr['baseline_always']['roi']:+.4f} | "
        f"{mr['baseline_always']['net']:+.1f} | {mr['baseline_always']['hit5_count']} | "
        f"{mr['baseline_always']['hit4plus_count']} | {mr['baseline_always']['max_drawdown']:.1f} | "
        f"[{ci['baseline_always']['roi_p05']:+.3f}, {ci['baseline_always']['roi_p95']:+.3f}] |",
        f"| reversion (cold→bet,hot→abstain) | {mr['reversion']['n_bet']} | "
        f"{mr['reversion']['abstain_rate']*100:.1f}% | {mr['reversion']['roi']:+.4f} | "
        f"{mr['reversion']['net']:+.1f} | {mr['reversion']['hit5_count']} | "
        f"{mr['reversion']['hit4plus_count']} | {mr['reversion']['max_drawdown']:.1f} | "
        f"[{ci['reversion']['roi_p05']:+.3f}, {ci['reversion']['roi_p95']:+.3f}] |",
        f"| reversion_strict (only cold) | {mr['reversion_strict']['n_bet']} | "
        f"{mr['reversion_strict']['abstain_rate']*100:.1f}% | {mr['reversion_strict']['roi']:+.4f} | "
        f"{mr['reversion_strict']['net']:+.1f} | {mr['reversion_strict']['hit5_count']} | "
        f"{mr['reversion_strict']['hit4plus_count']} | {mr['reversion_strict']['max_drawdown']:.1f} | "
        f"[{ci['reversion_strict']['roi_p05']:+.3f}, {ci['reversion_strict']['roi_p95']:+.3f}] |",
        "",
        "## (thresh_cold, thresh_hot) 网格扫描",
        "",
        "| cold≤ | hot≥ | n_bet | abstain | ROI_rev | hit4+_rate | lift | n_strict | ROI_strict | lift_strict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in payload["threshold_sweep"]["sweep"]:
        lines.append(
            f"| {s['thresh_cold']:.2f} | {s['thresh_hot']:.2f} | {s['n_bet_reversion']} | "
            f"{s['abstain_rate']*100:.1f}% | {s['roi_reversion']:+.4f} | "
            f"{s['hit4plus_rate_reversion']*100:.2f}% | {s['lift_hit4plus']:.2f}× | "
            f"{s['n_bet_strict']} | {s['roi_strict']:+.4f} | {s['lift_strict']:.2f}× |"
        )
    lines.extend([
        "",
        "## K_trailing 敏感性 (cold≤0.10, hot≥0.25)",
        "",
        "| K | ROI_reversion | lift_hit4+ | n_bet | ROI_strict | lift_strict | n_strict |",
        "|---|---|---|---|---|---|---|",
    ])
    for k in payload["k_sweep"]["k_sweep"]:
        lines.append(
            f"| {k['k_trailing']} | {k['roi_reversion']:+.4f} | {k['lift_hit4plus']:.2f}× | "
            f"{k['n_bet_reversion']} | {k['roi_strict']:+.4f} | {k['lift_strict']:.2f}× | "
            f"{k['n_bet_strict']} |"
        )

    (output_dir / "stage44_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> Stage44Config:
    parser = argparse.ArgumentParser(description="Stage44 short-term reversion ROI study")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k-trailing", type=int, default=30)
    parser.add_argument("--thresh-cold", type=float, default=0.10)
    parser.add_argument("--thresh-hot", type=float, default=0.25)
    parser.add_argument("--n-top", type=int, default=10)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    return Stage44Config(
        history_path=args.history,
        base_report=args.base_report,
        output_dir=args.output_dir,
        k_trailing=args.k_trailing,
        thresh_cold=args.thresh_cold,
        thresh_hot=args.thresh_hot,
        n_top=args.n_top,
        n_bootstrap=args.n_bootstrap,
    )


def main(argv: list[str] | None = None) -> int:
    config = _parse_args(argv)
    payload = run(config)
    mr = payload["main_result"]
    print(
        f"[stage44 result] baseline ROI={mr['baseline_always']['roi']:+.4f} | "
        f"reversion ROI={mr['reversion']['roi']:+.4f} | "
        f"strict ROI={mr['reversion_strict']['roi']:+.4f} | "
        f"verdict={payload['verdict']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
