"""Walk-forward backtest + honest statistical gates for multi-lottery plays.

For each lottery, replays the last N settled draws. For each period, the pool is
chosen by a DECLARED NON-PREDICTIVE rule (recency, strictly from prior periods),
tickets built, and evaluated against the real draw. Aggregates ROI / payout-rate
/ max-drawdown, then runs two honest gates:

  1. paired bootstrap CI on per-period nets → p(ROI>0) credibility
  2. random null: same builder on random pools, R replicates → one-sided p-value
     proving the wheel structure carries no edge over random (only variance)

诚实约束 (改造计划 G5): 任何为正的 ROI 都带 max-of-N 选择偏差警示 +
庄家边 + 样本期数 + 是否过显著性。整体期望仍是负 ROI。
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from co_data_mingpan.multi_lottery import evaluation as ev
from co_data_mingpan.multi_lottery import plays
from co_data_mingpan.multi_lottery.builders import evaluate_config
from co_data_mingpan.multi_lottery.null_gate import NULL_REPLICATES, null_gate as _null_gate
from co_data_mingpan.multi_lottery.plays import PlayConfig
from co_data_mingpan.multi_lottery.specs import LotterySpec, get_spec

MAIN_POOL_SIZE = 14   # recency pool depth for the main zone
BLUE_POOL_SIZE = 5    # recency pool depth for the special zone
BOOTSTRAP_REPLICATES = 1000


@dataclass(frozen=True)
class PeriodNet:
    period: str
    stake: float
    net: float
    gross: float
    best_tier: str
    tier_counts: dict[str, int] = field(default_factory=dict)


def _settled_sorted(history: Sequence[dict]) -> list[dict]:
    return sorted(
        [r for r in history if r.get("main")],
        key=lambda r: int(str(r["period"])),
    )


def _target_draws(settled: Sequence[dict], window: int) -> list[dict] | None:
    """Pick the last `window` settled draws as backtest targets.

    Returns None for degenerate input (need ≥1 target AND ≥1 earlier period for
    the recency pool). This avoids the Python `settled[-0:]` == whole-list trap
    and the empty-history silent fake summary (no-silent-fallback, G8).
    """
    n = len(settled)
    capped = min(window, n - 1)  # leave ≥1 earlier period for recency_pool
    if capped <= 0:
        return None
    return list(settled[-capped:])


def backtest_config(
    cfg: PlayConfig,
    history: Sequence[dict],
    *,
    window: int,
    multiplier: int = 1,
) -> dict[str, Any] | None:
    """Walk-forward replay one config over the last `window` settled draws."""
    spec = get_spec(cfg.lottery)
    target_draws = _target_draws(_settled_sorted(history), window)
    if target_draws is None:
        return None
    rows: list[PeriodNet] = []
    for draw in target_draws:
        result = _replay_period(spec, cfg, history, draw, multiplier)
        if result is None:
            return None  # config does not apply (pool too small for some period)
        rows.append(result)
    return _summarize(spec, cfg, rows, multiplier)


_POSITIONAL_MODES = frozenset({"zhixuan_pos", "pl5_pos", "pl5_zhixuan"})


def _replay_period(
    spec: LotterySpec,
    cfg: PlayConfig,
    history: Sequence[dict],
    draw: dict,
    multiplier: int,
) -> PeriodNet | None:
    before = str(draw["period"])
    main_pool = plays.recency_pool(history, spec, zone=spec.main_zone.name, size=MAIN_POOL_SIZE, before_period=before)
    blue_pool = (
        plays.recency_pool(history, spec, zone=spec.special_zone.name, size=BLUE_POOL_SIZE, before_period=before)
        if spec.special_zone else []
    )
    pos_pools = _pos_pools_for(cfg, history, before)
    r = evaluate_config(
        cfg, red_pool=main_pool, blue_pool=blue_pool,
        draw_main=draw["main"], draw_special=draw.get("special"), multiplier=multiplier,
        pos_pools=pos_pools, draw_back=draw.get("back"),
    )
    if r is None:
        return None
    return PeriodNet(
        period=before, stake=r.stake, net=r.net_profit, gross=r.gross_prize,
        best_tier=r.best_tier, tier_counts=dict(r.tier_counts),
    )


def _pos_pools_for(cfg: PlayConfig, history: Sequence[dict], before: str) -> list[list[int]] | None:
    """Per-position recency digit pools for positional 3d/pl3/pl5 plays."""
    if cfg.mode not in _POSITIONAL_MODES:
        return None
    return plays.positional_recency_pools(history, widths=cfg.params["pos_widths"], before_period=before)


def _summarize(spec: LotterySpec, cfg: PlayConfig, rows: Sequence[PeriodNet], multiplier: int) -> dict[str, Any]:
    total_stake = sum(r.stake for r in rows)
    total_gross = sum(r.gross for r in rows)
    total_net = total_gross - total_stake
    nets = [r.net for r in rows]
    stakes = [r.stake for r in rows]
    payout_periods = sum(1 for r in rows if r.gross > 0)
    boot = _paired_bootstrap(nets, stakes)
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "play": cfg.label,
        "mode": cfg.mode,
        "params": dict(cfg.params),
        "period_count": len(rows),
        "ticket_count_per_period": _first_ticket_count(rows, total_stake, multiplier),
        "total_stake": round(total_stake, 2),
        "total_gross": round(total_gross, 2),
        "total_net": round(total_net, 2),
        "roi": round(total_net / total_stake, 6) if total_stake else 0.0,
        "payout_periods": payout_periods,
        "payout_rate": round(payout_periods / len(rows), 4) if rows else 0.0,
        "best_period_net": round(max(nets), 2) if nets else 0.0,
        "worst_period_net": round(min(nets), 2) if nets else 0.0,
        "max_drawdown": round(_max_drawdown(nets), 2),
        "tier_distribution": _aggregate_tiers(rows),
        "bootstrap_p_roi_positive": boot["p_positive"],
        "bootstrap_roi_p05": boot["p05"],
        "bootstrap_roi_p95": boot["p95"],
        "_nets": nets,
        "_stakes": stakes,
    }


def _aggregate_tiers(rows: Sequence[PeriodNet]) -> dict[str, int]:
    """跨期奖级命中分布: 奖级标签 → 该结构在回测窗内累计中了多少注。

    这是"搏大奖"展示的核心 —— 让用户看到某打法历史上摸到过几次高奖级
    (含浮动顶奖, 即一/二等), 而不只是一个被庄家边压成负的 ROI 数字。
    """
    total: Counter[str] = Counter()
    for r in rows:
        total.update(r.tier_counts)
    return dict(total)


def _first_ticket_count(rows: Sequence[PeriodNet], total_stake: float, multiplier: int) -> int:
    if not rows:
        return 0
    return int(round(rows[0].stake / (ev.BASE_STAKE * multiplier)))


def _max_drawdown(nets: Sequence[float]) -> float:
    cum = peak = max_dd = 0.0
    for n in nets:
        cum += n
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    return max_dd


def _paired_bootstrap(nets: Sequence[float], stakes: Sequence[float]) -> dict[str, float]:
    n = len(nets)
    if n == 0:
        return {"p05": 0.0, "p95": 0.0, "p_positive": 1.0}
    rng = random.Random("multi_lottery_bootstrap")
    rois: list[float] = []
    positive = 0
    for _ in range(BOOTSTRAP_REPLICATES):
        idx = [rng.randrange(n) for _ in range(n)]
        net = sum(nets[i] for i in idx)
        stake = sum(stakes[i] for i in idx)
        roi = net / stake if stake else 0.0
        rois.append(roi)
        if roi > 0:
            positive += 1
    rois.sort()
    return {
        "p05": round(rois[int(0.05 * BOOTSTRAP_REPLICATES)], 6),
        "p95": round(rois[int(0.95 * BOOTSTRAP_REPLICATES)], 6),
        "p_positive": round(positive / BOOTSTRAP_REPLICATES, 4),
    }


def null_gate(
    cfg: PlayConfig,
    history: Sequence[dict],
    model_roi: float,
    *,
    window: int,
    replicates: int = NULL_REPLICATES,
    multiplier: int = 1,
) -> dict[str, Any] | None:
    """Thin wrapper: select the same target draws as the model, then delegate to
    the random-pool null gate (拆到 null_gate.py, 300 行硬限)."""
    target_draws = _target_draws(_settled_sorted(history), window)
    if target_draws is None:
        return None
    return _null_gate(
        cfg, target_draws, model_roi,
        main_pool_size=MAIN_POOL_SIZE, blue_pool_size=BLUE_POOL_SIZE,
        replicates=replicates, multiplier=multiplier,
    )


def run_lottery(
    lottery: str,
    history: Sequence[dict],
    *,
    window: int,
    multiplier: int = 1,
    null_top_n: int = 10,
) -> dict[str, Any]:
    """Backtest every catalog play for one lottery + null-gate the top-N by ROI."""
    spec = get_spec(lottery)
    configs: list[dict[str, Any]] = []
    catalog = plays.plays_for(lottery)
    for cfg in catalog:
        summary = backtest_config(cfg, history, window=window, multiplier=multiplier)
        if summary is not None:
            summary["_cfg"] = cfg
            configs.append(summary)
    configs.sort(key=lambda c: -c["roi"])
    for cfg_summary in configs[:null_top_n]:
        gate = null_gate(
            cfg_summary["_cfg"], history, cfg_summary["roi"],
            window=window, multiplier=multiplier,
        )
        if gate:
            cfg_summary.update(gate)
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "window": window,
        "multiplier": multiplier,
        "config_count": len(configs),
        "profitable_count": sum(1 for c in configs if c["roi"] > 0),
        "null_validated_count": sum(1 for c in configs if c.get("null_pass")),
        "random_ticket_ev": ev.random_expected_roi(lottery, multiplier=multiplier),
        "return_rate_note": spec.return_rate_note,
        "configs": configs,
    }
