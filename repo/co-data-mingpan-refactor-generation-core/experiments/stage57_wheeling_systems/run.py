"""Stage57 主回测：在 30 期 holdout 上 sweep 多种购买配置。

实验设计：
  - 信号来源 (ranking): stage40_union (verifier-weighted union, 与 stage50 同)
  - 玩法: xuan5, xuan6, xuan7, xuan8, xuan9, xuan10
  - 模式:
      single        : top-k 直接 1 注
      fushi         : 全复式 C(pool, k)，pool ∈ {k+1, k+2, k+3, k+5}
      dantuo        : dan ∈ {1, 2}, tuo width ∈ {k-dan+2, k-dan+4, k-dan+6}
      wheel_cover   : 缩水覆盖式 (v 保 t), pool/t 见 WHEEL_GRID
  - 倍数: 1 (倍数对 ROI 中性, 已在 stage50 证实)
  - ground truth: 真实开奖号码 (reports/holdout_30p/<period>/prediction.json)

输出：
  - reports/stage57_wheeling/stage57_report.json   (全配置)
  - reports/stage57_wheeling/stage57_summary.md    (markdown 摘要)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

# Add src/ to path for direct execution.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from co_data_mingpan.constants import BASE_STAKE  # noqa: E402
from co_data_mingpan.evaluation.roi import (  # noqa: E402
    PAYOUT_TABLES,
    PLAY_SIZE,
    evaluate_tickets,
    expand_dantuo,
    hit_count,
    normalize_play,
    prize_for_hits,
)

from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
from .payout_extra import XUAN9_PAYOUT, XUAN10_PAYOUT  # noqa: E402


# ---------------------------------------------------------------- play setup

# Register xuan9 / xuan10 into the shared PAYOUT_TABLES / PLAY_SIZE if absent.
if "xuan9" not in PAYOUT_TABLES:
    PAYOUT_TABLES["xuan9"] = XUAN9_PAYOUT
    PLAY_SIZE["xuan9"] = 9
if "xuan10" not in PAYOUT_TABLES:
    PAYOUT_TABLES["xuan10"] = XUAN10_PAYOUT
    PLAY_SIZE["xuan10"] = 10

PLAYS = ("xuan1", "xuan2", "xuan3", "xuan4", "xuan5", "xuan6", "xuan7", "xuan8", "xuan9", "xuan10")

FUSHI_POOL_EXTRA = (1, 2, 3, 5)

DANTUO_GRID: tuple[tuple[int, int], ...] = (
    # (dan_count, tuo_extra) — tuo_count = k - dan + tuo_extra
    (1, 2), (1, 4), (1, 6),
    (2, 2), (2, 4), (2, 6),
)

# Wheel cover-design grid: (pool_extra, guarantee_drop)
# pool_size = k + pool_extra ; guarantee_t = k - guarantee_drop
# 限制票数 ≤ 全复式 3003，避免超时。
WHEEL_GRID: dict[str, tuple[tuple[int, int], ...]] = {
    # xuan1/xuan2: t<1 时无意义；wheel 退化为全复式（已被 fushi 覆盖），跳过
    "xuan1":  (),
    "xuan2":  (),
    "xuan3":  ((2, 1), (3, 1), (5, 1), (5, 2)),
    "xuan4":  ((2, 1), (3, 1), (5, 1), (5, 2)),
    "xuan5":  ((2, 1), (3, 1), (5, 1), (5, 2)),
    "xuan6":  ((2, 1), (3, 1), (5, 1)),
    "xuan7":  ((2, 1), (3, 1), (5, 1)),
    "xuan8":  ((2, 1), (3, 1), (5, 1)),
    "xuan9":  ((2, 1), (3, 1), (5, 1)),
    "xuan10": ((2, 1), (3, 1), (5, 1)),
}

# 胆拖缩水 grid: (dan_count, tuo_pool_extra, guarantee_drop)
# tuo_k = k - dan_count; tuo_pool_size = tuo_k + tuo_pool_extra; t = tuo_k - guarantee_drop
DAN_WHEEL_GRID: dict[str, tuple[tuple[int, int, int], ...]] = {
    "xuan1":  (),    # k=1, dan>=k 不可
    "xuan2":  (),    # k=2 → tuo_k=1 wheel 退化为 single
    "xuan3":  ((1, 2, 1), (1, 3, 1), (2, 2, 1)),    # k=3
    "xuan4":  ((1, 2, 1), (1, 3, 1), (2, 2, 1), (2, 3, 1)),
    "xuan5":  ((1, 2, 1), (1, 3, 1), (2, 3, 1), (2, 5, 1)),
    "xuan6":  ((1, 3, 1), (2, 3, 1), (2, 5, 1)),
    "xuan7":  ((1, 3, 1), (2, 3, 1), (2, 5, 1)),
    "xuan8":  ((1, 3, 1), (2, 3, 1), (2, 5, 1)),
    "xuan9":  ((1, 3, 1), (2, 3, 1), (2, 5, 1)),
    "xuan10": ((1, 3, 1), (2, 3, 1), (2, 5, 1)),
}

SOURCE = "stage39_topk30_union"
MULTIPLIER = 1
STAGE39_REPORT = "reports/experiments/v83_stage39_topk30_20260521/stage39_report.json"
ARCHIVE_ROOT = "reports/archive"
HISTORY_PATH = "data/raw/keno8_history.json"
MIN_ARCHIVE_FOR_ROLLING = 20  # archive 中已开奖样本 ≥ 此数则切到 rolling 模式
ROLLING_WINDOW = 60           # rolling 模式取最近 N 期已开奖样本

# Null baseline: deterministic random ranking per period (seed = period).
RANDOM_NULL_REPLICATES = 200
BOOTSTRAP_REPLICATES = 1000


# ---------------------------------------------------------------- data load

def _resolve_data_source(root: Path) -> dict[str, Any]:
    """决定用 archive rolling 模式 还是 v83 fallback 模式。

    返回 dict 含 mode / available_archive_count / chosen_source 等元信息。"""
    archive_dir = root / ARCHIVE_ROOT
    history_path = root / HISTORY_PATH
    if not history_path.exists():
        return {"mode": "v83_static", "reason": "history not found", "available_archive": 0}
    history = json.loads(history_path.read_text(encoding="utf-8"))
    settled_periods = {str(r.get("period")) for r in history if r.get("numbers")}
    settled_archive_count = 0
    if archive_dir.exists():
        for sub in archive_dir.iterdir():
            if not sub.is_dir():
                continue
            period = sub.name
            if period in settled_periods and (sub / "stage52_decision.json").exists():
                settled_archive_count += 1
    if settled_archive_count >= MIN_ARCHIVE_FOR_ROLLING:
        return {
            "mode": "archive_rolling",
            "reason": f"archive 含 {settled_archive_count} 期已开奖 stage52 决策",
            "available_archive": settled_archive_count,
            "rolling_window": ROLLING_WINDOW,
        }
    return {
        "mode": "v83_static",
        "reason": f"archive 只 {settled_archive_count} 期已开奖 < {MIN_ARCHIVE_FOR_ROLLING}，fallback 到 v83 stage39 静态 30 期",
        "available_archive": settled_archive_count,
    }


def _load_holdout_from_archive(root: Path) -> list[dict[str, Any]]:
    """从 reports/archive/<period>/stage52_decision.json 取每期 forward decision，
    join history actual_numbers 形成 rolling walk-forward holdout。"""
    history = json.loads((root / HISTORY_PATH).read_text(encoding="utf-8"))
    actual_by_period: dict[str, list[int]] = {
        str(r.get("period")): list(r.get("numbers") or []) for r in history if r.get("numbers")
    }
    archive_dir = root / ARCHIVE_ROOT
    rows: list[dict[str, Any]] = []
    for sub in sorted(archive_dir.iterdir(), reverse=True):
        if not sub.is_dir():
            continue
        period = sub.name
        if period not in actual_by_period:
            continue  # 未开奖
        decision_path = sub / "stage52_decision.json"
        if not decision_path.exists():
            continue
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        weighted: dict[int, float] = {}
        for ticket in decision.get("top_k") or []:
            score = float(ticket.get("score") or 0.0)
            for num in ticket.get("ticket") or []:
                weighted[int(num)] = weighted.get(int(num), 0.0) + score
        ranking = [num for num, _ in sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))]
        if not ranking:
            continue
        rows.append({
            "period": period,
            "actual_numbers": actual_by_period[period],
            "_ranking": ranking,
        })
        if len(rows) >= ROLLING_WINDOW:
            break
    rows.sort(key=lambda r: str(r.get("period")))
    return rows


def _load_holdout(holdout_dir: Path, stage39_report_path: Path) -> list[dict[str, Any]]:
    """Join real outcomes (holdout_30p) with wide ranking (stage39 top-30 union)."""
    stage39 = json.loads(stage39_report_path.read_text(encoding="utf-8"))
    ranking_by_period: dict[str, list[int]] = {}
    for dec in stage39.get("decisions") or []:
        period = str(dec.get("period"))
        weighted: dict[int, float] = {}
        for ticket in dec.get("top_k") or []:
            score = float(ticket.get("score") or 0.0)
            for num in ticket.get("ticket") or []:
                weighted[int(num)] = weighted.get(int(num), 0.0) + score
        ranking_by_period[period] = [
            num for num, _ in sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    rows: list[dict[str, Any]] = []
    for period_dir in sorted(holdout_dir.glob("*/")):
        prediction = period_dir / "prediction.json"
        if not prediction.exists():
            continue
        record = json.loads(prediction.read_text(encoding="utf-8"))
        period = str(record.get("period"))
        ranking = ranking_by_period.get(period)
        if not ranking:
            continue
        record["_ranking"] = ranking
        rows.append(record)
    rows.sort(key=lambda r: str(r.get("period")))
    return rows


def _ranking_for_record(record: Mapping[str, Any]) -> list[int]:
    return list(record.get("_ranking") or [])


def _random_ranking(period: str, length: int, replicate: int) -> list[int]:
    import random
    rng = random.Random(f"stage57_null_{period}_{replicate}")
    pool = list(range(1, 81))
    rng.shuffle(pool)
    return pool[:length]


# ---------------------------------------------------------------- builders

def _build_single(pool_ranking: Sequence[int], *, k: int) -> list[tuple[int, ...]] | None:
    if len(pool_ranking) < k:
        return None
    return [tuple(int(n) for n in pool_ranking[:k])]


def _build_fushi(pool_ranking: Sequence[int], *, k: int, pool_extra: int) -> list[tuple[int, ...]] | None:
    pool_size = k + pool_extra
    if len(pool_ranking) < pool_size:
        return None
    pool = [int(n) for n in pool_ranking[:pool_size]]
    return [tuple(c) for c in combinations(pool, k)]


def _build_dantuo(
    pool_ranking: Sequence[int],
    *,
    k: int,
    dan_count: int,
    tuo_extra: int,
    play: str,
) -> list[tuple[int, ...]] | None:
    tuo_count = k - dan_count + tuo_extra
    needed = dan_count + tuo_count
    if dan_count >= k or len(pool_ranking) < needed:
        return None
    dan = tuple(int(n) for n in pool_ranking[:dan_count])
    tuo = tuple(int(n) for n in pool_ranking[dan_count : needed])
    return list(expand_dantuo(dan, tuo, play=play))


def _build_wheel(
    pool_ranking: Sequence[int],
    *,
    k: int,
    pool_extra: int,
    guarantee_drop: int,
) -> list[tuple[int, ...]] | None:
    pool_size = k + pool_extra
    guarantee_t = k - guarantee_drop
    if guarantee_t < 1 or len(pool_ranking) < pool_size:
        return None
    pool = [int(n) for n in pool_ranking[:pool_size]]
    return greedy_cover_tickets(pool, k=k, t=guarantee_t)


def _build_dan_wheel(
    pool_ranking: Sequence[int],
    *,
    k: int,
    dan_count: int,
    tuo_pool_extra: int,
    guarantee_drop: int,
) -> list[tuple[int, ...]] | None:
    """胆拖缩水 (dan + wheel cover):
       前 dan_count 个号当胆（每张票必含），其余 (k - dan_count) 个位置在
       tuo 池上跑 cover design，保证 tuo 池中任意 t 个号都在某张票里。

       与普通胆拖（dan + full combination on tuo）的区别：tuo 部分用 cover
       design 压缩 → 票数大幅减少。"""
    if dan_count >= k or dan_count < 1:
        return None
    tuo_k = k - dan_count
    tuo_pool_size = tuo_k + tuo_pool_extra
    guarantee_t = tuo_k - guarantee_drop
    if guarantee_t < 1:
        return None
    needed = dan_count + tuo_pool_size
    if len(pool_ranking) < needed:
        return None
    dan = tuple(int(n) for n in pool_ranking[:dan_count])
    tuo_pool = [int(n) for n in pool_ranking[dan_count : needed]]
    # cover design on tuo: generate tuo_k-tickets that t-cover tuo_pool
    tuo_tickets = greedy_cover_tickets(tuo_pool, k=tuo_k, t=guarantee_t)
    # combine: every tuo_ticket + dan = one final k-ticket
    return [tuple(sorted(set(dan) | set(t))) for t in tuo_tickets]


# ---------------------------------------------------------------- sweep

@dataclass
class PeriodRow:
    period: str
    ticket_count: int
    stake: float
    gross_prize: float
    net_profit: float
    roi: float
    best_hits: int
    hit_histogram: dict[int, int]


def _evaluate_config(
    holdout: Sequence[Mapping[str, Any]],
    *,
    play: str,
    mode: str,
    config_meta: dict[str, Any],
    builder,
    return_period_nets: bool = False,
) -> dict[str, Any] | None:
    rows: list[PeriodRow] = []
    period_details: list[dict[str, Any]] = []
    for record in holdout:
        period = str(record.get("period"))
        actual = set(int(n) for n in record.get("actual_numbers") or [])
        ranking = _ranking_for_record(record)
        tickets = builder(ranking)
        if not tickets:
            return None  # config does not apply
        ev = evaluate_tickets(tickets, actual, play=play, multiplier=MULTIPLIER)
        # Per-ticket breakdown: which tickets hit and earned how much.
        ticket_outcomes = []
        for tk in tickets:
            tk_set = set(int(n) for n in tk)
            hits = len(tk_set & actual)
            prize = prize_for_hits(play, hits, MULTIPLIER)
            if prize > 0 or hits >= 1:
                ticket_outcomes.append({
                    "ticket": sorted(tk_set),
                    "hits": hits,
                    "prize": round(prize, 2),
                })
        ticket_outcomes.sort(key=lambda x: (-x["prize"], -x["hits"]))
        period_details.append({
            "period": period,
            "actual_numbers": sorted(actual),
            "ticket_count": ev.bet_count,
            "stake": round(ev.stake, 2),
            "gross_prize": round(ev.gross_prize, 2),
            "net_profit": round(ev.net_profit, 2),
            "best_hits": max(ev.hit_histogram.keys()) if ev.hit_histogram else 0,
            "hit_histogram": {str(k): v for k, v in sorted(ev.hit_histogram.items(), reverse=True)},
            # only include winning / partial-hit ticket samples to avoid huge JSON
            "winning_tickets": ticket_outcomes[:10],
            "winning_ticket_total": len([x for x in ticket_outcomes if x["prize"] > 0]),
        })
        rows.append(PeriodRow(
            period=period,
            ticket_count=ev.bet_count,
            stake=ev.stake,
            gross_prize=ev.gross_prize,
            net_profit=ev.net_profit,
            roi=ev.roi,
            best_hits=max(ev.hit_histogram.keys()) if ev.hit_histogram else 0,
            hit_histogram=dict(ev.hit_histogram),
        ))
    summary = _summarize_rows(rows, play=play, mode=mode, config_meta=config_meta)
    summary["period_details"] = period_details
    if return_period_nets:
        summary["_period_nets"] = [r.net_profit for r in rows]
    return summary


def _evaluate_null(
    holdout: Sequence[Mapping[str, Any]],
    *,
    play: str,
    builder,
    replicates: int,
) -> dict[str, Any] | None:
    """Run the same builder against random rankings and return null distribution stats.

    Returns ROI per replicate (over 30 periods) so we can compute a one-sided
    p-value: P(null_roi >= model_roi).
    """
    null_rois: list[float] = []
    null_period_nets_avg: list[float] = []
    for rep in range(replicates):
        total_stake = 0.0
        total_net = 0.0
        period_nets_this_rep: list[float] = []
        applicable = True
        for record in holdout:
            period = str(record.get("period"))
            actual = set(int(n) for n in record.get("actual_numbers") or [])
            ranking = _random_ranking(period, length=60, replicate=rep)
            tickets = builder(ranking)
            if not tickets:
                applicable = False
                break
            ev = evaluate_tickets(tickets, actual, play=play, multiplier=MULTIPLIER)
            total_stake += ev.stake
            total_net += ev.net_profit
            period_nets_this_rep.append(ev.net_profit)
        if not applicable:
            return None
        null_rois.append(total_net / total_stake if total_stake else 0.0)
        null_period_nets_avg.append(total_net)
    null_rois.sort()
    return {
        "replicates": replicates,
        "null_roi_mean": round(sum(null_rois) / len(null_rois), 6),
        "null_roi_p05": round(null_rois[int(0.05 * len(null_rois))], 6),
        "null_roi_p50": round(null_rois[len(null_rois) // 2], 6),
        "null_roi_p95": round(null_rois[int(0.95 * len(null_rois))], 6),
        "null_roi_max": round(null_rois[-1], 6),
        "null_net_mean": round(sum(null_period_nets_avg) / len(null_period_nets_avg), 2),
    }


def _pvalue_vs_null(model_roi: float, null_rois: Sequence[float]) -> float:
    """One-sided p-value: P(null_roi >= model_roi).  Add-one smoothing."""
    if not null_rois:
        return 1.0
    geq = sum(1 for x in null_rois if x >= model_roi)
    return (geq + 1) / (len(null_rois) + 1)


def _summarize_rows(
    rows: Sequence[PeriodRow],
    *,
    play: str,
    mode: str,
    config_meta: dict[str, Any],
) -> dict[str, Any]:
    period_count = len(rows)
    total_stake = sum(r.stake for r in rows)
    total_payout = sum(r.gross_prize for r in rows)
    total_net = sum(r.net_profit for r in rows)
    period_nets = [r.net_profit for r in rows]
    period_stakes = [r.stake for r in rows]
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    losing = 0
    longest_losing = 0
    for net in period_nets:
        cum += net
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
        if net < 0:
            losing += 1
            longest_losing = max(longest_losing, losing)
        else:
            losing = 0
    payout_periods = sum(1 for r in rows if r.gross_prize > 0)
    boot = _paired_bootstrap_ci(period_nets, period_stakes, replicates=BOOTSTRAP_REPLICATES)
    return {
        "play": play,
        "mode": mode,
        "config": config_meta,
        "period_count": period_count,
        "ticket_count_per_period": rows[0].ticket_count if rows else 0,
        "total_stake": round(total_stake, 2),
        "total_payout": round(total_payout, 2),
        "total_net": round(total_net, 2),
        "roi": round(total_net / total_stake, 6) if total_stake else 0.0,
        "payout_periods": payout_periods,
        "payout_rate": round(payout_periods / period_count, 4) if period_count else 0.0,
        "best_period_net": round(max(period_nets), 2) if period_nets else 0.0,
        "worst_period_net": round(min(period_nets), 2) if period_nets else 0.0,
        "max_drawdown": round(max_dd, 2),
        "longest_losing_streak": longest_losing,
        "best_hits_distribution": _hits_distribution(rows),
        "bootstrap_roi_p05": boot["p05"],
        "bootstrap_roi_p50": boot["p50"],
        "bootstrap_roi_p95": boot["p95"],
        "bootstrap_p_roi_positive": boot["p_positive"],
    }


def _paired_bootstrap_ci(
    period_nets: Sequence[float],
    period_stakes: Sequence[float],
    *,
    replicates: int,
) -> dict[str, float]:
    """Resample 30 periods with replacement, recompute ROI."""
    import random
    n = len(period_nets)
    if n == 0:
        return {"p05": 0.0, "p50": 0.0, "p95": 0.0, "p_positive": 1.0}
    rng = random.Random("stage57_bootstrap")
    rois: list[float] = []
    positive = 0
    for _ in range(replicates):
        idx = [rng.randrange(n) for _ in range(n)]
        net = sum(period_nets[i] for i in idx)
        stake = sum(period_stakes[i] for i in idx)
        roi = net / stake if stake else 0.0
        rois.append(roi)
        if roi > 0:
            positive += 1
    rois.sort()
    return {
        "p05": round(rois[int(0.05 * replicates)], 6),
        "p50": round(rois[replicates // 2], 6),
        "p95": round(rois[int(0.95 * replicates)], 6),
        "p_positive": round(positive / replicates, 4),
    }


def _hits_distribution(rows: Sequence[PeriodRow]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        key = str(r.best_hits)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -int(kv[0])))


def sweep(holdout_dir: Path, stage39_report_path: Path, root: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (configs, holdout, source_info)."""
    if root is None:
        root = Path(__file__).resolve().parents[2]
    source_info = _resolve_data_source(root)
    print(f"[stage57] data source: {source_info['mode']} — {source_info['reason']}")
    if source_info["mode"] == "archive_rolling":
        holdout = _load_holdout_from_archive(root)
        print(f"[stage57] loaded {len(holdout)} archived periods (rolling, target_period 即开奖期 join history)")
    else:
        holdout = _load_holdout(holdout_dir, stage39_report_path)
        print(f"[stage57] loaded {len(holdout)} holdout periods (v83 stage39 static 30-period holdout)")
    source_info["actual_periods_used"] = len(holdout)
    source_info["period_range"] = [str(holdout[0].get("period")) if holdout else None,
                                    str(holdout[-1].get("period")) if holdout else None]
    if holdout:
        min_rank = min(len(r["_ranking"]) for r in holdout)
        mean_rank = sum(len(r["_ranking"]) for r in holdout) / len(holdout)
        print(f"[stage57] ranking length per period: min={min_rank} mean={mean_rank:.1f}")
        source_info["ranking_length_min"] = min_rank
        source_info["ranking_length_mean"] = round(mean_rank, 1)
    configs: list[dict[str, Any]] = []

    def _record(result: dict[str, Any] | None, builder) -> None:
        if result is None:
            return
        result["_builder"] = builder
        configs.append(result)

    for play in PLAYS:
        k = PLAY_SIZE[play]
        # single
        b = lambda r, _k=k: _build_single(r, k=_k)
        _record(_evaluate_config(
            holdout, play=play, mode="single",
            config_meta={"k": k}, builder=b,
        ), b)

        # fushi
        for pool_extra in FUSHI_POOL_EXTRA:
            pool_size = k + pool_extra
            b = lambda r, _k=k, _e=pool_extra: _build_fushi(r, k=_k, pool_extra=_e)
            _record(_evaluate_config(
                holdout, play=play, mode="fushi",
                config_meta={"k": k, "pool_size": pool_size, "ticket_count": _binom(pool_size, k)},
                builder=b,
            ), b)

        # dantuo
        for dan_count, tuo_extra in DANTUO_GRID:
            tuo_count = k - dan_count + tuo_extra
            if dan_count >= k:
                continue
            b = lambda r, _k=k, _d=dan_count, _te=tuo_extra, _p=play: _build_dantuo(
                r, k=_k, dan_count=_d, tuo_extra=_te, play=_p,
            )
            _record(_evaluate_config(
                holdout, play=play, mode="dantuo",
                config_meta={
                    "k": k, "dan_count": dan_count,
                    "tuo_count": tuo_count,
                    "ticket_count": _binom(tuo_count, k - dan_count),
                },
                builder=b,
            ), b)

        # wheel cover
        for pool_extra, guarantee_drop in WHEEL_GRID[play]:
            pool_size = k + pool_extra
            t = k - guarantee_drop
            try:
                tc = len(greedy_cover_tickets(list(range(1, pool_size + 1)), k=k, t=t))
            except ValueError:
                continue
            b = lambda r, _k=k, _pe=pool_extra, _gd=guarantee_drop: _build_wheel(
                r, k=_k, pool_extra=_pe, guarantee_drop=_gd,
            )
            _record(_evaluate_config(
                holdout, play=play, mode="wheel_cover",
                config_meta={
                    "k": k, "pool_size": pool_size,
                    "guarantee_t": t,
                    "ticket_count": tc,
                    "wheel_label": f"{pool_size}保{t}",
                },
                builder=b,
            ), b)

        # dan + wheel cover (胆拖缩水)
        for dan_count, tuo_pool_extra, guarantee_drop in DAN_WHEEL_GRID[play]:
            if dan_count >= k:
                continue
            tuo_k = k - dan_count
            tuo_pool_size = tuo_k + tuo_pool_extra
            t_tuo = tuo_k - guarantee_drop
            if t_tuo < 1 or tuo_pool_size < tuo_k:
                continue
            try:
                tc = len(greedy_cover_tickets(list(range(1, tuo_pool_size + 1)), k=tuo_k, t=t_tuo))
            except ValueError:
                continue
            b = lambda r, _k=k, _d=dan_count, _te=tuo_pool_extra, _gd=guarantee_drop: _build_dan_wheel(
                r, k=_k, dan_count=_d, tuo_pool_extra=_te, guarantee_drop=_gd,
            )
            _record(_evaluate_config(
                holdout, play=play, mode="dan_wheel",
                config_meta={
                    "k": k, "dan_count": dan_count,
                    "tuo_pool_size": tuo_pool_size,
                    "tuo_guarantee_t": t_tuo,
                    "ticket_count": tc,
                    "wheel_label": f"{dan_count}胆+{tuo_pool_size}保{t_tuo}",
                },
                builder=b,
            ), b)

        print(f"[stage57] {play} done · running total configs = {len(configs)}")
    return configs, holdout, source_info


def null_gate_top_configs(
    configs: list[dict[str, Any]],
    holdout: Sequence[Mapping[str, Any]],
    *,
    top_n: int,
    replicates: int,
) -> None:
    """For top-n by ROI, run `replicates` random-ranking null replicates and
    attach null stats + p-value to each."""
    top = sorted(configs, key=lambda c: -c["roi"])[:top_n]
    for i, cfg in enumerate(top, 1):
        builder = cfg["_builder"]
        play = cfg["play"]
        print(f"[stage57] null gate {i}/{len(top)} · {play}/{cfg['mode']} (replicates={replicates})")
        null_rois: list[float] = []
        for rep in range(replicates):
            total_stake = 0.0
            total_net = 0.0
            applicable = True
            for record in holdout:
                period = str(record.get("period"))
                actual = set(int(n) for n in record.get("actual_numbers") or [])
                ranking = _random_ranking(period, length=60, replicate=rep)
                tickets = builder(ranking)
                if not tickets:
                    applicable = False
                    break
                ev = evaluate_tickets(tickets, actual, play=play, multiplier=MULTIPLIER)
                total_stake += ev.stake
                total_net += ev.net_profit
            if not applicable:
                break
            null_rois.append(total_net / total_stake if total_stake else 0.0)
        if null_rois:
            null_rois.sort()
            p_geq = sum(1 for r in null_rois if r >= cfg["roi"])
            cfg["null_replicates"] = len(null_rois)
            cfg["null_roi_mean"] = round(sum(null_rois) / len(null_rois), 6)
            cfg["null_roi_p05"] = round(null_rois[int(0.05 * len(null_rois))], 6)
            cfg["null_roi_p50"] = round(null_rois[len(null_rois) // 2], 6)
            cfg["null_roi_p95"] = round(null_rois[int(0.95 * len(null_rois))], 6)
            cfg["null_roi_max"] = round(null_rois[-1], 6)
            cfg["null_p_value"] = round((p_geq + 1) / (len(null_rois) + 1), 6)
            cfg["null_lift"] = round(cfg["roi"] - cfg["null_roi_mean"], 6)
            cfg["null_pass"] = cfg["null_p_value"] < 0.05


def _binom(n: int, r: int) -> int:
    from math import comb
    return comb(n, r) if 0 <= r <= n else 0


# ---------------------------------------------------------------- report

def write_report(configs: Sequence[dict[str, Any]], output_dir: Path, *, source_info: dict[str, Any] | None = None) -> dict[str, Any]:
    cleaned = []
    for c in configs:
        c2 = {k: v for k, v in c.items() if not k.startswith("_")}
        cleaned.append(c2)
    payload = {
        "stage": "stage57_wheeling_systems",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": SOURCE,
        "source_info": source_info or {},
        "multiplier": MULTIPLIER,
        "config_count": len(cleaned),
        "configs": cleaned,
        "top_by_roi": sorted(cleaned, key=lambda c: -c["roi"])[:30],
        "profitable_count": sum(1 for c in cleaned if c["roi"] > 0),
        "null_validated_count": sum(1 for c in cleaned if c.get("null_pass")),
        "play_summary": _per_play_summary(cleaned),
        "mode_summary": _per_mode_summary(cleaned),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage57_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage57_summary.md").write_text(_markdown(payload), encoding="utf-8")
    return payload


def _per_play_summary(configs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for play in PLAYS:
        rows = [c for c in configs if c["play"] == play]
        if not rows:
            continue
        best = max(rows, key=lambda c: c["roi"])
        out[play] = {
            "configs": len(rows),
            "profitable": sum(1 for c in rows if c["roi"] > 0),
            "best_roi": best["roi"],
            "best_mode": best["mode"],
            "best_config": best["config"],
            "best_total_net": best["total_net"],
        }
    return out


def _per_mode_summary(configs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    modes = sorted({c["mode"] for c in configs})
    out: dict[str, Any] = {}
    for mode in modes:
        rows = [c for c in configs if c["mode"] == mode]
        if not rows:
            continue
        best = max(rows, key=lambda c: c["roi"])
        out[mode] = {
            "configs": len(rows),
            "profitable": sum(1 for c in rows if c["roi"] > 0),
            "best_roi": best["roi"],
            "best_play": best["play"],
            "best_config": best["config"],
            "best_total_net": best["total_net"],
        }
    return out


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage57 · 缩水 / 复式 / 胆拖系统化回测",
        "",
        f"- 生成时间: {payload['generated_at']}",
        f"- 信号来源: `{payload['source']}` (stage39 top-30 verifier-weighted union)",
        f"- 倍数: {payload['multiplier']}x",
        f"- 配置总数: {payload['config_count']}",
        f"- 盈利配置数 (ROI > 0): **{payload['profitable_count']}**",
        f"- Null-gate 通过 (p<0.05, 仅 top-20 评估): **{payload['null_validated_count']}**",
        "",
        "## 按 ROI 排名前 30",
        "",
        "| # | play | mode | 配置 | 票/期 | 总投入 | 总返奖 | 净盈亏 | ROI | boot p_pos | null_p | 中奖期 | 最大回撤 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, c in enumerate(payload["top_by_roi"], 1):
        cfg = c["config"]
        cfg_str = _config_label(c["mode"], cfg)
        null_p = c.get("null_p_value")
        null_p_str = f"{null_p:.3f}" if null_p is not None else "—"
        lines.append(
            f"| {i} | {c['play']} | {c['mode']} | {cfg_str} | "
            f"{c['ticket_count_per_period']} | {c['total_stake']:.0f} | "
            f"{c['total_payout']:.0f} | {c['total_net']:+.0f} | "
            f"{c['roi']:+.2%} | {c.get('bootstrap_p_roi_positive', 0):.2f} | {null_p_str} | "
            f"{c['payout_periods']}/{c['period_count']} | "
            f"{c['max_drawdown']:.0f} |"
        )

    lines.extend([
        "",
        "## 按玩法 (xuan5..xuan10) 各自最佳",
        "",
        "| play | configs | profitable | best_mode | best_config | best_ROI | best_net |",
        "|---|---:|---:|---|---|---:|---:|",
    ])
    for play, info in payload["play_summary"].items():
        lines.append(
            f"| {play} | {info['configs']} | {info['profitable']} | "
            f"{info['best_mode']} | {_config_label(info['best_mode'], info['best_config'])} | "
            f"{info['best_roi']:+.2%} | {info['best_total_net']:+.0f} |"
        )

    lines.extend([
        "",
        "## 按 mode (single / fushi / dantuo / wheel_cover) 最佳",
        "",
        "| mode | configs | profitable | best_play | best_config | best_ROI | best_net |",
        "|---|---:|---:|---|---|---:|---:|",
    ])
    for mode, info in payload["mode_summary"].items():
        lines.append(
            f"| {mode} | {info['configs']} | {info['profitable']} | "
            f"{info['best_play']} | {_config_label(mode, info['best_config'])} | "
            f"{info['best_roi']:+.2%} | {info['best_total_net']:+.0f} |"
        )

    lines.extend([
        "",
        "## 解读",
        "",
        "- 所有 ROI 来自 30 期实际开奖号码 (2026099-2026128) × stage39 top-30 union",
        "- 倍数 = 1x；倍数 N 倍对 ROI 严格中性，仅放大方差",
        "- `boot p_pos` = paired bootstrap 1000 次 resample 中 ROI > 0 的比例（≈ 真 ROI 为正的可信度）",
        "- `null_p` = top-20 配置对照 50 次随机 ranking baseline 的 one-sided p-value",
        "  - null_p < 0.05 才能算作「信号显著」，否则可能是 fushi/wheel 自带方差红利",
        "- wheel_cover (`v保t`) 用贪心 set-cover 近似最优覆盖，保证 pool 中任意 t 个号都出现在某张票上",
        "- xuan9 / xuan10 一等奖浮动，本实验中保守视为 0（即 ROI 下界）",
        "- 30 期数据量小，hit5/6 概率低；ROI > 0 不等于长期盈利",
    ])
    return "\n".join(lines).rstrip() + "\n"


def _config_label(mode: str, cfg: Mapping[str, Any]) -> str:
    if mode == "single":
        return f"k={cfg['k']}"
    if mode == "fushi":
        return f"pool={cfg['pool_size']} ({cfg['ticket_count']}注)"
    if mode == "dantuo":
        return f"dan={cfg['dan_count']} tuo={cfg['tuo_count']} ({cfg['ticket_count']}注)"
    if mode == "wheel_cover":
        return f"{cfg['wheel_label']} ({cfg['ticket_count']}注)"
    if mode == "dan_wheel":
        return f"{cfg['wheel_label']} ({cfg['ticket_count']}注)"
    return json.dumps(cfg, ensure_ascii=False)


# ---------------------------------------------------------------- main

def main() -> None:
    root = Path(__file__).resolve().parents[2]
    holdout_dir = root / "reports" / "holdout_30p"
    stage39_report = root / STAGE39_REPORT
    output_dir = root / "reports" / "stage57_wheeling"
    configs, holdout, source_info = sweep(holdout_dir, stage39_report, root=root)
    print(f"[stage57] sweep done · configs={len(configs)}")
    null_gate_top_configs(configs, holdout, top_n=20, replicates=50)
    payload = write_report(configs, output_dir, source_info=source_info)
    print(f"[stage57] done · source={source_info['mode']} configs={payload['config_count']} profitable={payload['profitable_count']} null_validated={payload['null_validated_count']}")
    print(f"[stage57] report: {output_dir/'stage57_summary.md'}")


if __name__ == "__main__":
    main()
