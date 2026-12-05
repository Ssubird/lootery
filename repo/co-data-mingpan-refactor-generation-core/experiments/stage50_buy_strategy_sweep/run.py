"""Stage50: 快乐8 购买策略 sweep.

两个独立子实验：

(A) 历史回测（30 期 holdout）— 拿真实开奖数据算实际 ROI
    sources: stage40_union (从 reports/holdout_30p/<period>/prediction.json 的
             portfolio 票号 union 排序), random_baseline
    plays: xuan1, xuan2, xuan3, xuan4, xuan5, xuan6
    modes: single / fushi (pool=play+2) / dantuo (dan=1, tuo=play+1)
    multipliers: 1, 5, 10
    输出: per-config ROI / 中奖期数 / max drawdown / longest_losing_streak

(B) 当期 forward 推荐（target 2026131）— 没有 ground truth，用期望值排序
    sources: mingpan_pool12 / data_pool12 / fusion_pool12 / residual_pool12
    plays: xuan1..xuan8
    modes: same
    multipliers: 1, 5, 10
    输出: 每个组合的 stake / expected_payout / expected_net / 推荐排名

注意：
    所有 payout 直接读 PAYOUT_TABLES (xuan1..xuan8，由 src/co_data_mingpan/
    constants.py 和 src/co_data_mingpan/evaluation/roi.py 定义)
    xuan9/xuan10 因含浮动奖金不参与，与现有 ROI 模块保持一致。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import BASE_STAKE
from co_data_mingpan.evaluation.roi import (
    PAYOUT_TABLES,
    PLAY_SIZE,
    evaluate_tickets,
    expand_dantuo,
    normalize_play,
    prize_for_hits,
    random_hit_distribution,
)

HISTORICAL_PLAYS = ("xuan1", "xuan2", "xuan3", "xuan4", "xuan5", "xuan6")
FORWARD_PLAYS = ("xuan1", "xuan2", "xuan3", "xuan4", "xuan5", "xuan6", "xuan7", "xuan8")
DEFAULT_MULTIPLIERS = (1, 5, 10)
FUSHI_POOL_EXTRA = 2
DANTUO_DAN = 1
DANTUO_TUO_EXTRA = 2
HISTORICAL_SOURCES = ("stage40_union", "random_baseline")
FORWARD_SOURCES = ("mingpan", "data", "fusion", "residual", "cross_consensus")

# Archive rolling 与 stage57 同一逻辑：≥ MIN_ARCHIVE_FOR_ROLLING 期已开奖
# stage52 决策被归档后，切到 "最近 N 期 archive 滚动" 模式。
ARCHIVE_ROOT = "reports/archive"
HISTORY_PATH = "data/raw/keno8_history.json"
MIN_ARCHIVE_FOR_ROLLING = 20
ROLLING_WINDOW = 60


@dataclass(frozen=True)
class Stage50Config:
    holdout_dir: Path
    daily_report_path: Path
    output_dir: Path
    multipliers: tuple[int, ...] = DEFAULT_MULTIPLIERS
    project_root: Path | None = None  # 用于解析 archive；None → 默认 ROOT


def run(config: Stage50Config) -> dict[str, Any]:
    project_root = config.project_root or _default_root()
    source_info = _resolve_data_source(project_root)
    if source_info["mode"] == "archive_rolling":
        holdout_periods = _load_holdout_from_archive(project_root)
    else:
        holdout_periods = _load_holdout(config.holdout_dir)
    historical = _historical_sweep(holdout_periods, config.multipliers)
    daily = json.loads(config.daily_report_path.read_text(encoding="utf-8"))
    forward = _forward_sweep(daily, config.multipliers)
    payload = {
        "stage": "stage50_buy_strategy_sweep",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_info": {
            **source_info,
            "period_count": len(holdout_periods),
            "period_range": [
                str(holdout_periods[0].get("period")) if holdout_periods else "",
                str(holdout_periods[-1].get("period")) if holdout_periods else "",
            ],
        },
        "config": {
            "multipliers": list(config.multipliers),
            "historical_plays": list(HISTORICAL_PLAYS),
            "forward_plays": list(FORWARD_PLAYS),
            "fushi_pool_extra": FUSHI_POOL_EXTRA,
            "dantuo_dan": DANTUO_DAN,
            "dantuo_tuo_extra": DANTUO_TUO_EXTRA,
            "base_stake": BASE_STAKE,
        },
        "historical_summary": _summarize_configs(historical, key="historical"),
        "historical_top": _rank_configs(historical, top=20),
        "historical_configs": historical,
        "forward_summary": {
            "target_period": forward.get("target_period"),
            "configs_count": len(forward.get("configs") or []),
        },
        "forward_top": _rank_forward(forward.get("configs") or [], top=20),
        "forward_configs": forward.get("configs") or [],
    }
    _write(payload, config.output_dir)
    return payload


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- adaptive holdout

def _resolve_data_source(root: Path) -> dict[str, Any]:
    """与 stage57 _resolve_data_source 同逻辑：归档 ≥ 20 期已开奖时用 rolling。"""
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
        "reason": (
            f"archive 只 {settled_archive_count} 期已开奖 < {MIN_ARCHIVE_FOR_ROLLING}，"
            f"fallback 到 holdout_30p/ 静态 30 期"
        ),
        "available_archive": settled_archive_count,
    }


def _load_holdout_from_archive(root: Path) -> list[dict[str, Any]]:
    """读 reports/archive/<period>/stage52_decision.json，转 prediction-like record."""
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
            continue
        decision_path = sub / "stage52_decision.json"
        if not decision_path.exists():
            continue
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        # stage52 top_k schema: [{"ticket": [..], "score": ..}, ...]
        # 转成 stage40-prediction schema: [{"ticket": [..], "verifier_score": ..}]
        tickets = [
            {
                "ticket": list(t.get("ticket") or []),
                "verifier_score": float(t.get("score") or 0.0),
            }
            for t in (decision.get("top_k") or [])
            if t.get("ticket")
        ]
        if not tickets:
            continue
        rows.append({
            "period": period,
            "actual_numbers": actual_by_period[period],
            "tickets": tickets,
        })
        if len(rows) >= ROLLING_WINDOW:
            break
    rows.sort(key=lambda r: str(r.get("period")))
    return rows


# ---------------------------------------------------------------- holdout io

def _load_holdout(holdout_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for period_dir in sorted(holdout_dir.glob("*/")):
        prediction = period_dir / "prediction.json"
        if not prediction.exists():
            continue
        rows.append(json.loads(prediction.read_text(encoding="utf-8")))
    rows.sort(key=lambda r: str(r.get("period")))
    return rows


def _stage40_union_ranked(record: Mapping[str, Any]) -> list[int]:
    weighted: dict[int, float] = {}
    for ticket in record.get("tickets") or []:
        score = float(ticket.get("verifier_score") or 0.0)
        for num in ticket.get("ticket") or []:
            weighted[int(num)] = weighted.get(int(num), 0.0) + score
    return [num for num, _ in sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))]


# ---------------------------------------------------------------- historical

def _historical_sweep(periods: Sequence[Mapping[str, Any]], multipliers: Sequence[int]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for source in HISTORICAL_SOURCES:
        for play in HISTORICAL_PLAYS:
            play_size = PLAY_SIZE[play]
            for mode, builder in _bet_mode_builders(play_size):
                for mult in multipliers:
                    rows = _evaluate_historical_config(
                        periods, source=source, play=play, mode=mode, builder=builder, multiplier=mult,
                    )
                    if not rows:
                        continue
                    configs.append(_summarize_historical_rows(rows, source=source, play=play, mode=mode, multiplier=mult))
    return configs


def _bet_mode_builders(play_size: int):
    yield "single", _make_single_builder(play_size)
    yield "fushi", _make_fushi_builder(play_size, play_size + FUSHI_POOL_EXTRA)
    if DANTUO_DAN < play_size:
        tuo_count = max(play_size - DANTUO_DAN, 1) + DANTUO_TUO_EXTRA
        yield "dantuo", _make_dantuo_builder(play_size, DANTUO_DAN, tuo_count)


def _make_single_builder(play_size: int):
    def build(ranking: Sequence[int], play: str) -> tuple[tuple[int, ...], ...] | None:
        if len(ranking) < play_size:
            return None
        return (tuple(int(n) for n in ranking[:play_size]),)
    return build


def _make_fushi_builder(play_size: int, pool_size: int):
    def build(ranking: Sequence[int], play: str) -> tuple[tuple[int, ...], ...] | None:
        if len(ranking) < pool_size:
            return None
        pool = tuple(int(n) for n in ranking[:pool_size])
        return tuple(tuple(combo) for combo in combinations(pool, play_size))
    return build


def _make_dantuo_builder(play_size: int, dan_count: int, tuo_count: int):
    width = dan_count + tuo_count
    def build(ranking: Sequence[int], play: str) -> tuple[tuple[int, ...], ...] | None:
        if len(ranking) < width:
            return None
        dan = tuple(int(n) for n in ranking[:dan_count])
        tuo = tuple(int(n) for n in ranking[dan_count : width])
        return expand_dantuo(dan, tuo, play=play)
    return build


def _evaluate_historical_config(
    periods: Sequence[Mapping[str, Any]],
    *,
    source: str,
    play: str,
    mode: str,
    builder,
    multiplier: int,
) -> list[dict[str, Any]]:
    play_size = PLAY_SIZE[play]
    rows: list[dict[str, Any]] = []
    for record in periods:
        period = str(record.get("period"))
        actual = set(int(n) for n in record.get("actual_numbers") or [])
        ranking = _ranking_for_source(source, record, period, play_size)
        if ranking is None:
            continue
        tickets = builder(ranking, play)
        if not tickets:
            continue
        evaluation = evaluate_tickets(tickets, actual, play=play, multiplier=multiplier)
        gross_net = evaluation.gross_prize - evaluation.stake
        rows.append({
            "period": period,
            "ticket_count": evaluation.bet_count,
            "stake": evaluation.stake,
            "gross_prize": evaluation.gross_prize,
            "net_profit": round(gross_net, 4),
            "roi": evaluation.gross_roi,
            "best_hits": max(evaluation.hit_histogram.keys()) if evaluation.hit_histogram else 0,
            "hit_histogram": dict(evaluation.hit_histogram),
        })
    return rows


def _ranking_for_source(source: str, record: Mapping[str, Any], period: str, play_size: int) -> list[int] | None:
    if source == "stage40_union":
        ranking = _stage40_union_ranked(record)
        return ranking if len(ranking) >= play_size else None
    if source == "random_baseline":
        return _deterministic_random_ranking(period, play_size + FUSHI_POOL_EXTRA)
    return None


def _deterministic_random_ranking(period: str, count: int) -> list[int]:
    import random
    rng = random.Random(f"stage50_random_{period}")
    return rng.sample(range(1, 81), max(count, 12))


def _summarize_historical_rows(rows: Sequence[Mapping[str, Any]], *, source: str, play: str, mode: str, multiplier: int) -> dict[str, Any]:
    period_count = len(rows)
    total_stake = sum(r["stake"] for r in rows)
    total_payout = sum(r["gross_prize"] for r in rows)
    total_net = sum(r["net_profit"] for r in rows)
    hit_periods = sum(1 for r in rows if r["best_hits"] > 0 and r["gross_prize"] > 0)
    payout_periods = sum(1 for r in rows if r["gross_prize"] > 0)
    period_nets = [r["net_profit"] for r in rows]
    cumulative_net = 0.0
    peak = 0.0
    max_drawdown = 0.0
    losing_streak = 0
    longest_losing_streak = 0
    for net in period_nets:
        cumulative_net += net
        if cumulative_net > peak:
            peak = cumulative_net
        drawdown = peak - cumulative_net
        if drawdown > max_drawdown:
            max_drawdown = drawdown
        if net < 0:
            losing_streak += 1
            longest_losing_streak = max(longest_losing_streak, losing_streak)
        else:
            losing_streak = 0
    return {
        "source": source,
        "play": play,
        "mode": mode,
        "multiplier": multiplier,
        "period_count": period_count,
        "ticket_count_per_period_max": max((r["ticket_count"] for r in rows), default=0),
        "total_stake": round(total_stake, 2),
        "total_payout": round(total_payout, 2),
        "total_net": round(total_net, 2),
        "roi": round(total_net / total_stake, 6) if total_stake else 0.0,
        "hit_periods": hit_periods,
        "payout_periods": payout_periods,
        "payout_rate": round(payout_periods / period_count, 4) if period_count else 0.0,
        "best_period_net": round(max(period_nets), 2) if period_nets else 0.0,
        "worst_period_net": round(min(period_nets), 2) if period_nets else 0.0,
        "max_drawdown": round(max_drawdown, 2),
        "longest_losing_streak": longest_losing_streak,
    }


def _summarize_configs(configs: Sequence[Mapping[str, Any]], *, key: str) -> dict[str, Any]:
    if not configs:
        return {"configs_count": 0}
    return {
        "configs_count": len(configs),
        "profitable_configs": sum(1 for c in configs if c["roi"] > 0),
        "best_roi_config": max(configs, key=lambda c: c["roi"]),
        "worst_roi_config": min(configs, key=lambda c: c["roi"]),
        "median_roi": round(sorted(c["roi"] for c in configs)[len(configs) // 2], 6),
    }


def _rank_configs(configs: Sequence[Mapping[str, Any]], *, top: int) -> list[dict[str, Any]]:
    return sorted(configs, key=lambda c: -c["roi"])[:top]


# ---------------------------------------------------------------- forward

def _forward_sweep(daily: Mapping[str, Any], multipliers: Sequence[int]) -> dict[str, Any]:
    target_period = str((daily.get("target") or {}).get("period") or "")
    sources_map = _collect_forward_sources(daily)
    configs: list[dict[str, Any]] = []
    for source_name in FORWARD_SOURCES:
        ranking = sources_map.get(source_name)
        if not ranking:
            continue
        for play in FORWARD_PLAYS:
            play_size = PLAY_SIZE[play]
            for mode, builder in _bet_mode_builders(play_size):
                for mult in multipliers:
                    tickets = builder(ranking, play)
                    if not tickets:
                        continue
                    configs.append(_forward_evaluate(
                        tickets, source=source_name, play=play, mode=mode, multiplier=mult,
                    ))
    return {"target_period": target_period, "configs": configs}


def _collect_forward_sources(daily: Mapping[str, Any]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    pool12_by_key: dict[str, list[int]] = {}
    for line in daily.get("three_lines") or []:
        key = str(line.get("key"))
        pool12 = [int(n) for n in (line.get("pool12") or [])]
        if pool12:
            pool12_by_key[key] = pool12
            out[key] = pool12
    for entry in daily.get("experiment_lines") or []:
        if entry.get("source") == "residual_attention":
            pool12 = [int(n) for n in (entry.get("ticket") or {}).get("pool12") or []]
            if pool12:
                pool12_by_key["residual"] = pool12
                out["residual"] = pool12
    if pool12_by_key:
        out["cross_consensus"] = _cross_consensus(pool12_by_key)
    return out


def _cross_consensus(pool12_by_key: Mapping[str, Sequence[int]]) -> list[int]:
    counter: dict[int, int] = {}
    for pool in pool12_by_key.values():
        for num in pool:
            counter[int(num)] = counter.get(int(num), 0) + 1
    return [num for num, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))][:12]


def _forward_evaluate(tickets: Sequence[Sequence[int]], *, source: str, play: str, mode: str, multiplier: int) -> dict[str, Any]:
    play_norm = normalize_play(play)
    bet_count = len(tickets)
    stake = BASE_STAKE * multiplier * bet_count
    dist = random_hit_distribution(play_norm)
    expected_per_ticket = sum(prob * prize_for_hits(play_norm, hits, multiplier) for hits, prob in dist.items())
    expected_payout = expected_per_ticket * bet_count
    expected_net = expected_payout - stake
    expected_roi = expected_net / stake if stake > 0 else 0.0
    top_prize = max(PAYOUT_TABLES[play_norm].values()) * multiplier
    return {
        "source": source,
        "play": play_norm,
        "mode": mode,
        "multiplier": multiplier,
        "bet_count": bet_count,
        "stake": round(stake, 2),
        "random_baseline_expected_payout": round(expected_payout, 4),
        "random_baseline_expected_net": round(expected_net, 4),
        "random_baseline_expected_roi": round(expected_roi, 6),
        "top_prize_per_ticket": round(top_prize, 2),
        "max_possible_payout": round(top_prize * bet_count, 2),
    }


def _rank_forward(configs: Sequence[Mapping[str, Any]], *, top: int) -> list[dict[str, Any]]:
    # 排序方式：先按 expected_roi 降序，再按 stake 升序（cheaper wins ties）
    return sorted(configs, key=lambda c: (-c["random_baseline_expected_roi"], c["stake"]))[:top]


# ---------------------------------------------------------------- output

def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage50_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )
    (output_dir / "stage50_summary.md").write_text(_markdown_summary(payload), encoding="utf-8")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _markdown_summary(payload: Mapping[str, Any]) -> str:
    h_sum = payload.get("historical_summary") or {}
    f_sum = payload.get("forward_summary") or {}
    h_top = payload.get("historical_top") or []
    f_top = payload.get("forward_top") or []
    si = payload.get("source_info") or {}
    lines = [
        "# Stage50 · 快乐 8 购买策略 sweep",
        "",
        f"- 生成时间: {payload['generated_at']}",
        f"- 数据源: **{si.get('mode', 'unknown')}** ({si.get('reason', '')})",
        f"- 回测期数: {si.get('period_count', '?')} 期 · 期号区间 {si.get('period_range', ['', ''])[0]}–{si.get('period_range', ['', ''])[1]}",
        f"- 倍数集合: {payload['config']['multipliers']}",
        f"- 复式 pool = play_size + {payload['config']['fushi_pool_extra']}",
        f"- 胆拖 dan={payload['config']['dantuo_dan']}, tuo=play_size + {payload['config']['dantuo_tuo_extra']}",
        "",
        f"## (A) 历史回测 — {si.get('period_count', 30)} 期实战 ROI 排行（前 10）",
        "",
        f"- 配置总数: {h_sum.get('configs_count', 0)}",
        f"- 盈利配置数: {h_sum.get('profitable_configs', 0)}",
        f"- ROI 中位数: {h_sum.get('median_roi', 0):.4f}",
        "",
        "| source | play | mode | mult | 期数 | 票/期 | 投入 | 返奖 | 净盈亏 | ROI | 中奖期 | 最大回撤 | 最长亏损 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in h_top[:10]:
        lines.append(
            f"| {cfg['source']} | {cfg['play']} | {cfg['mode']} | {cfg['multiplier']}x | "
            f"{cfg['period_count']} | {cfg['ticket_count_per_period_max']} | "
            f"{cfg['total_stake']:.0f} | {cfg['total_payout']:.0f} | {cfg['total_net']:+.0f} | "
            f"{cfg['roi']:+.2%} | {cfg['payout_periods']}/{cfg['period_count']} | "
            f"{cfg['max_drawdown']:.0f} | {cfg['longest_losing_streak']} |"
        )
    lines.extend([
        "",
        "## (B) 当期 forward 推荐 — 目标期 " + (f_sum.get("target_period") or "—"),
        "",
        f"- 推荐配置总数: {f_sum.get('configs_count', 0)}",
        "- 排序按 random_baseline_expected_roi（fairness reference），实际 ROI 取决于模型相对 random 的 lift",
        "",
        "| source | play | mode | mult | 票数 | 投入 | random_EV_payout | random_EV_net | random_EV_ROI | max_payout |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cfg in f_top[:10]:
        lines.append(
            f"| {cfg['source']} | {cfg['play']} | {cfg['mode']} | {cfg['multiplier']}x | "
            f"{cfg['bet_count']} | {cfg['stake']:.0f} | "
            f"{cfg['random_baseline_expected_payout']:.2f} | "
            f"{cfg['random_baseline_expected_net']:+.2f} | "
            f"{cfg['random_baseline_expected_roi']:+.4f} | "
            f"{cfg['max_possible_payout']:.0f} |"
        )
    lines.extend([
        "",
        "## 解读",
        "",
        "- 历史回测 ROI 来自真实开奖：30 期 stage40 portfolio union 作 ranking，跑各种玩法/模式/倍数",
        "- 倍数 N 让 stake 和奖金同步放大，**对 ROI 是中性的**（不改变期望，只放大方差）",
        "- 复式票数 = C(pool, play_size)；胆拖票数 = C(tuo, play_size - dan)",
        "- forward 表的 random_EV 是「完全随机选号」的 baseline。模型如果有 lift，真实 ROI 会高于这个数",
        "- 没有任何配置在 30 期上 ROI > +50% 是正常的；hit5 P=1/1551，30 期统计噪声大",
        "- 不要选 forward 表 max_payout 最高的（那是 hit-jackpot 极端值）；选 random_EV_net 最接近 0 的（损失期望最小）",
    ])
    return "\n".join(lines).rstrip() + "\n"
