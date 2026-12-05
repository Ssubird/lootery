"""Append-only 多彩种预测留痕 + 开奖后命中回填 (用户需求: 每次预测保留历史记录)。

诚实定位 (与 [[multi_lottery_honest_wheeling_module]] 一致):
  - "预测" = 用声明式非预测规则 (recency pool, 与回测同一套) 为「下一期」生成一组
    具体票 + 打法 + 注数 + 成本。**不是号码预测** —— 号码层已实测为 iid 零信号
    ([[steelman_3d_ml_null]] / 本仓 steelman_setlottery_probe)。
  - 留痕的价值是「事后诚实对账」: 把当时生成的票钉死, 开奖后用真实开奖号回填
    命中/奖级/盈亏, 让用户看到真实战绩 (而不是事后挑一期大奖自夸)。

存储: reports/multi_lottery/prediction_log.jsonl (append-only, 开奖后原地回填 outcome)。
绝不静默 fallback: 缺数据/缺 spec 直接抛错。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from co_data_mingpan.multi_lottery import builders, plays
from co_data_mingpan.multi_lottery.plays import PlayConfig
from co_data_mingpan.multi_lottery.specs import get_spec

_ROOT = Path(__file__).resolve().parents[3]
PREDICTION_LOG = _ROOT / "reports" / "multi_lottery" / "prediction_log.jsonl"

MAIN_POOL_SIZE = 14   # 与 backtest 对齐
BLUE_POOL_SIZE = 5


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _next_period(history: Sequence[dict]) -> str:
    """下一期期号: 已结算最新期 + 1 (纯展示锚, 不参与任何预测)。"""
    settled = [int(str(r["period"])) for r in history if r.get("main")]
    if not settled:
        raise ValueError("history 为空, 无法确定下一期")
    return str(max(settled) + 1)


def build_prediction(
    lottery: str,
    history: Sequence[dict],
    cfg: PlayConfig,
    *,
    multiplier: int = 1,
) -> dict[str, Any]:
    """为下一期按 cfg 生成一组票 (声明式 recency 选号), 返回可留痕的快照。

    返回 dict 含: 选号池、打法、注数、成本、生成时间。命中字段留空, 待开奖回填。
    """
    spec = get_spec(lottery)
    target = _next_period(history)
    before = target  # recency pool 严格取 target 之前
    main_pool = plays.recency_pool(history, spec, zone=spec.main_zone.name, size=MAIN_POOL_SIZE, before_period=before)
    blue_pool = (
        plays.recency_pool(history, spec, zone=spec.special_zone.name, size=BLUE_POOL_SIZE, before_period=before)
        if spec.special_zone else []
    )
    pos_pools = (
        plays.positional_recency_pools(history, widths=cfg.params["pos_widths"], before_period=before)
        if cfg.mode in _POSITIONAL_MODES else None
    )
    cost, ticket_count = _estimate_cost(spec, cfg, main_pool, blue_pool, pos_pools, multiplier)
    return {
        "logged_at": _utc_now_iso(),
        "lottery": spec.key,
        "lottery_name": spec.name,
        "target_period": target,
        "play": cfg.label,
        "mode": cfg.mode,
        "params": dict(cfg.params),
        "multiplier": multiplier,
        "main_pool": main_pool,
        "blue_pool": blue_pool,
        "pos_pools": pos_pools,
        "ticket_count": ticket_count,
        "stake_cost": round(cost, 2),
        "selection_rule": "recency_pool(声明式非预测; 号码层实测 iid 零信号)",
        # outcome — 开奖后由 update_outcomes 回填
        "actual_main": None,
        "actual_special": None,
        "actual_back": None,
        "gross_prize": None,
        "net_profit": None,
        "best_tier": None,
        "tier_distribution": None,
    }


_POSITIONAL_MODES = frozenset({"zhixuan_pos", "pl5_pos", "pl5_zhixuan"})


def _estimate_cost(spec, cfg, main_pool, blue_pool, pos_pools, multiplier) -> tuple[float, int]:
    """用一次 evaluate_config (对任意假开奖) 得到注数 → 成本。stake 与开奖无关。"""
    dummy_main = main_pool[: spec.main_zone.pick] or list(range(spec.main_zone.low, spec.main_zone.low + spec.main_zone.pick))
    dummy_special = (blue_pool[0] if blue_pool else spec.special_zone.low) if spec.special_zone else None
    dummy_back = (blue_pool[:2] if spec.parse_back_slice else None)
    r = builders.evaluate_config(
        cfg, red_pool=main_pool, blue_pool=blue_pool,
        draw_main=dummy_main, draw_special=dummy_special, multiplier=multiplier,
        pos_pools=pos_pools, draw_back=dummy_back,
    )
    if r is None:
        raise ValueError(f"{spec.key}/{cfg.label}: pool 太小, 无法生成票")
    return r.stake, r.bet_count


def append_prediction(entry: dict[str, Any], *, dedupe: bool = True) -> bool:
    """Append a prediction snapshot. With dedupe (default), skip if an
    OPEN (未开奖) prediction for the same (lottery, target_period, play) already
    exists — re-running the backtest must NOT pollute the log with duplicate
    待开奖 entries (否则跑 N 次就有 N 条同样的"预测")。Returns True if written.

    去重只对未开奖留痕生效: 已开奖回填过的旧期与新一期天然不同 target_period,
    不会被误去重; 真正重复的只有"反复为同一未开奖期生成同一打法"这一种。
    """
    if dedupe and _has_open_duplicate(entry):
        return False
    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return True


def _has_open_duplicate(entry: dict[str, Any]) -> bool:
    """True if an unsettled (actual_main is None) prediction with the same
    lottery + target_period + play is already logged."""
    for r in _all_rows():
        if (
            r.get("actual_main") is None
            and r.get("lottery") == entry["lottery"]
            and str(r.get("target_period")) == str(entry["target_period"])
            and r.get("play") == entry["play"]
        ):
            return True
    return False


def _all_rows() -> list[dict[str, Any]]:
    if not PREDICTION_LOG.exists() or PREDICTION_LOG.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    with PREDICTION_LOG.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def update_outcomes(histories: dict[str, list[dict]]) -> int:
    """对所有 target_period 已开奖的留痕, 用真实开奖号回填命中/奖级/盈亏。

    histories: {lottery_key: history_list}。返回回填行数。复用 builders.evaluate_config
    确保命中口径与回测完全一致 (无重复实现)。
    """
    rows = _all_rows()
    updated = 0
    for r in rows:
        if r.get("actual_main") is not None:
            continue
        draw = _find_draw(histories.get(r["lottery"]) or [], r["target_period"])
        if draw is None:
            continue
        _fill_outcome(r, draw)
        updated += 1
    if updated:
        with PREDICTION_LOG.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return updated


def _find_draw(history: Sequence[dict], period: str) -> dict | None:
    for rec in history:
        if str(rec.get("period")) == str(period) and rec.get("main"):
            return rec
    return None


def _fill_outcome(r: dict[str, Any], draw: dict) -> None:
    spec = get_spec(r["lottery"])
    cfg = PlayConfig(r["lottery"], r["play"], r["mode"], dict(r["params"]))
    result = builders.evaluate_config(
        cfg, red_pool=r["main_pool"], blue_pool=r["blue_pool"],
        draw_main=draw["main"], draw_special=draw.get("special"),
        multiplier=r.get("multiplier", 1),
        pos_pools=r.get("pos_pools"), draw_back=draw.get("back"),
    )
    r["actual_main"] = list(draw["main"])
    r["actual_special"] = draw.get("special")
    r["actual_back"] = draw.get("back")
    if result is not None:
        r["gross_prize"] = result.gross_prize
        r["net_profit"] = result.net_profit
        r["best_tier"] = result.best_tier
        r["tier_distribution"] = dict(result.tier_counts)


def recent(limit: int = 50) -> list[dict[str, Any]]:
    rows = _all_rows()
    rows.sort(key=lambda r: (str(r.get("target_period")), str(r.get("logged_at"))), reverse=True)
    return rows[: int(limit)]
