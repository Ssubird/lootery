"""Ticket builders + per-lottery dispatch for one config against one draw.

Split out of plays.py (300-line hard limit). plays.py owns the catalogs, pool
selection, and cover helpers; this module turns a PlayConfig + pools into the
concrete ticket sets and routes them to the right evaluator.

诚实约束: 这里只是确定性地把池子展开成票，再交给 evaluation 计算命中。无任何
预测逻辑；pool 由 plays.recency_* 声明式选取，null-gate 负责证明其无 edge。
"""

from __future__ import annotations

from itertools import combinations, permutations, product
from typing import Any, Mapping, Sequence

from co_data_mingpan.multi_lottery import evaluation as ev
from co_data_mingpan.multi_lottery.plays import (
    PlayConfig,
    cover_tickets_on_pool,
    evaluate_positional_3d,
)
from co_data_mingpan.multi_lottery.specs import LotterySpec, get_spec


def evaluate_config(
    cfg: PlayConfig,
    *,
    red_pool: Sequence[int],
    blue_pool: Sequence[int],
    draw_main: Sequence[int],
    draw_special: int | None,
    multiplier: int = 1,
    pos_pools: Sequence[Sequence[int]] | None = None,
    draw_back: Sequence[int] | None = None,
) -> ev.TicketSetResult | None:
    """Dispatch to the right builder+evaluator. Returns None if pool too small.

    pos_pools: optional per-position candidate sets (3d/pl3/pl5 positional) — lists
    aligned to draw_main position order. The backtest supplies recency-derived pools.
    draw_back: dlt 后区开奖号 (2 个)，仅大乐透用。
    """
    spec = get_spec(cfg.lottery)
    if spec.key in ("ssq", "7lc"):
        return _eval_two_zone(
            spec, cfg,
            main_pool=red_pool, blue_pool=blue_pool,
            draw_main=draw_main, draw_special=int(draw_special), multiplier=multiplier,
        )
    if spec.key in ("3d", "pl3"):
        return _eval_digit3(cfg, red_pool, draw_main, multiplier, pos_pools=pos_pools)
    if spec.key == "pl5":
        return _eval_pl5(cfg, draw_main, multiplier, pos_pools=pos_pools)
    if spec.key == "dlt":
        return _eval_dlt(cfg, front_pool=red_pool, back_pool=blue_pool,
                         draw_front=draw_main, draw_back=draw_back or [], multiplier=multiplier)
    raise ValueError(f"no evaluator for {spec.key}")


def _eval_two_zone(
    spec: LotterySpec,
    cfg: PlayConfig,
    *,
    main_pool: Sequence[int],
    blue_pool: Sequence[int],
    draw_main: Sequence[int],
    draw_special: int,
    multiplier: int = 1,
) -> ev.TicketSetResult | None:
    k = spec.main_zone.pick
    # ssq: blue is independently bought from the blue pool.
    # 7lc (special_self_covered): special判定由主选号自身覆盖，无需 blue_picks。
    blue_picks: list[int] = (
        [] if spec.special_self_covered
        else list(blue_pool)[: cfg.params.get("blue_pool", 1)]
    )
    main_tickets = _build_main_tickets(cfg, main_pool, k)
    if main_tickets is None:
        return None
    return ev.evaluate_two_zone(
        spec, main_tickets, blue_picks, draw_main, draw_special, multiplier=multiplier
    )


def _build_main_tickets(cfg: PlayConfig, pool: Sequence[int], k: int) -> list[tuple[int, ...]] | None:
    p = cfg.params
    pool = [int(n) for n in pool]
    if cfg.mode == "single":
        return [tuple(pool[:k])] if len(pool) >= k else None
    if cfg.mode == "fushi":
        size = p.get("red_pool") or p.get("pool")
        return [tuple(c) for c in combinations(pool[:size], k)] if len(pool) >= size else None
    if cfg.mode == "wheel_cover":
        size = p.get("red_pool") or p.get("pool")
        if len(pool) < size:
            return None
        return cover_tickets_on_pool(pool[:size], k=k, t=p["guarantee"])
    if cfg.mode == "dantuo":
        dan, tuo = p["dan"], p["tuo"]
        if dan >= k or len(pool) < dan + tuo:
            return None
        dan_nums = pool[:dan]
        tuo_nums = pool[dan : dan + tuo]
        return [tuple(sorted((*dan_nums, *combo))) for combo in combinations(tuo_nums, k - dan)]
    return None


def _eval_digit3(
    cfg: PlayConfig,
    pool: Sequence[int],
    draw_main: Sequence[int],
    multiplier: int,
    *,
    pos_pools: Sequence[Sequence[int]] | None = None,
) -> ev.TicketSetResult | None:
    p = cfg.params
    pool = [int(n) for n in pool]
    if cfg.mode == "zhixuan_pos":
        if not pos_pools or any(len(pp) == 0 for pp in pos_pools):
            return None
        return evaluate_positional_3d(pos_pools, draw_main, multiplier=multiplier)
    if cfg.mode == "zhixuan":
        if len(pool) < 3:
            return None
        return ev.evaluate_3d_zhixuan([tuple(pool[:3])], draw_main, multiplier=multiplier)
    if cfg.mode == "zhixuan_fushi":
        size = p["pool"]
        if len(pool) < size:
            return None
        tickets = list(permutations(pool[:size], 3))
        return ev.evaluate_3d_zhixuan(tickets, draw_main, multiplier=multiplier)
    if cfg.mode == "zu6":
        size = p["pool"]
        if len(pool) < size:
            return None
        groups = [frozenset(c) for c in combinations(pool[:size], 3)]
        return ev.evaluate_3d_zuxuan(groups, draw_main, mode="zu6", multiplier=multiplier)
    if cfg.mode == "zu6_wheel":
        size = p["pool"]
        if len(pool) < size:
            return None
        wheel = cover_tickets_on_pool(pool[:size], k=3, t=p["guarantee"])
        groups = [frozenset(t) for t in wheel]
        return ev.evaluate_3d_zuxuan(groups, draw_main, mode="zu6", multiplier=multiplier)
    return None


def _eval_pl5(
    cfg: PlayConfig,
    draw_main: Sequence[int],
    multiplier: int,
    *,
    pos_pools: Sequence[Sequence[int]] | None = None,
) -> ev.TicketSetResult | None:
    """排列五：直选单式（前5位 recency）或位置复式（每位独立候选笛卡尔积）。"""
    if cfg.mode == "pl5_pos":
        if not pos_pools or any(len(pp) == 0 for pp in pos_pools):
            return None
        tickets = [tuple(int(d) for d in combo) for combo in product(*[[int(x) for x in p] for p in pos_pools])]
        return ev.evaluate_pl5_zhixuan(tickets, draw_main, multiplier=multiplier)
    if cfg.mode == "pl5_zhixuan":
        # 单注：用每位最近一次开奖数字作直选（声明式非预测，null-gate 证明无 edge）
        if pos_pools and all(len(pp) >= 1 for pp in pos_pools):
            ticket = tuple(int(pp[0]) for pp in pos_pools)
        else:
            return None
        return ev.evaluate_pl5_zhixuan([ticket], draw_main, multiplier=multiplier)
    return None


def _eval_dlt(
    cfg: PlayConfig,
    *,
    front_pool: Sequence[int],
    back_pool: Sequence[int],
    draw_front: Sequence[int],
    draw_back: Sequence[int],
    multiplier: int = 1,
) -> ev.TicketSetResult | None:
    """大乐透：前区 single/fushi/wheel/dantuo × 后区复式 C(back_pool, 2)。"""
    p = cfg.params
    front_tickets = _build_dlt_front(p, [int(n) for n in front_pool])
    if front_tickets is None:
        return None
    bsize = p["back_pool"]
    back = [int(n) for n in back_pool]
    if len(back) < bsize:
        return None
    back_tickets = [tuple(c) for c in combinations(back[:bsize], 2)]
    return ev.evaluate_dlt(front_tickets, back_tickets, draw_front, draw_back, multiplier=multiplier)


def _build_dlt_front(p: Mapping[str, Any], pool: Sequence[int]) -> list[tuple[int, ...]] | None:
    """Build dlt front-zone tickets (5 numbers each) per front_mode."""
    k = 5
    size = p["front_pool"]
    mode = p["front_mode"]
    pool = list(pool)
    if mode == "single":
        return [tuple(pool[:k])] if len(pool) >= k else None
    if mode == "fushi":
        return [tuple(c) for c in combinations(pool[:size], k)] if len(pool) >= size else None
    if mode == "wheel":
        if len(pool) < size:
            return None
        return cover_tickets_on_pool(pool[:size], k=k, t=p["guarantee"])
    if mode == "dantuo":
        dan, tuo = p["dan"], p["tuo"]
        if dan >= k or len(pool) < dan + tuo:
            return None
        dan_nums, tuo_nums = pool[:dan], pool[dan:dan + tuo]
        return [tuple(sorted((*dan_nums, *combo))) for combo in combinations(tuo_nums, k - dan)]
    return None
