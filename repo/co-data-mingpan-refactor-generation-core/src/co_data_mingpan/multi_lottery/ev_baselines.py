"""Theoretical single-ticket EV / ROI baselines — the honest house-edge anchor.

Split out of evaluation.py (300-line hard limit). These compute the *theoretical*
expected ROI of one random ticket per lottery, the anchor every reported backtest
ROI must be shown against (改造计划 G5). No draw data, no evaluators — pure
probability × prize table.

诚实约束: EV 永远是负的（返奖率 < 53%）。浮动顶奖记 0 → EV 是真实期望的下界，
即实际庄家边只会更深、不会更浅。这里不会、也不能产出"正期望策略"。
"""

from __future__ import annotations

from math import comb

from co_data_mingpan.multi_lottery.specs import (
    BASE_STAKE,
    THREED_PRIZES,
    PL5_ZHIXUAN_PRIZE,
    dlt_prize,
    get_spec,
    ssq_prize,
    sevenlc_prize,
)


def _ssq_random_ev(multiplier: int) -> float:
    red_n, blue_n = 33, 16
    draw_red, draw_blue = 6, 1
    denom_red = comb(red_n, draw_red)
    ev = 0.0
    for rh in range(draw_red + 1):
        ways = comb(draw_red, rh) * comb(red_n - draw_red, draw_red - rh)
        p_red = ways / denom_red
        for blue_hit in (True, False):
            p_blue = (1 / blue_n) if blue_hit else (1 - 1 / blue_n)
            ev += p_red * p_blue * ssq_prize(rh, blue_hit) * multiplier
    return ev


def _sevenlc_random_ev(multiplier: int) -> float:
    pool, pick = 30, 7
    denom = comb(pool, pick)
    ev = 0.0
    for bh in range(pick + 1):
        ways = comb(pick, bh) * comb(pool - pick, pick - bh)
        p_basic = ways / denom
        # special drawn from the 23 non-basic numbers; our ticket's chance a
        # given non-basic equals special, conditioned on miss count, is small.
        # Exact: special ∈ remaining 23; ticket has (7-bh) numbers among those 23.
        miss = pick - bh
        p_special = miss / (pool - pick) if (pool - pick) else 0.0
        ev += p_basic * (
            p_special * sevenlc_prize(bh, True)
            + (1 - p_special) * sevenlc_prize(bh, False)
        ) * multiplier
    return ev


def _threed_random_ev(multiplier: int) -> dict[str, float]:
    # 直选: 1/1000; 组选三: ticket 是一对子组, 命中需开奖为该对子结构 (3/1000 的号码 × 命中)
    # 单注随机 EV 按"买该玩法 1 注随机号"算
    zhi = (1 / 1000) * THREED_PRIZES["zhixuan"] * multiplier
    zu3 = (3 / 1000) * THREED_PRIZES["zu3"] * multiplier   # 一个组三票覆盖 3 个有序数
    zu6 = (6 / 1000) * THREED_PRIZES["zu6"] * multiplier   # 一个组六票覆盖 6 个有序数
    return {"zhixuan": zhi, "zu3": zu3, "zu6": zu6}


def _dlt_random_ev(multiplier: int) -> float:
    front_n, draw_front, back_n, draw_back = 35, 5, 12, 2
    denom_f = comb(front_n, draw_front)
    denom_b = comb(back_n, draw_back)
    ev = 0.0
    for fh in range(draw_front + 1):
        wf = comb(draw_front, fh) * comb(front_n - draw_front, draw_front - fh)
        p_f = wf / denom_f
        for bh in range(draw_back + 1):
            wb = comb(draw_back, bh) * comb(back_n - draw_back, draw_back - bh)
            p_b = wb / denom_b
            ev += p_f * p_b * dlt_prize(fh, bh) * multiplier
    return ev


def random_expected_roi(lottery: str, *, multiplier: int = 1) -> dict[str, float]:
    """Theoretical single-ticket EV/ROI — the honest house-edge anchor.

    Returns expected_prize / stake / expected_roi (always negative).
    """
    spec = get_spec(lottery)
    stake = BASE_STAKE * multiplier
    if spec.key == "ssq":
        return _ev_payload(_ssq_random_ev(multiplier), stake)
    if spec.key == "7lc":
        return _ev_payload(_sevenlc_random_ev(multiplier), stake)
    if spec.key == "dlt":
        return _ev_payload(_dlt_random_ev(multiplier), stake)
    if spec.key in ("3d", "pl3"):  # pl3 与 3d 同构
        evs = _threed_random_ev(multiplier)
        return {mode: _ev_payload(ev, stake) for mode, ev in evs.items()}
    if spec.key == "pl5":
        return _ev_payload((1 / 100000) * PL5_ZHIXUAN_PRIZE * multiplier, stake)
    raise ValueError(f"no EV model for {lottery}")


def _ev_payload(ev: float, stake: float) -> dict[str, float]:
    return {
        "expected_prize": round(float(ev), 6),
        "stake": round(float(stake), 4),
        "expected_net": round(float(ev - stake), 6),
        "expected_roi": round(float((ev - stake) / stake), 6),
    }
