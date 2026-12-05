"""Per-lottery ticket evaluation + random EV baselines.

Each lottery's 玩法 is structurally different, so each gets its own evaluator,
but all return the uniform TicketSetResult so the backtest/report layer stays
generic. The random EV functions compute the *theoretical* expected ROI of a
single random ticket — the honest house-edge anchor that every reported ROI
must be shown against (改造计划 G5).

诚实约束: EV 永远是负的（返奖率 < 53%）。浮动顶奖记 0 → EV 是真实期望的下界，
即实际庄家边只会更深、不会更浅。这里不会、也不能产出"正期望策略"。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from co_data_mingpan.multi_lottery.specs import (
    BASE_STAKE,
    LotterySpec,
    THREED_PRIZES,
    PL5_ZHIXUAN_PRIZE,
    dlt_prize,
    ssq_prize,
    sevenlc_prize,
)


@dataclass(frozen=True)
class TicketSetResult:
    """Uniform outcome of evaluating one set of tickets against one draw."""

    bet_count: int
    stake: float
    gross_prize: float
    net_profit: float
    roi: float
    best_tier: str  # 命中的最高奖级标签，未中为 ""
    prize_periods_hit: int  # 该 set 中中奖的票数
    tier_counts: dict[str, int] = field(default_factory=dict)  # 奖级 → 命中票数(本期)


def _result(
    bet_count: int,
    gross: float,
    *,
    multiplier: int,
    best_tier: str,
    winners: int,
    tier_counts: dict[str, int] | None = None,
) -> TicketSetResult:
    stake = float(BASE_STAKE * multiplier * bet_count)
    net = float(gross - stake)
    return TicketSetResult(
        bet_count=bet_count,
        stake=round(stake, 4),
        gross_prize=round(float(gross), 4),
        net_profit=round(net, 4),
        roi=round(net / stake, 6) if stake > 0 else 0.0,
        best_tier=best_tier,
        prize_periods_hit=winners,
        tier_counts=dict(tier_counts or {}),
    )


# === ssq / 7lc: two-zone set lotteries ================================


def _two_zone_prize(spec: LotterySpec, main_hits: int, special_hit: bool) -> float:
    if spec.key == "ssq":
        return ssq_prize(main_hits, special_hit)
    if spec.key == "7lc":
        return sevenlc_prize(main_hits, special_hit)
    raise ValueError(f"{spec.key} is not a two-zone lottery")


def _tier_label(spec: LotterySpec, prize: float, main_hits: int, special_hit: bool) -> str:
    if prize <= 0:
        # distinguish floating-jackpot hits (recorded 0) from no-prize
        top = spec.main_zone.pick
        if main_hits >= top - 1:
            return f"浮动顶奖(命中{main_hits}+{'特' if special_hit else '0'})"
        return ""
    return f"{main_hits}+{'特' if special_hit else '0'}"


def evaluate_two_zone(
    spec: LotterySpec,
    main_tickets: Sequence[Sequence[int]],
    blue_picks: Sequence[int],
    draw_main: Sequence[int],
    draw_special: int,
    *,
    multiplier: int = 1,
) -> TicketSetResult:
    """Evaluate ssq/7lc.

    - ssq: special (蓝球) is INDEPENDENTLY bought → every (main × blue) is one
      bet, special_hit = blue == draw_special.
    - 7lc: special is NOT bought; it is drawn from the leftover numbers, so a
      ticket "hits special" iff draw_special ∈ that ticket's own picks. Each
      main ticket is exactly one bet (no blue dimension).
    """
    draw_set = set(int(n) for n in draw_main)
    acc = _TwoZoneAcc()
    for main in main_tickets:
        main_set = set(int(n) for n in main)
        main_hits = len(main_set & draw_set)
        if spec.special_self_covered:
            special_hit = int(draw_special) in main_set
            acc.add(spec, main_hits, special_hit, multiplier)
        else:
            for blue in blue_picks:
                acc.add(spec, main_hits, int(blue) == int(draw_special), multiplier)
    return _result(
        acc.bet_count, acc.gross, multiplier=multiplier,
        best_tier=acc.best_label, winners=acc.winners, tier_counts=dict(acc.tier_counts),
    )


class _TwoZoneAcc:
    """Mutable accumulator for one two-zone evaluation (keeps the loop flat)."""

    def __init__(self) -> None:
        self.gross = 0.0
        self.best_prize = -1.0
        self.best_label = ""
        self.winners = 0
        self.bet_count = 0
        self.tier_counts: Counter[str] = Counter()

    def add(self, spec: LotterySpec, main_hits: int, special_hit: bool, multiplier: int) -> None:
        self.bet_count += 1
        prize = _two_zone_prize(spec, main_hits, special_hit)
        self.gross += prize * multiplier
        label = _tier_label(spec, prize, main_hits, special_hit)
        if prize > 0:
            self.winners += 1
        if label:  # 含浮动顶奖(prize=0 但命中顶档) → 计入分布
            self.tier_counts[label] += 1
        if prize > self.best_prize:
            self.best_prize = prize
            self.best_label = label


# === 3d: positional digit lottery =====================================


def _draw_structure(draw: Sequence[int]) -> str:
    """Classify the 3D draw: 'zu3' (one pair), 'zu6' (all distinct), 'leopard' (豹子)."""
    counts = sorted({d: list(draw).count(d) for d in set(draw)}.values(), reverse=True)
    if counts[0] == 3:
        return "leopard"   # 豹子：组选不中（直选可中）
    if counts[0] == 2:
        return "zu3"
    return "zu6"


def evaluate_3d_zhixuan(
    tickets: Sequence[Sequence[int]],
    draw: Sequence[int],
    *,
    multiplier: int = 1,
) -> TicketSetResult:
    """直选：每张票是一个有序 3 元组，三位与开奖号定位全同才中 1040。"""
    draw_t = tuple(int(d) for d in draw)
    gross = 0.0
    winners = 0
    for tk in tickets:
        if tuple(int(d) for d in tk) == draw_t:
            gross += THREED_PRIZES["zhixuan"] * multiplier
            winners += 1
    best = "直选1040" if winners else ""
    tiers = {"直选1040": winners} if winners else {}
    return _result(len(list(tickets)), gross, multiplier=multiplier, best_tier=best, winners=winners, tier_counts=tiers)


def evaluate_3d_zuxuan(
    group_tickets: Sequence[frozenset[int]],
    draw: Sequence[int],
    *,
    mode: str,
    multiplier: int = 1,
) -> TicketSetResult:
    """组选：每张票是一个数字组（multiset 简化为 set 的覆盖判定）。

    mode='zu3' 票覆盖"有一对相同"结构；'zu6' 票覆盖"三位不同"结构。命中要求
    票的数字集合 == 开奖号数字集合，且开奖结构与 mode 匹配。
    """
    if mode not in ("zu3", "zu6"):
        raise ValueError(f"3d zuxuan mode must be zu3/zu6, got {mode}")
    structure = _draw_structure(draw)
    draw_set = frozenset(int(d) for d in draw)
    gross = 0.0
    winners = 0
    for grp in group_tickets:
        if structure == mode and frozenset(int(d) for d in grp) == draw_set:
            gross += THREED_PRIZES[mode] * multiplier
            winners += 1
    best = (f"组选{'三' if mode == 'zu3' else '六'}{THREED_PRIZES[mode]:.0f}") if winners else ""
    tiers = {best: winners} if winners else {}
    return _result(len(list(group_tickets)), gross, multiplier=multiplier, best_tier=best, winners=winners, tier_counts=tiers)


# === dlt: dual-zone (front 5/35 + back 2/12) ==========================


def evaluate_dlt(
    front_tickets: Sequence[Sequence[int]],
    back_tickets: Sequence[Sequence[int]],
    draw_front: Sequence[int],
    draw_back: Sequence[int],
    *,
    multiplier: int = 1,
) -> TicketSetResult:
    """每个 (front_ticket × back_ticket) 组合是一注；按 (front∩, back∩) 定奖级。"""
    df = set(int(n) for n in draw_front)
    db = set(int(n) for n in draw_back)
    gross = 0.0
    best_prize = -1.0
    best_label = ""
    winners = 0
    bet_count = 0
    tier_counts: Counter[str] = Counter()
    for front in front_tickets:
        fh = len(set(int(n) for n in front) & df)
        for back in back_tickets:
            bet_count += 1
            bh = len(set(int(n) for n in back) & db)
            prize = dlt_prize(fh, bh)
            gross += prize * multiplier
            label = (f"浮动顶奖({fh}+{bh})" if (prize <= 0 and fh == 5) else f"{fh}+{bh}") if (prize > 0 or fh >= 5) else ""
            if prize > 0:
                winners += 1
            if label:
                tier_counts[label] += 1
            if prize > best_prize:
                best_prize = prize
                best_label = label
    return _result(
        bet_count, gross, multiplier=multiplier,
        best_tier=best_label, winners=winners, tier_counts=dict(tier_counts),
    )


# === pl5: 5-digit positional, single 直选 prize =======================


def evaluate_pl5_zhixuan(
    tickets: Sequence[Sequence[int]],
    draw: Sequence[int],
    *,
    multiplier: int = 1,
) -> TicketSetResult:
    """排列五直选：每票是有序 5 元组，与开奖号 5 位定位全同才中 10 万。"""
    draw_t = tuple(int(d) for d in draw)
    gross = 0.0
    winners = 0
    for tk in tickets:
        if tuple(int(d) for d in tk) == draw_t:
            gross += PL5_ZHIXUAN_PRIZE * multiplier
            winners += 1
    best = "直选10万" if winners else ""
    tiers = {"直选10万": winners} if winners else {}
    return _result(len(list(tickets)), gross, multiplier=multiplier, best_tier=best, winners=winners, tier_counts=tiers)


# === Random EV baselines (theoretical house edge) ====================
# Split into ev_baselines.py (300-line limit). Re-exported here so callers can
# keep using `evaluation.random_expected_roi`.

from co_data_mingpan.multi_lottery.ev_baselines import random_expected_roi  # noqa: E402,F401
