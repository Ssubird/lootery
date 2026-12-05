"""Keno8 play/payout and ROI helpers.

The fixed-prize tables below are encoded for research/backtesting.  Floating
jackpot rules for top prizes in Xuan9/Xuan10 are intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import BASE_STAKE, KENO8_DRAW_SIZE, KENO8_MAX_NUMBER, KENO8_MIN_NUMBER, XUAN5_PRIZES

NUMBER_COUNT = KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1

# Prize per single bet before multiplier. 每张票只领其精确命中数对应的奖金。
#
# 来源 / 校核 (2026-05-25, max-effort verification)：
#   中福彩快乐 8 官方赔率（2025-12-30 新规生效），与中彩网 / 新浪财经 2026
#   年实际开奖记录对齐。顶档浮动奖（xuan9 中9 / xuan10 中10）设为 0，
#   即"ROI 下界"（保守低估）。
#
# 当前赔率（与官网一致）：
#   xuan1   1中1=4.6
#   xuan2   2中2=19
#   xuan3   3中3=53, 中2=3
#   xuan4   4中4=100, 中3=5, 中2=3
#   xuan5   5中5=1000, 中4=21, 中3=3
#   xuan6   6中6=2880(2025-12-30 新规, 从原 3000 下调), 中5=30, 中4=10, 中3=3
#   xuan7   7中7=8500(2025-12-30 新规, 从原 10000 下调), 中6=288, 中5=28, 中4=4, 中0=2
#   xuan8   8中8=50000, 中7=800, 中6=88, 中5=10, 中4=3, 中0=2
#   xuan9   9中9=浮动(本表 0), 中8=2000, 中7=200, 中6=20, 中5=5, 中0=2
#   xuan10  10中10=浮动 cap500万(本表 0), 中9=8000, 中8=800, 中7=80, 中6=5, 中5=3, 中0=2
PAYOUT_TABLES: dict[str, dict[int, float]] = {
    "xuan1": {1: 4.6},
    "xuan2": {2: 19.0},
    "xuan3": {3: 53.0, 2: 3.0},
    "xuan4": {4: 100.0, 3: 5.0, 2: 3.0},
    "xuan5": XUAN5_PRIZES,
    "xuan6": {6: 2880.0, 5: 30.0, 4: 10.0, 3: 3.0},
    "xuan7": {7: 8500.0, 6: 288.0, 5: 28.0, 4: 4.0, 0: 2.0},
    "xuan8": {8: 50000.0, 7: 800.0, 6: 88.0, 5: 10.0, 4: 3.0, 0: 2.0},
    "xuan9": {9: 0.0, 8: 2000.0, 7: 200.0, 6: 20.0, 5: 5.0, 0: 2.0},
    "xuan10": {10: 0.0, 9: 8000.0, 8: 800.0, 7: 80.0, 6: 5.0, 5: 3.0, 0: 2.0},
}
PLAY_SIZE: dict[str, int] = {name: int(name.replace("xuan", "")) for name in PAYOUT_TABLES}


@dataclass(frozen=True)
class CostBreakdown:
    tax_paid: float
    commission_paid: float
    slippage_paid: float

    @property
    def total(self) -> float:
        return float(self.tax_paid + self.commission_paid + self.slippage_paid)


@dataclass(frozen=True)
class CostModel:
    commission_rate: float = 0.0
    tax_threshold: float = 10_000.0
    tax_rate: float = 0.20
    slippage_per_ticket: float = 0.0

    def breakdown(self, *, gross: float, stake: float, bet_count: int) -> CostBreakdown:
        taxable = max(0.0, float(gross) - float(self.tax_threshold))
        tax_paid = taxable * float(self.tax_rate)
        commission_paid = float(stake) * float(self.commission_rate)
        slippage_paid = int(bet_count) * float(self.slippage_per_ticket)
        return CostBreakdown(
            tax_paid=tax_paid,
            commission_paid=commission_paid,
            slippage_paid=slippage_paid,
        )

    def net_after_costs(self, *, gross: float, stake: float, bet_count: int) -> float:
        return float(gross) - float(stake) - self.breakdown(gross=gross, stake=stake, bet_count=bet_count).total


@dataclass(frozen=True)
class BetEvaluation:
    play: str
    multiplier: int
    bet_count: int
    stake: float
    gross_prize: float
    net_profit: float
    roi: float
    gross_roi: float
    tax_paid: float
    commission_paid: float
    slippage_paid: float
    hit_histogram: Mapping[int, int]


def normalize_play(play: str) -> str:
    value = str(play).strip().lower().replace("选", "xuan")
    aliases = {"pick5": "xuan5", "choose5": "xuan5", "5": "xuan5"}
    value = aliases.get(value, value)
    if value not in PAYOUT_TABLES:
        raise ValueError(f"unsupported fixed-prize play: {play}. Supported: {sorted(PAYOUT_TABLES)}")
    return value


def normalize_ticket(ticket: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sorted(set(int(number) for number in ticket)))
    bad = [number for number in values if number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER]
    if bad:
        raise ValueError(f"ticket number out of range: {bad}")
    return values


def hit_count(ticket: Sequence[int], draw_numbers: Sequence[int] | set[int] | frozenset[int]) -> int:
    return len(set(normalize_ticket(ticket)) & set(int(number) for number in draw_numbers))


def prize_for_hits(play: str, hits: int, multiplier: int = 1) -> float:
    play = normalize_play(play)
    return float(PAYOUT_TABLES[play].get(int(hits), 0.0) * int(multiplier))


def evaluate_tickets(
    tickets: Sequence[Sequence[int]],
    draw_numbers: Sequence[int] | set[int] | frozenset[int],
    *,
    play: str = "xuan5",
    multiplier: int = 1,
    base_stake: float = BASE_STAKE,
    cost_model: CostModel | None = None,
) -> BetEvaluation:
    play = normalize_play(play)
    multiplier = int(multiplier)
    if multiplier <= 0:
        raise ValueError("multiplier must be positive")
    size = PLAY_SIZE[play]
    gross = 0.0
    hist: dict[int, int] = {}
    for ticket in tickets:
        normalized = normalize_ticket(ticket)
        if len(normalized) != size:
            raise ValueError(f"{play} expects ticket size {size}, got {len(normalized)}: {normalized}")
        hits = hit_count(normalized, draw_numbers)
        hist[hits] = hist.get(hits, 0) + 1
        gross += prize_for_hits(play, hits, multiplier)
    bet_count = len(tickets)
    stake = float(base_stake * multiplier * bet_count)
    costs = (cost_model or CostModel()).breakdown(gross=gross, stake=stake, bet_count=bet_count)
    net = float(gross - stake - costs.total)
    roi = float(net / stake) if stake > 0 else 0.0
    gross_roi = float((gross - stake) / stake) if stake > 0 else 0.0
    return BetEvaluation(
        play=play,
        multiplier=multiplier,
        bet_count=bet_count,
        stake=round(stake, 4),
        gross_prize=round(float(gross), 4),
        net_profit=round(net, 4),
        roi=round(roi, 6),
        gross_roi=round(gross_roi, 6),
        tax_paid=round(costs.tax_paid, 4),
        commission_paid=round(costs.commission_paid, 4),
        slippage_paid=round(costs.slippage_paid, 4),
        hit_histogram=dict(sorted(hist.items())),
    )


def expand_dantuo(dan: Sequence[int], tuo: Sequence[int], *, play: str = "xuan5") -> tuple[tuple[int, ...], ...]:
    play = normalize_play(play)
    size = PLAY_SIZE[play]
    dan_values = normalize_ticket(dan)
    tuo_values = normalize_ticket(tuo)
    overlap = set(dan_values) & set(tuo_values)
    if overlap:
        raise ValueError(f"dan and tuo overlap: {sorted(overlap)}")
    if len(dan_values) >= size:
        raise ValueError(f"dan count must be smaller than play size {size}")
    need = size - len(dan_values)
    if len(tuo_values) < need:
        raise ValueError(f"need at least {need} tuo numbers, got {len(tuo_values)}")
    return tuple(tuple(sorted((*dan_values, *combo))) for combo in combinations(tuo_values, need))


def dantuo_cost(dan: Sequence[int], tuo: Sequence[int], *, play: str = "xuan5", multiplier: int = 1) -> float:
    return float(len(expand_dantuo(dan, tuo, play=play)) * BASE_STAKE * int(multiplier))


def random_hit_distribution(play: str = "xuan5") -> dict[int, float]:
    """Hypergeometric hit probabilities for a random single ticket."""
    play = normalize_play(play)
    size = PLAY_SIZE[play]
    denom = comb(NUMBER_COUNT, size)
    result: dict[int, float] = {}
    for hits in range(size + 1):
        if hits <= KENO8_DRAW_SIZE and size - hits <= NUMBER_COUNT - KENO8_DRAW_SIZE:
            result[hits] = comb(KENO8_DRAW_SIZE, hits) * comb(NUMBER_COUNT - KENO8_DRAW_SIZE, size - hits) / denom
        else:
            result[hits] = 0.0
    return result


def random_expected_value(play: str = "xuan5", multiplier: int = 1, *, cost_model: CostModel | None = None) -> dict[str, Any]:
    play = normalize_play(play)
    dist = random_hit_distribution(play)
    expected_prize = sum(prob * prize_for_hits(play, hits, multiplier) for hits, prob in dist.items())
    stake = BASE_STAKE * int(multiplier)
    costs = (cost_model or CostModel()).breakdown(gross=expected_prize, stake=stake, bet_count=1)
    gross_net = expected_prize - stake
    net = gross_net - costs.total
    return {
        "play": play,
        "multiplier": int(multiplier),
        "stake": round(stake, 4),
        "expected_prize": round(float(expected_prize), 6),
        "expected_net": round(float(net), 6),
        "expected_roi": round(float(net / stake), 6),
        "gross_expected_net": round(float(gross_net), 6),
        "gross_expected_roi": round(float(gross_net / stake), 6),
        "expected_tax_paid": round(float(costs.tax_paid), 6),
        "expected_commission_paid": round(float(costs.commission_paid), 6),
        "expected_slippage_paid": round(float(costs.slippage_paid), 6),
        "hit_distribution": {str(k): round(v, 10) for k, v in sorted(dist.items())},
    }


def calibrated_marginal_probabilities(
    probabilities: Sequence[float],
    expected_draw_size: float = KENO8_DRAW_SIZE,
    confidence: float = 0.10,
) -> np.ndarray:
    """Scale arbitrary model scores to sum to the draw marginal count.

    This does not make the probabilities truly calibrated; it prevents ROI
    scoring from being dominated by overconfident sigmoid outputs.
    """
    arr = np.asarray(probabilities, dtype=np.float64)
    if arr.shape != (NUMBER_COUNT,):
        raise ValueError(f"expected 80 probabilities/scores, got {arr.shape}")
    arr = np.clip(arr, 1e-8, None)
    arr = arr / arr.sum() * float(expected_draw_size)
    base = float(expected_draw_size) / float(NUMBER_COUNT)
    # Lottery labels are noisy and validation sets are small.  Shrink model
    # marginals toward the fair random marginal unless a later calibration step
    # supplies stronger evidence.
    confidence = float(np.clip(confidence, 0.0, 1.0))
    arr = base + confidence * (arr - base)
    return np.clip(arr, 1e-6, 0.98)


def poisson_binomial_distribution(selected_probs: Sequence[float]) -> np.ndarray:
    probs = np.asarray(selected_probs, dtype=np.float64)
    dp = np.zeros(len(probs) + 1, dtype=np.float64)
    dp[0] = 1.0
    for p in probs:
        p = float(np.clip(p, 1e-8, 1.0 - 1e-8))
        next_dp = dp.copy() * (1.0 - p)
        next_dp[1:] += dp[:-1] * p
        dp = next_dp
    return dp


def pseudo_expected_value(
    ticket: Sequence[int],
    probabilities: Sequence[float],
    *,
    play: str = "xuan5",
    multiplier: int = 1,
    cost_model: CostModel | None = None,
) -> dict[str, float]:
    """Approximate EV from model probabilities using a Poisson-binomial model.

    Treat this as a ranking feature for candidate tickets, not as a guaranteed
    financial estimate.
    """
    play = normalize_play(play)
    values = normalize_ticket(ticket)
    if len(values) != PLAY_SIZE[play]:
        raise ValueError(f"{play} expects ticket size {PLAY_SIZE[play]}, got {len(values)}")
    probs = calibrated_marginal_probabilities(probabilities)
    selected = [probs[number - KENO8_MIN_NUMBER] for number in values]
    dist = poisson_binomial_distribution(selected)
    expected_prize = 0.0
    for hits, prob in enumerate(dist):
        expected_prize += float(prob) * prize_for_hits(play, hits, multiplier)
    stake = BASE_STAKE * int(multiplier)
    costs = (cost_model or CostModel()).breakdown(gross=expected_prize, stake=stake, bet_count=1)
    gross_net = expected_prize - stake
    net = gross_net - costs.total
    roi = net / stake if stake > 0 else 0.0
    return {
        "stake": round(float(stake), 6),
        "expected_prize": round(float(expected_prize), 6),
        "expected_net": round(float(net), 6),
        "expected_roi": round(float(roi), 6),
        "gross_expected_net": round(float(gross_net), 6),
        "gross_expected_roi": round(float(gross_net / stake), 6),
        "expected_tax_paid": round(float(costs.tax_paid), 6),
        "expected_commission_paid": round(float(costs.commission_paid), 6),
        "expected_slippage_paid": round(float(costs.slippage_paid), 6),
    }


def pseudo_roi_score(ticket: Sequence[int], probabilities: Sequence[float], *, play: str = "xuan5", multiplier: int = 1) -> float:
    roi = float(pseudo_expected_value(ticket, probabilities, play=play, multiplier=multiplier)["expected_roi"])
    # Map roughly [-1, +1] ROI into [0, 1], with conservative compression.
    return float(1.0 / (1.0 + np.exp(-2.0 * np.clip(roi, -2.0, 2.0))))
