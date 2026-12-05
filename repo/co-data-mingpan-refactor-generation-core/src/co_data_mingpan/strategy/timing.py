"""维度1 窗口择时决策器 —— v2 购买策略手册的可复算实现。

判定"何时出手"。快乐8 各玩法 RTP 直接复用 ``roi.random_expected_value``
(超几何精算 + 20% 超额奖税),双色球/大乐透派奖与奖池加成用乘性门槛 + 加性
加成建模。所有窗口 RTP < 100%,这是减亏不是套利。

派奖 RTP 数字来自二手新闻锚点(仅 2024 双色球多源实测),逐年会变,须重读
当年官方公告 —— 见 ``reports/purchase_playbook/honest_purchase_playbook_v2.md``。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from co_data_mingpan.constants import BASE_STAKE
from co_data_mingpan.evaluation.roi import CostModel, normalize_play, random_expected_value

# --- 派奖/奖池规则锚点 (二手新闻,逐年须复核) -----------------------------
SSQ_DAILY_RTP = 0.50  # 双色球日常 RTP (调节基金后)
SSQ_PAIJIANG_QUALIFIED_RTP = 0.725  # 派奖期合格票 (单票>=20元) RTP
DLT_DAILY_RTP = 0.50
DLT_PAIJIANG_QUALIFIED_RTP = 0.75  # 大乐透派奖合格票 (单票>=18元)
SSQ_QUALIFY_STAKE = 20.0  # 双色球达派奖门槛单票额
DLT_QUALIFY_STAKE = 18.0  # 大乐透达派奖门槛单票额

# 奖池触发加成 (加性,叠加在派奖之上,封顶 0.80)
SSQ_POOL_TRIGGER_YI = 15.0  # 双色球奖池 >=15 亿 -> 福运奖
SSQ_FUYUN_BONUS = 0.124  # 福运奖 RTP 加成 (+12.4pp)
DLT_POOL_TRIGGER_YI = 8.0  # 大乐透奖池 >=8 亿 -> 三至七等加成
DLT_POOL_BONUS = 0.056  # +5.6pp
RTP_CAP = 0.80  # 叠加封顶 (头奖三重封顶锁死,无 WinFall 式正 EV)

OUT_BUY = "出手"
OUT_WATCH = "观望"
WATCH_RTP_THRESHOLD = 0.55  # 低于此 RTP 不出手 (派奖窗口判据)


@dataclass(frozen=True)
class WindowDecision:
    """单个彩种/玩法在给定行情下的出手决策。"""

    lottery: str
    play: str
    rtp_estimate: float
    ev_per_2yuan: float
    action: str
    qualify_stake: float
    optimal_single_stake: float
    rtp_is_news_anchor: bool
    notes: tuple[str, ...]


def keno8_play_rtp(play: str, *, cost_model: CostModel | None = None) -> float:
    """快乐8 单注 RTP (期望奖金 / 票价),超几何精算复用 roi。"""
    result = random_expected_value(normalize_play(play), 1, cost_model=cost_model)
    return float(result["expected_prize"]) / float(result["stake"])


def keno8_window(play: str = "xuan4", *, cost_model: CostModel | None = None) -> WindowDecision:
    """快乐8 出手决策:无派奖/奖池窗口,只看玩法抽水。"""
    rtp = keno8_play_rtp(play, cost_model=cost_model)
    return WindowDecision(
        lottery="keno8",
        play=normalize_play(play),
        rtp_estimate=round(rtp, 4),
        ev_per_2yuan=round((rtp - 1.0) * BASE_STAKE, 4),
        action=OUT_BUY if rtp >= keno8_play_rtp("xuan7", cost_model=cost_model) else OUT_WATCH,
        qualify_stake=BASE_STAKE,
        optimal_single_stake=BASE_STAKE,
        rtp_is_news_anchor=False,
        notes=("快乐8 无派奖/奖池择时窗口", "选四毛 RTP 全场最高且全奖级<=100元免税"),
    )


def _jackpot_rtp(daily: float, paijiang: float, *, is_paijiang: bool, pool_bonus: float) -> float:
    base = paijiang if is_paijiang else daily
    return min(RTP_CAP, base + pool_bonus)


def jackpot_window(
    lottery: str,
    *,
    pool_yi: float,
    is_paijiang: bool,
    budget: float,
    planned_periods: int,
) -> WindowDecision:
    """双色球/大乐透出手决策:派奖乘性门槛 + 奖池加性加成。"""
    daily, paijiang, qualify, trigger, bonus = _jackpot_params(lottery)
    pool_bonus = bonus if pool_yi >= trigger else 0.0
    rtp = _jackpot_rtp(daily, paijiang, is_paijiang=is_paijiang, pool_bonus=pool_bonus)
    optimal = max(qualify, BASE_STAKE * (budget // (BASE_STAKE * max(1, planned_periods))))
    notes = ["派奖/奖池 RTP=二手新闻锚点,须重读当年官方公告"]
    if pool_bonus:
        notes.append(f"奖池>={trigger}亿 触发加成 +{pool_bonus:.3f}")
    if not is_paijiang and pool_bonus == 0.0:
        notes.append("非派奖且无奖池加成 -> 日常 RTP,建议观望")
    return WindowDecision(
        lottery=lottery,
        play="jackpot",
        rtp_estimate=round(rtp, 4),
        ev_per_2yuan=round((rtp - 1.0) * BASE_STAKE, 4),
        action=OUT_BUY if rtp >= WATCH_RTP_THRESHOLD else OUT_WATCH,
        qualify_stake=qualify,
        optimal_single_stake=float(optimal),
        rtp_is_news_anchor=True,
        notes=tuple(notes),
    )


def _jackpot_params(lottery: str) -> tuple[float, float, float, float, float]:
    table: Mapping[str, tuple[float, float, float, float, float]] = {
        "ssq": (SSQ_DAILY_RTP, SSQ_PAIJIANG_QUALIFIED_RTP, SSQ_QUALIFY_STAKE, SSQ_POOL_TRIGGER_YI, SSQ_FUYUN_BONUS),
        "dlt": (DLT_DAILY_RTP, DLT_PAIJIANG_QUALIFIED_RTP, DLT_QUALIFY_STAKE, DLT_POOL_TRIGGER_YI, DLT_POOL_BONUS),
    }
    if lottery not in table:
        raise ValueError(f"unsupported jackpot lottery: {lottery}. Supported: {sorted(table)}")
    return table[lottery]
