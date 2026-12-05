"""维度3 预算分配决策器 —— v2 手册的可复算实现。

统一公式 E[终值] = Σ wᵢ·Bᵢ·RTPᵢ。最优分配 = 权重压到"最低亏损窗口 × 最低抽水
玩法 × 最小仓位"。三条规则:时间集中派奖期 / 彩种集中不分散 / 仓位越小越好。

集中 vs 分散用 Stage120 10万 MC 已实测的翻身率锚点(集中 15.8% vs 分散 0.14%,
砍约 113×),不在此重跑 MC。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# Stage120 10 万 MC 实测锚点 (集中买快乐8 vs 跨彩种均分)
CONCENTRATE_TURNAROUND_PROB = 0.158  # P(终值 > 本金) 集中
DIVERSIFY_TURNAROUND_PROB = 0.0014  # P(终值 > 本金) 分散
CONCENTRATE_E_LOSS_PER_10K = 4360.0  # E[亏损] 集中 (元/万)
DIVERSIFY_E_LOSS_PER_10K = 5567.0  # E[亏损] 分散 (元/万)


@dataclass(frozen=True)
class Allocation:
    """单个出手窗口的预算切片 (immutable)。"""

    label: str
    weight: float  # 占总预算比例
    rtp: float
    rtp_is_news_anchor: bool


@dataclass(frozen=True)
class BudgetPlan:
    budget: float
    expected_final_value: float
    expected_loss: float
    annual_loss_rate: float
    allocations: tuple[Allocation, ...]


def turnaround_advantage() -> dict[str, float]:
    """集中相对分散的翻身率优势(Stage120 锚点)。"""
    return {
        "concentrate_prob": CONCENTRATE_TURNAROUND_PROB,
        "diversify_prob": DIVERSIFY_TURNAROUND_PROB,
        "ratio_x": round(CONCENTRATE_TURNAROUND_PROB / DIVERSIFY_TURNAROUND_PROB, 1),
        "concentrate_loss_per_10k": CONCENTRATE_E_LOSS_PER_10K,
        "diversify_loss_per_10k": DIVERSIFY_E_LOSS_PER_10K,
    }


def build_budget_plan(budget: float, allocations: Sequence[Allocation]) -> BudgetPlan:
    """按 E[终值] = Σ wᵢ·Bᵢ·RTPᵢ 算年度终值与亏损率。

    权重之和可 < 1(未投部分=缓冲,RTP 视为 1.0 不亏不赚)。
    """
    if budget <= 0:
        raise ValueError("预算必须为正")
    total_weight = sum(a.weight for a in allocations)
    if total_weight > 1.0 + 1e-9:
        raise ValueError(f"分配权重之和 {total_weight:.3f} > 1")
    invested_fv = sum(a.weight * budget * a.rtp for a in allocations)
    buffer_fv = (1.0 - total_weight) * budget  # 未投缓冲按原值保留
    final_value = invested_fv + buffer_fv
    loss = budget - final_value
    return BudgetPlan(
        budget=float(budget),
        expected_final_value=round(final_value, 2),
        expected_loss=round(loss, 2),
        annual_loss_rate=round(loss / budget, 4),
        allocations=tuple(allocations),
    )
