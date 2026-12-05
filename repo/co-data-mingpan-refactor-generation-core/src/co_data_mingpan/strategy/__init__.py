"""购买策略决策器子包 —— v2 诚实购买策略手册的可复算实现。

四维:窗口择时(timing)/ 反流行选号(antipopularity)/ 预算分配(budget)/
大奖命中结构(jackpot_structure),由 decider 统一编排。四维 EV 全程恒负、零号码预测。

手册: ``reports/purchase_playbook/honest_purchase_playbook_v2.md``
"""
from co_data_mingpan.strategy import antipopularity, budget, decider, jackpot_structure, timing

__all__ = ["antipopularity", "budget", "decider", "jackpot_structure", "timing"]
