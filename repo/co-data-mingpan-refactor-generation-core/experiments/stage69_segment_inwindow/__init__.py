"""Stage69: in-window segmented analysis (NO forecasting).

用户澄清: 不用 last-30 选方法去赌 next-K, 而是直接看每个 30 期分段内
每个 predictor 表现, 看是否分段间有大波动 / 某些段就是某方法明显赢。
"""
