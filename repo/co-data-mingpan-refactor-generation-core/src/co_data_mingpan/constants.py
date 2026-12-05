"""Shared Keno8 constants."""

KENO8_MIN_NUMBER = 1
KENO8_MAX_NUMBER = 80
KENO8_DRAW_SIZE = 20
KENO8_NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
POOL12_SIZE = 12
POOL10_SIZE = 10
PICK5_SIZE = 5
BASE_STAKE = 2.0
# 中福彩快乐 8 官方赔率（2025-12-30 新规后，单注 2 元）。
# 与 2026 年新浪/中彩网开奖数据对齐：选5 中4 = 21 元（曾经记忆为 20）。
XUAN5_PRIZES: dict[int, float] = {3: 3.0, 4: 21.0, 5: 1000.0}
