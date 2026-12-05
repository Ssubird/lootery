"""DEPRECATED: payouts now live in src/co_data_mingpan/evaluation/roi.py.

保留此文件仅为不破坏 run.py 的 import。值与 PAYOUT_TABLES 一致。
"""

from __future__ import annotations

# 与 roi.py 完全一致；这里只是 mirror，请不要在两处独立修改。
XUAN9_PAYOUT: dict[int, float] = {
    9: 0.0,
    8: 2000.0,
    7: 200.0,
    6: 20.0,
    5: 5.0,
    0: 2.0,
}

XUAN10_PAYOUT: dict[int, float] = {
    10: 0.0,
    9: 8000.0,
    8: 800.0,
    7: 80.0,
    6: 5.0,
    5: 3.0,
    0: 2.0,
}
