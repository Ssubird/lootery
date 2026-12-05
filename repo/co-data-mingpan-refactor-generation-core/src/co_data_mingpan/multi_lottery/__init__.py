"""Multi-lottery honest wheeling backtest package.

This package generalises the Keno8 (kl8) honest methodology to other Chinese
welfare/sports lotteries listed in 数据接口地址.md:

  - ssq  双色球   红6/33 + 蓝1/16
  - 3d   福彩3D   3 位数字 0-9（有序）
  - 7lc  七乐彩   7 基本号 + 1 特别号，30 选 7

诚实定位（与 kl8 完全一致，见 改造计划.md §1 G1-G8）:
  所有中福彩/体彩号码层均严格 iid，没有可利用的号码预测 edge。本包**不预测中奖
  号码**，也不为任何彩种训练号码预测模型。它做的唯一事情是：把"复式/胆拖/缩水
  覆盖"这些**确定性投注结构**在真实历史开奖上系统化回测，并用 bootstrap +
  随机 null-gate 诚实暴露——任何看起来为正的 ROI 都是 max-of-N 选择偏差 +
  方差红利，整体期望仍是负 ROI（庄家边由官方返奖率决定）。
"""

from __future__ import annotations
