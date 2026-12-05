"""Random-pool null gate — 从 backtest.py 拆出 (300 行硬限)。

诚实约束 (改造计划 G5): 用同样的复式/缩水/胆拖结构、但号码池随机, 跑 R 次,
返回单边 p 值 P(null_roi >= model_roi)。这就是用来证明这些确定性投注结构本身
**不带号码预测 edge**, 任何为正的事后 ROI 只是方差红利。
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from co_data_mingpan.multi_lottery.builders import evaluate_config
from co_data_mingpan.multi_lottery.plays import PlayConfig
from co_data_mingpan.multi_lottery.specs import LotterySpec, get_spec

NULL_REPLICATES = 200
SIGNIFICANCE = 0.05
_POSITIONAL_MODES = frozenset({"zhixuan_pos", "pl5_pos", "pl5_zhixuan"})


def null_gate(
    cfg: PlayConfig,
    target_draws: Sequence[dict],
    model_roi: float,
    *,
    main_pool_size: int,
    blue_pool_size: int,
    replicates: int = NULL_REPLICATES,
    multiplier: int = 1,
) -> dict[str, Any] | None:
    """Random-pool null over the SAME target draws the model was scored on.

    target_draws 由调用方 (backtest) 用 _target_draws 选出, 保证 model 与 null 用
    完全相同的开奖期。返回 None 表示该结构对某期不适用 (pool 太小)。
    """
    spec = get_spec(cfg.lottery)
    null_rois: list[float] = []
    for rep in range(replicates):
        roi = _null_replicate(spec, cfg, target_draws, rep, main_pool_size, blue_pool_size, multiplier)
        if roi is None:
            return None
        null_rois.append(roi)
    null_rois.sort()
    geq = sum(1 for r in null_rois if r >= model_roi)
    p_value = (geq + 1) / (len(null_rois) + 1)
    return {
        "null_replicates": replicates,
        "null_roi_mean": round(sum(null_rois) / len(null_rois), 6),
        "null_roi_p95": round(null_rois[int(0.95 * len(null_rois))], 6),
        "null_roi_max": round(null_rois[-1], 6),
        "null_p_value": round(p_value, 6),
        "null_pass": p_value < SIGNIFICANCE,
    }


def _null_replicate(
    spec: LotterySpec,
    cfg: PlayConfig,
    draws: Sequence[dict],
    rep: int,
    main_pool_size: int,
    blue_pool_size: int,
    multiplier: int,
) -> float | None:
    total_stake = total_net = 0.0
    for draw in draws:
        rng = random.Random(f"ml_null_{cfg.lottery}_{draw['period']}_{rep}")
        main_pool = _random_pool(spec.main_zone, main_pool_size, rng)
        blue_pool = _random_pool(spec.special_zone, blue_pool_size, rng) if spec.special_zone else []
        pos_pools = _random_pos_pools(cfg, rng) if cfg.mode in _POSITIONAL_MODES else None
        r = evaluate_config(
            cfg, red_pool=main_pool, blue_pool=blue_pool,
            draw_main=draw["main"], draw_special=draw.get("special"), multiplier=multiplier,
            pos_pools=pos_pools, draw_back=draw.get("back"),
        )
        if r is None:
            return None
        total_stake += r.stake
        total_net += r.net_profit
    return total_net / total_stake if total_stake else 0.0


def _random_pool(zone, size: int, rng: random.Random) -> list[int]:
    if zone is None:
        return []
    universe = list(range(zone.low, zone.high + 1))
    rng.shuffle(universe)
    return universe[:size]


def _random_pos_pools(cfg: PlayConfig, rng: random.Random) -> list[list[int]]:
    """Random per-position digit pools for the 3d zhixuan_pos null baseline."""
    pools: list[list[int]] = []
    for width in cfg.params["pos_widths"]:
        digits = list(range(10))
        rng.shuffle(digits)
        pools.append(digits[:width])
    return pools
