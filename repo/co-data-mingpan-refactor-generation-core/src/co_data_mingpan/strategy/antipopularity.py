"""维度2 反流行选号决策器 —— Stage121 双色球流行度模型的可复算实现。

``crowding_score(reds, blue)`` 复用 Stage121 ``model_fit.json`` 拟合系数,给任意
一注双色球打"扎堆分":越负越冷门(中奖后同中人数越少 -> 单份奖金越高)。

诚实边界(模型 self-disclosure):
- 只改"中了分多少",严格不改"中不中"(头奖概率恒 = 1/17,721,088)。
- 开奖号码本项目已证 iid;模型预测的是彩民扎堆行为,非开奖结果。
- 双色球有效:tier 1/2 为浮动奖,实测 corr(log winners, log prize) = -0.72,
  二等奖无封顶,拥挤度五分位之间单注奖金差 4.4 倍(3430 期实测)。

关于快乐8:``keno8_antipop_ev`` 取 0 的**理由不是**"固定奖不分池"——那个说法是错的。
官方规则第十六条规定「选十中十」采用浮动奖金,第二十条规定按注均分、单注封顶 500 万。
真正的原因是封顶在 97.6% 的中奖期里都生效(2104 期实测):选十中十仅占 RTP 3.89%,
最坏拥挤惩罚 8.84%,因此反流行对快乐8 RTP 的影响上限为 0.34%,可视为 0。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import Mapping, Sequence

SSQ_RED_MIN = 1
SSQ_RED_MAX = 33
SSQ_RED_COUNT = 6
SSQ_BLUE_MIN = 1
SSQ_BLUE_MAX = 16
BIRTHDAY_MAX = 31  # 红球 <=31 = 可作生日号
BIG_NUM_THRESHOLD = 32  # >=32 = 非生日大号
SUM_MEAN = 102.0  # 6 红和均值 (Stage121 口径)
SUM_STD = 21.0  # Stage121 generate_shoupai.py: sum_z=(sum-102)/21
BLUE_POP_FLOOR = 1e-3  # log(vs_uniform) 下限,对齐 Stage121


@dataclass(frozen=True)
class PopularityModel:
    """Stage121 拟合系数 (依赖注入,immutable)。"""

    red_coef: Mapping[int, float]
    sum_z: float
    consec_pairs: float
    same_tail_pairs: float
    ac_value: float
    all_birthday: float
    blue_vs_uniform: Mapping[int, float]


@dataclass(frozen=True)
class CrowdScore:
    reds: tuple[int, ...]
    blue: int
    score: float
    red_part: float
    pattern_part: float
    blue_part: float


def load_popularity_model(model_fit_path: Path) -> PopularityModel:
    """从 Stage121 model_fit.json 装载系数。"""
    payload = json.loads(Path(model_fit_path).read_text(encoding="utf-8"))
    coef = payload["coefficients"]
    blue_pop = payload.get("blue_popularity") or {}
    return PopularityModel(
        red_coef={i: float(coef[f"red_{i}"]) for i in range(SSQ_RED_MIN, SSQ_RED_MAX + 1)},
        sum_z=float(coef["sum_z"]),
        consec_pairs=float(coef["consec_pairs"]),
        same_tail_pairs=float(coef["same_tail_pairs"]),
        ac_value=float(coef["ac_value"]),
        all_birthday=float(coef["all_birthday"]),
        blue_vs_uniform={int(k): float(v["vs_uniform"]) for k, v in blue_pop.items()},
    )


def _validate(reds: Sequence[int], blue: int) -> tuple[int, ...]:
    values = tuple(sorted(set(int(r) for r in reds)))
    if len(values) != SSQ_RED_COUNT:
        raise ValueError(f"双色球需 6 个不重复红球,得到 {values}")
    if any(r < SSQ_RED_MIN or r > SSQ_RED_MAX for r in values):
        raise ValueError(f"红球越界 (1-33): {values}")
    if not SSQ_BLUE_MIN <= int(blue) <= SSQ_BLUE_MAX:
        raise ValueError(f"蓝球越界 (1-16): {blue}")
    return values


def _pattern_features(reds: tuple[int, ...]) -> tuple[float, int, int, int, int]:
    total = sum(reds)
    sum_z = (total - SUM_MEAN) / SUM_STD
    consec = sum(1 for a, b in zip(reds, reds[1:]) if b - a == 1)
    tails = [r % 10 for r in reds]
    same_tail = sum(1 for i in range(len(tails)) for j in range(i + 1, len(tails)) if tails[i] == tails[j])
    ac = _ac_value(reds)
    all_birthday = 1 if all(r <= BIRTHDAY_MAX for r in reds) else 0
    return sum_z, consec, same_tail, ac, all_birthday


def _ac_value(reds: tuple[int, ...]) -> int:
    diffs = {abs(a - b) for i, a in enumerate(reds) for b in reds[i + 1 :]}
    return len(diffs) - (len(reds) - 1)


def crowding_score(reds: Sequence[int], blue: int, model: PopularityModel) -> CrowdScore:
    """整注扎堆分:红球系数 + 模式特征 + 蓝球流行度对数。越负越冷门。"""
    values = _validate(reds, blue)
    red_part = sum(model.red_coef[r] for r in values)
    sum_z, consec, same_tail, ac, all_birthday = _pattern_features(values)
    pattern_part = (
        model.sum_z * sum_z
        + model.consec_pairs * consec
        + model.same_tail_pairs * same_tail
        + model.ac_value * ac
        + model.all_birthday * all_birthday
    )
    blue_part = log(max(model.blue_vs_uniform.get(int(blue), 1.0), BLUE_POP_FLOOR))
    return CrowdScore(
        reds=values,
        blue=int(blue),
        score=round(red_part + pattern_part + blue_part, 4),
        red_part=round(red_part, 4),
        pattern_part=round(pattern_part, 4),
        blue_part=round(blue_part, 4),
    )
