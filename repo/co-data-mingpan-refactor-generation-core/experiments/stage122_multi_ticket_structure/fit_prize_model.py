# -*- coding: utf-8 -*-
"""Stage122 step1: 从双色球 2003-2026 共 3460 期真实奖金数据拟合经验奖金模型.

产出 prize_model.json, 供多票结构决策仿真使用:
- prize1_by_n1 / prize2_by_n2: 单注奖金随同奖注数的经验分位表 (近10年为主, 旧时代单列)
- baseline: 近2年平均注数 + 同奖人数基线 lambda1/lambda2 (含均匀不变量交叉验证)
- cold_factor: Stage121 反流行折减, 保守(OOS lift)/乐观(picks_vs_median)双口径

诚实红线:
- 头奖概率恒 = 注数/17,721,088, 与号码排布结构无关; 本模型只改"中了分多少", 不改"中不中".
- 所有玩法 EV 恒负; 本产物是结构决策支持, 不是盈利策略.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = EXP_ROOT / "stage121_ssq_antipopularity/_fetch/ssq_prize_history.json"
STAGE121_FIT = EXP_ROOT / "stage121_ssq_antipopularity/model_fit.json"
STAGE121_SHOUPAI = EXP_ROOT / "stage121_ssq_antipopularity/shoupai_recommendation.json"
OUT_PATH = Path(__file__).resolve().parent / "prize_model.json"

C_JACKPOT = 17_721_088        # C(33,6) * 16
N_WRONG_BLUE = 15             # 二等奖 = 6红全对+蓝错, 概率 15/17,721,088
TICKET_PRICE = 2
CAP_5M = 5_000_000
CAP_10M = 10_000_000

MODERN_CUTOFF = "2016-06-11"      # 近10年主表
BASELINE_CUTOFF = "2024-06-11"    # 近2年当代基准
CAP500W_END = "2007-09-09"        # 实测: 此前 99.6% 中奖期 prize1 顶格 500万
INVARIANT_BAND = (0.8, 1.2)       # mean_n1 / (bets/C_JACKPOT) 允许带, 出界=数据或代码有 bug
POT2_RATIO_MIN = 0.01             # pot2/sales 正常中位 ~0.065; 低于 1% = 数据源异常期

N1_BINS = {1: (1, 1), 2: (2, 2), 3: (3, 3), 5: (4, 6), 10: (9, 11), 20: (17, 24)}
N2_BINS = [(1, 50), (51, 100), (101, 150), (151, 200), (201, 300), (301, 500), (501, 10**9)]
PRIZE2_GRID_N2 = [50, 100, 150, 200, 300, 500]


def _to_int(value) -> int:
    """金额字段是字符串, 个别可能为空 → 0 (调用方再按 sales/n 过滤)."""
    if value is None:
        return 0
    text = str(value).strip().replace(",", "")
    return int(float(text)) if text else 0


def load_rows() -> list[dict]:
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows = [
        {
            "period": r["period"], "date": r["date"],
            "n1": _to_int(r["n1"]), "n2": _to_int(r["n2"]),
            "prize1": _to_int(r["prize1"]), "prize2": _to_int(r["prize2"]),
            "sales": _to_int(r["sales"]), "pool": _to_int(r["pool"]),
        }
        for r in raw
    ]
    rows.sort(key=lambda r: r["date"])
    return rows


def _quantile(sorted_vals: list, frac: float) -> float:
    pos = frac * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    weight = pos - lo
    return sorted_vals[lo] * (1 - weight) + sorted_vals[hi] * weight


def summarize(values: list) -> dict:
    v = sorted(values)
    return {
        "count": len(v),
        "p25": round(_quantile(v, 0.25)),
        "median": round(_quantile(v, 0.50)),
        "p75": round(_quantile(v, 0.75)),
        "min": v[0],
        "max": v[-1],
    }


def prize1_table(rows: list[dict]) -> dict:
    """n1 分桶单注一等奖分位表.

    frac_eq_10m/frac_eq_5m 为恰好等于该值的期占比: 10M=现行封顶(2009 双部制),
    5M=2007-09 前封顶; 现代期偶见 5M 是总头奖额≈1亿/20 的算术巧合, 非封顶约束.
    """
    table = {}
    for target, (lo, hi) in N1_BINS.items():
        prizes = [r["prize1"] for r in rows if lo <= r["n1"] <= hi and r["prize1"] > 0]
        if not prizes:
            table[str(target)] = {"count": 0, "bin_n1": [lo, hi]}
            continue
        stats = summarize(prizes)
        stats["bin_n1"] = [lo, hi]
        stats["frac_eq_10m"] = round(sum(1 for p in prizes if p == CAP_10M) / len(prizes), 4)
        stats["frac_eq_5m"] = round(sum(1 for p in prizes if p == CAP_5M) / len(prizes), 4)
        table[str(target)] = stats
    return table


def split_prize2_anomalies(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    ok, bad = [], []
    for r in rows:
        if r["n2"] <= 0 or r["sales"] <= 0 or r["prize2"] <= 0:
            continue
        ratio = r["n2"] * r["prize2"] / r["sales"]
        (ok if ratio >= POT2_RATIO_MIN else bad).append(r)
    return ok, bad


def prize2_table(rows: list[dict]) -> list[dict]:
    ok, _ = split_prize2_anomalies(rows)
    buckets = []
    for lo, hi in N2_BINS:
        prizes = [r["prize2"] for r in ok if lo <= r["n2"] <= hi]
        if not prizes:
            continue
        stats = summarize(prizes)
        stats["bin_n2"] = [lo, min(hi, max(r["n2"] for r in ok))]
        buckets.append(stats)
    return buckets


def _ols_loglog(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return slope, 1 - ss_res / ss_tot


def prize2_stability(rows: list[dict]) -> dict:
    """检验 prize2*n2 ≈ 二等奖池 (≈ 固定比例×销售额) 的稳定性."""
    ok, bad = split_prize2_anomalies(rows)
    ratios = sorted(r["n2"] * r["prize2"] / r["sales"] for r in ok)
    slope, r2 = _ols_loglog(
        [math.log(r["n2"]) for r in ok], [math.log(r["prize2"]) for r in ok]
    )
    return {
        "pot2_over_sales": {
            "median": round(_quantile(ratios, 0.5), 4),
            "p10": round(_quantile(ratios, 0.10), 4),
            "p90": round(_quantile(ratios, 0.90), 4),
            "cv": round(statistics.pstdev(ratios) / statistics.mean(ratios), 3),
        },
        "loglog_slope_prize2_vs_n2": round(slope, 3),
        "loglog_r2": round(r2, 3),
        "interpretation": (
            "斜率≈-1 且 R²高 ⇒ prize2≈二等奖池/n2 成立; "
            "pot2/sales 中位即二等奖池占销售额比例, p10-p90 为派奖/奖池调节带"
        ),
        "excluded_anomalies": [
            {"period": r["period"], "n2": r["n2"], "prize2": r["prize2"],
             "pot2_over_sales": round(r["n2"] * r["prize2"] / r["sales"], 5)}
            for r in bad
        ],
    }


def prize2_formula_recent(rows: list[dict]) -> dict:
    """当代口径: 用近2年二等奖池中位数给出 prize2 ≈ pot2/n2 的速查网格."""
    recent_ok, _ = split_prize2_anomalies(
        [r for r in rows if r["date"] >= BASELINE_CUTOFF]
    )
    pot2_median = _quantile(sorted(r["n2"] * r["prize2"] for r in recent_ok), 0.5)
    return {
        "window": f"{BASELINE_CUTOFF}..now",
        "n_draws": len(recent_ok),
        "pot2_median": round(pot2_median),
        "formula": "prize2 ≈ pot2_median / n2",
        "grid": {str(n2): round(pot2_median / n2) for n2 in PRIZE2_GRID_N2},
    }


def compute_baseline(rows: list[dict]) -> dict:
    recent = [r for r in rows if r["date"] >= BASELINE_CUTOFF and r["sales"] > 0]
    bets = statistics.mean(r["sales"] for r in recent) / TICKET_PRICE
    mean_n1 = statistics.mean(r["n1"] for r in recent)
    mean_n2 = statistics.mean(r["n2"] for r in recent)
    lambda1_uniform = bets / C_JACKPOT
    lambda2_uniform = bets * N_WRONG_BLUE / C_JACKPOT
    ratio = mean_n1 / lambda1_uniform
    # 红线1校验: iid 开奖下 E[n1]=注数/17,721,088 (线性期望, 与彩民扎堆无关), 出界=bug
    if not INVARIANT_BAND[0] <= ratio <= INVARIANT_BAND[1]:
        raise AssertionError(
            f"概率不变量校验失败: mean_n1/(bets/C)={ratio:.3f} 出界 {INVARIANT_BAND}"
        )
    return {
        "window": f"{BASELINE_CUTOFF}..now",
        "n_draws": len(recent),
        "mean_sales": round(bets * TICKET_PRICE),
        "bets": round(bets),
        "lambda1": round(mean_n1, 3),
        "lambda2": round(mean_n2, 2),
        "lambda1_uniform_pred": round(lambda1_uniform, 3),
        "lambda2_uniform_pred": round(lambda2_uniform, 2),
        "invariant_check_ratio": round(ratio, 3),
        "note": (
            "lambda1/lambda2 取实测均值(平均组合同奖人数基线, 已吸收复式等口径差); "
            "uniform_pred=注数/17,721,088 (及×15) 为概率不变量交叉验证, 比值≈1 通过"
        ),
    }


def compute_cold_factor(lambda1: float, lambda2: float) -> dict:
    fit = json.loads(STAGE121_FIT.read_text(encoding="utf-8"))
    shoupai = json.loads(STAGE121_SHOUPAI.read_text(encoding="utf-8"))
    lift = fit["oos_validation"]["lift_hot_vs_cold_actual"]      # 1.546
    log_gap = shoupai["picks_vs_median_crowd"]                   # -0.884
    conservative = 1.0 / lift
    optimistic = math.exp(log_gap)
    return {
        "conservative": round(conservative, 4),
        "optimistic": round(optimistic, 4),
        "sources": {
            "conservative": f"Stage121 OOS lift_hot_vs_cold_actual={lift} → 1/lift",
            "optimistic": f"Stage121 picks_vs_median_crowd={log_gap} → exp({log_gap})",
        },
        "lambda1_cold": {
            "conservative": round(lambda1 * conservative, 3),
            "optimistic": round(lambda1 * optimistic, 3),
        },
        "lambda2_cold": {
            "conservative": round(lambda2 * conservative, 2),
            "optimistic": round(lambda2 * optimistic, 2),
        },
        "note": (
            "折减只作用于同奖人数期望(红球组合扎堆), 不改任何中奖概率; "
            "冷蓝球(如 1/15/16, vs_uniform≈0.80-0.82)对 lambda1 还有少量额外折减, 未计入"
        ),
    }


def build_model(rows: list[dict]) -> dict:
    modern = [r for r in rows if r["date"] >= MODERN_CUTOFF]
    old_mid = [r for r in rows if CAP500W_END <= r["date"] < MODERN_CUTOFF]
    old_500w = [r for r in rows if r["date"] < CAP500W_END]
    baseline = compute_baseline(rows)
    return {
        "source": str(DATA_PATH),
        "n_draws_total": len(rows),
        "prize1_by_n1": {
            "modern_2016_2026": prize1_table(modern),
            "old_2007_2016_transition": prize1_table(old_mid),
            "old_2003_2007_cap500w": prize1_table(old_500w),
        },
        "prize2_by_n2": {
            "modern_2016_2026_buckets": prize2_table(modern),
            "old_2003_2016_buckets": prize2_table(old_mid + old_500w),
            "stability_check_modern": prize2_stability(modern),
            "formula_recent2y": prize2_formula_recent(rows),
        },
        "baseline": baseline,
        "cold_factor": compute_cold_factor(baseline["lambda1"], baseline["lambda2"]),
        "era_note": (
            "2003-02~2007-09: 单注一等奖封顶500万且 99.6% 中奖期顶格(奖池远大于头奖注数); "
            "2007-09~2016-06: 过渡期, 双部制1000万封顶逐步落地(首个恰好1000万=09006期 2009-01-13), "
            "另有多轮派奖致 5.3% 期 >1000万, 此段分布混杂仅作参考; "
            "2016-06 至今为现行结构: n1<=3 时 1000万顶格几乎必然, n1>=8 后封顶不再约束, "
            "单注奖金随 n1 缓降(总头奖额随 n1 增大而走高, 非简单 池/n1)"
        ),
        "honest_notes": [
            "头奖概率恒 = 注数/17,721,088, 与号码排布/冷热结构无关; baseline.invariant_check_ratio 即该不变量的实测验证",
            "开奖号码 iid (本项目已证); Stage121 预测的是彩民扎堆行为, 反流行只改'中了分多少', 不改'中不中'",
            "所有玩法 EV 恒负, 本文件是'既然要玩, 哪种结构最符合目标'的决策支持, 不是盈利策略",
            "复式/胆拖按 sales/2 折算单式注数, 与开奖公告口径一致",
        ],
    }


def main() -> None:
    rows = load_rows()
    model = build_model(rows)
    OUT_PATH.write_text(
        json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    b, c = model["baseline"], model["cold_factor"]
    print(f"draws={model['n_draws_total']} -> {OUT_PATH}")
    print(f"baseline: bets={b['bets']:,} lambda1={b['lambda1']} lambda2={b['lambda2']} "
          f"invariant_ratio={b['invariant_check_ratio']}")
    print(f"cold_factor: conservative={c['conservative']} optimistic={c['optimistic']} "
          f"lambda1_cold={c['lambda1_cold']}")


if __name__ == "__main__":
    main()
