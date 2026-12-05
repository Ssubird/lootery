"""Stage120 unified allocation — run_guard 检查 + 结构 EV/方差锚点表.

输出 experiments/stage120_unified_allocation/assets/anchors.json:
  {run_guard: {...}, anchors: [{asset_class, ev_per_yuan, var_per_yuan2, p_any_payout, method}, ...]}

诚实约束:
  - 奖级概率用超几何/组合数学精确算（kl8/ssq/dlt 固定奖、3d/pl3 直选全精确）。
  - ssq/dlt 浮动一/二等按官方理论返奖率残差近似（单注一等按 500 万封顶），明确标注。
  - keno8 三玩法给双锚点: 结构随机票 EV（精确, 悲观）+ 30 期实证回测 EV 分布（乐观,
    小样本, Stage75 max-of-N 警示）。数据缺口写 issues, 不造数。
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys
from math import comb

ROOT = "F:/桌面/彩票预测/co-llm"
sys.path.insert(0, os.path.join(ROOT, "src"))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES  # noqa: E402
from co_data_mingpan.evaluation.run_guard import (  # noqa: E402
    FalsifiedSignalError,
    assert_not_falsified,
    check_signals,
    list_falsified,
)
from co_data_mingpan.multi_lottery.ev_baselines import random_expected_roi  # noqa: E402
from co_data_mingpan.multi_lottery.specs import THREED_PRIZES, dlt_prize, ssq_prize  # noqa: E402

BASE_STAKE = 2.0
KL8_POOL, KL8_DRAWN = 80, 20
JACKPOT_CAP_PER_TICKET = 5_000_000.0  # ssq / dlt(基本投注) 单注一等奖封顶
RETURN_RATE = {"ssq": 0.50, "dlt": 0.49}  # specs.py 校核口径(2026-05-31), 标注为近似
FLOAT_TIER1_SHARE = 0.75  # 浮动池一等/二等 75/25 分配(低奖池状态官方规则), 近似
ISSUES: list[str] = []

ALLOCATION_SIGNAL_NAMES = (
    "portfolio_allocation",
    "budget_allocation",
    "unified_allocation",
    "stake_allocation",
    "kelly_criterion",
    "variance_diversification",
    "multi_lottery_portfolio",
    "stage120_unified_allocation",
)


def run_guard_section() -> dict:
    report = check_signals(ALLOCATION_SIGNAL_NAMES, context="stage120_unified_allocation")
    for name in ALLOCATION_SIGNAL_NAMES:  # 全部应静默通过(不属于任何已证伪 family)
        assert_not_falsified(name, context="stage120_unified_allocation")
    # 阳性对照: 证明 guard 不是空转 —— 已证伪 alias 必须抛 FalsifiedSignalError
    try:
        assert_not_falsified("pair_lift", context="stage120_positive_control")
        positive_control = {"raised": False, "message": "BUG: guard 未拦截已证伪 alias"}
        ISSUES.append("run_guard 阳性对照失败: pair_lift 未触发 FalsifiedSignalError")
    except FalsifiedSignalError as exc:
        positive_control = {"raised": True, "message": str(exc)[:200]}
    families = [rec.family for rec in list_falsified()]
    return {
        "module": "src/co_data_mingpan/evaluation/run_guard.py",
        "call_code": (
            "from co_data_mingpan.evaluation.run_guard import assert_not_falsified, check_signals\n"
            f"for name in {list(ALLOCATION_SIGNAL_NAMES)}:\n"
            "    assert_not_falsified(name, context='stage120_unified_allocation')  # 全部通过, 无异常\n"
            "assert_not_falsified('pair_lift')  # 阳性对照 → FalsifiedSignalError"
        ),
        "checked_signals": list(ALLOCATION_SIGNAL_NAMES),
        "check_signals_output": report.format(),
        "has_hits": report.has_hits,
        "positive_control_pair_lift": positive_control,
        "registry_family_count": len(families),
        "registry_families": families,
        "guard_env_LOTTERYGPT_RUN_GUARD": os.environ.get("LOTTERYGPT_RUN_GUARD", "<unset>"),
        "conclusion": (
            "组合/预算分配 (portfolio allocation) 不属于已证伪清单中的任何 family "
            f"(registry 实际 {len(families)} 个 family, 早期记忆口径为 9 个, 以代码为准); "
            "已证伪的是号码层信号家族, 不约束资金分配层。阳性对照确认 guard 在岗。"
        ),
    }


def hypergeom_pmf(pool: int, drawn: int, pick: int) -> dict[int, float]:
    denom = comb(pool, pick)
    return {
        h: comb(drawn, h) * comb(pool - drawn, pick - h) / denom
        for h in range(pick + 1)
    }


def moments(outcomes: list[tuple[float, float]], stake: float) -> dict:
    """outcomes: [(prob, gross_prize)], 含 prize=0 项; 返回单票 net 的期望/方差锚点."""
    p_total = sum(p for p, _ in outcomes)
    assert abs(p_total - 1.0) < 1e-12, f"prob sum {p_total}"
    ev_prize = sum(p * x for p, x in outcomes)
    e2_prize = sum(p * x * x for p, x in outcomes)
    var_net = e2_prize - ev_prize * ev_prize  # Var[net] = Var[prize]
    ev_net = ev_prize - stake
    return {
        "stake_per_ticket": stake,
        "ev_prize_per_ticket": ev_prize,
        "ev_net_per_ticket": ev_net,
        "var_net_per_ticket": var_net,
        "ev_per_yuan": ev_net / stake,
        "var_per_yuan2": var_net / (stake * stake),
        "std_per_yuan": var_net**0.5 / stake,
        "p_any_payout": sum(p for p, x in outcomes if x > 0),
    }


def kl8_anchor(play: str) -> dict:
    pick = int(play.replace("xuan", ""))
    table = PAYOUT_TABLES[play]
    pmf = hypergeom_pmf(KL8_POOL, KL8_DRAWN, pick)
    outcomes = [(p, float(table.get(h, 0.0))) for h, p in pmf.items()]
    m = moments(outcomes, BASE_STAKE)
    return {
        "asset_class": f"kl8_{play}",
        "method": "exact_hypergeometric(80,20) × PAYOUT_TABLES(2026-05-25 已校核, 全固定奖)",
        **m,
        "prize_table": {str(k): v for k, v in sorted(table.items())},
    }


def _floating_two_tier(
    fixed: list[tuple[float, float]],
    tiers: list[tuple[float, str]],  # [(prob, label)] 一等/二等
    return_rate: float,
) -> tuple[list[tuple[float, float]], dict]:
    """浮动一/二等近似: 残差 EV = 返奖率×stake − 固定奖精确 EV, 75/25 分配, 一等单注封顶."""
    ev_fixed = sum(p * x for p, x in fixed)
    residual = return_rate * BASE_STAKE - ev_fixed
    assert residual > 0, f"residual {residual} <= 0"
    (p1, label1), (p2, label2) = tiers
    prize1 = min(FLOAT_TIER1_SHARE * residual / p1, JACKPOT_CAP_PER_TICKET)
    prize2 = (residual - p1 * prize1) / p2  # 余量全给二等, 保 EV 对齐返奖率
    detail = {
        "ev_fixed_exact": ev_fixed,
        "return_rate_target": return_rate,
        "residual_ev": residual,
        label1: {"prob": p1, "implied_prize": prize1, "capped": prize1 >= JACKPOT_CAP_PER_TICKET},
        label2: {"prob": p2, "implied_prize": prize2},
    }
    return fixed + [(p1, prize1), (p2, prize2)], detail


def ssq_anchor() -> dict:
    denom = comb(33, 6)
    fixed: list[tuple[float, float]] = []
    tiers: list[tuple[float, str]] = []
    for rh in range(7):
        p_red = comb(6, rh) * comb(27, 6 - rh) / denom
        for blue in (True, False):
            p = p_red * (1 / 16 if blue else 15 / 16)
            if rh == 6:
                tiers.append((p, "tier1_6+blue" if blue else "tier2_6red"))
            else:
                fixed.append((p, ssq_prize(rh, blue)))
    outcomes, detail = _floating_two_tier(fixed, tiers, RETURN_RATE["ssq"])
    m = moments(outcomes, BASE_STAKE)
    m_floor = moments(fixed + [(p, 0.0) for p, _ in tiers], BASE_STAKE)
    return {
        "asset_class": "ssq_single",
        "method": (
            "固定奖 exact_combinatorial(红 hypergeom 6/33 × 蓝 1/16); 浮动一/二等按官方理论"
            "返奖率≈50% 残差近似(75/25 分配, 一等单注封顶 500 万) — 近似已标注"
        ),
        **m,
        "ev_per_yuan_fixed_floor": m_floor["ev_per_yuan"],
        "var_per_yuan2_fixed_floor": m_floor["var_per_yuan2"],
        "floating_approx": detail,
    }


def dlt_anchor() -> dict:
    denom_f, denom_b = comb(35, 5), comb(12, 2)
    fixed: list[tuple[float, float]] = []
    tiers_map: dict[str, float] = {}
    for fh in range(6):
        p_f = comb(5, fh) * comb(30, 5 - fh) / denom_f
        for bh in range(3):
            p = p_f * comb(2, bh) * comb(10, 2 - bh) / denom_b
            if fh == 5 and bh == 2:
                tiers_map["tier1_5+2"] = p
            elif fh == 5 and bh == 1:
                tiers_map["tier2_5+1"] = p
            else:
                fixed.append((p, dlt_prize(fh, bh)))
    tiers = [(tiers_map["tier1_5+2"], "tier1_5+2"), (tiers_map["tier2_5+1"], "tier2_5+1")]
    outcomes, detail = _floating_two_tier(fixed, tiers, RETURN_RATE["dlt"])
    m = moments(outcomes, BASE_STAKE)
    m_floor = moments(fixed + [(p, 0.0) for p, _ in tiers], BASE_STAKE)
    return {
        "asset_class": "dlt_single_basic",
        "method": (
            "固定奖 exact_combinatorial(前区 hypergeom 5/35 × 后区 hypergeom 2/12, 2019 版"
            "9 奖级); 浮动一/二等按官方理论返奖率≈49% 残差近似(75/25, 基本投注一等单注封顶"
            " 500 万, 不含追加) — 近似已标注"
        ),
        **m,
        "ev_per_yuan_fixed_floor": m_floor["ev_per_yuan"],
        "var_per_yuan2_fixed_floor": m_floor["var_per_yuan2"],
        "floating_approx": detail,
    }


def digit_zhixuan_anchor(asset_class: str, lottery_label: str) -> dict:
    prize = THREED_PRIZES["zhixuan"]
    outcomes = [(1 / 1000, prize), (1 - 1 / 1000, 0.0)]
    m = moments(outcomes, BASE_STAKE)
    return {
        "asset_class": asset_class,
        "method": f"exact(直选 p=1/1000 × 固定奖 {prize:.0f} 元, {lottery_label} 全固定奖无近似)",
        **m,
    }


def _play_roi_stats(rows: list[dict], play: str) -> dict | None:
    rois = [float(r["roi"]) for r in rows if r.get("play") == play]
    if not rois:
        return None
    return {
        "n_configs": len(rois),
        "median_roi": statistics.median(rois),
        "mean_roi": statistics.fmean(rois),
        "min_roi": min(rois),
        "max_roi": max(rois),
    }


def empirical_keno8_section() -> dict:
    """乐观锚点: 30 期实证回测 ROI 分布(全配置分布而非 top-1, 降低 max-of-N 偏差)."""
    out: dict = {
        "caveat": (
            "30 期小样本 (v83 static 2026099-2026128), 模型选号(stage39/40)非随机票; "
            "top-1 ROI 受 Stage75 max-of-N 选择偏差警示, 故报告全配置 median/range 而非最优值"
        ),
        "stage50": {},
        "stage57": {},
    }
    s50_paths = sorted(glob.glob(os.path.join(ROOT, "reports/archive/*/stage50_report.json")))
    if s50_paths:
        d = json.load(open(s50_paths[-1], encoding="utf-8"))
        out["stage50"]["source_file"] = s50_paths[-1].replace("\\", "/")
        out["stage50"]["source_info"] = d.get("source_info")
        for play in ("xuan3", "xuan5"):
            out["stage50"][play] = _play_roi_stats(d["historical_configs"], play)
        out["stage50"]["xuan7"] = None  # stage50 sweep 不含 xuan7
    else:
        ISSUES.append("stage50_report.json 未找到, 实证锚点缺 stage50 维度")
    s57_path = os.path.join(ROOT, "reports/stage57_wheeling/stage57_report.json")
    if os.path.exists(s57_path):
        d = json.load(open(s57_path, encoding="utf-8"))
        out["stage57"]["source_file"] = s57_path.replace("\\", "/")
        out["stage57"]["source_info"] = d.get("source_info")
        for play in ("xuan3", "xuan5", "xuan7"):
            out["stage57"][play] = _play_roi_stats(d["configs"], play)
    else:
        ISSUES.append("stage57_report.json 未找到, 实证锚点缺 stage57 维度")
    return out


def crosscheck_ev_baselines(anchors: list[dict]) -> dict:
    """固定奖下限 EV 与项目 ev_baselines.random_expected_roi 对账(浮动记 0 同口径)."""
    checks = {}
    by_class = {a["asset_class"]: a for a in anchors}
    pairs = [
        ("ssq_single", random_expected_roi("ssq")["expected_roi"], "ev_per_yuan_fixed_floor"),
        ("dlt_single_basic", random_expected_roi("dlt")["expected_roi"], "ev_per_yuan_fixed_floor"),
        ("3d_zhixuan_single", random_expected_roi("3d")["zhixuan"]["expected_roi"], "ev_per_yuan"),
        ("pl3_zhixuan_single", random_expected_roi("pl3")["zhixuan"]["expected_roi"], "ev_per_yuan"),
    ]
    for cls, ref, key in pairs:
        mine = by_class[cls][key]
        ok = abs(mine - ref) < 1e-6
        checks[cls] = {"this_script": mine, "ev_baselines": ref, "match": ok}
        if not ok:
            ISSUES.append(f"crosscheck 失配: {cls} {mine} vs ev_baselines {ref}")
    return checks


def main() -> None:
    anchors = [
        kl8_anchor("xuan3"),
        kl8_anchor("xuan5"),
        kl8_anchor("xuan7"),
        ssq_anchor(),
        dlt_anchor(),
        digit_zhixuan_anchor("3d_zhixuan_single", "福彩3D"),
        digit_zhixuan_anchor("pl3_zhixuan_single", "排列三"),
    ]
    payload = {
        "meta": {
            "stage": "stage120_unified_allocation/anchors",
            "generated_at": "2026-06-11",
            "base_stake_yuan": BASE_STAKE,
            "definitions": {
                "ev_per_yuan": "E[net]/stake, net=奖金-票款, 单票单期",
                "var_per_yuan2": "Var[net]/stake^2 (= Var[prize]/stake^2)",
                "p_any_payout": "P(单票任意奖级 gross>0), 浮动奖级计入",
            },
        },
        "run_guard": run_guard_section(),
        "anchors": anchors,
        "empirical_keno8_30p": empirical_keno8_section(),
        "crosscheck_vs_ev_baselines": crosscheck_ev_baselines(anchors),
        "honesty_notes": [
            "所有资产 ev_per_yuan < 0: 任何凸组合/预算分配的组合 EV 仍 < 0, 数学上不可能为正;"
            " 本锚点表只服务于分配形态与方差权衡的量化, 不是盈利策略",
            "ssq/dlt 浮动一/二等为返奖率残差近似(标注 capped/implied_prize), 其 var_per_yuan2"
            " 由隐含奖金主导, 属量级锚点; fixed_floor 字段给出浮动记 0 的精确下限口径",
            "keno8 双锚点: 结构 EV(本表, 精确悲观) + empirical_keno8_30p(乐观, 30 期小样本,"
            " Stage75 max-of-N 警示); 结论必须在两个锚点下分别报告",
            "号码层 iid(27 tests p>0.05)/跨彩种无相关(Stage54/56)/top-N ROI 选择偏差(Stage75)"
            " 等已证伪结论不因本实验复活",
        ],
        "issues": ISSUES,
    }
    out_path = os.path.join(ROOT, "experiments/stage120_unified_allocation/assets/anchors.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"written: {out_path}")
    for a in anchors:
        print(
            f"{a['asset_class']:>20}  ev/yuan={a['ev_per_yuan']:+.6f}  "
            f"var/yuan^2={a['var_per_yuan2']:.6g}  p_any={a['p_any_payout']:.6g}"
        )
    print("issues:", ISSUES or "none")


if __name__ == "__main__":
    main()
