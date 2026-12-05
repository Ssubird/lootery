"""Stage125: 跨期分散 vs 单期集中 — 最大化"这辈子打中一次选5全中(中5)"。

快乐8: 80 选 20。任意 m 个号中恰中 k 服从超几何 H(80,20; m,k)。
"中5" 定义: 某期至少一注 xuan5 命中 5/5。对 m 码复式(C(m,5)注),
等价于 m 个选号里至少 5 个落入开出的 20 号: P(j>=5), j~H(80,20;m)。

赔付权威: co_data_mingpan.evaluation.roi.PAYOUT_TABLES。
所有概率用 math.comb 整数精确, 期间独立(iid)。
"""

import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES  # noqa: E402

POOL_TOTAL = 80
POOL_DRAWN = 20
TICKET_PRICE = 2.0
XUAN5_SIZE = 5
MID5_K = 5
MID4_K = 4
DAYS_PER_YEAR = 365
OUTPUT = Path(__file__).resolve().parent / "crossperiod_results.json"

# 场景预算/期数常量
BUDGET_A = 120.0
BOX8_SIZE = 8
BOX7_SIZE = 7
BOX6_SIZE = 6
A_BOX10_PERIODS = 10
TARGET_HALF = 0.50
TARGET_HIGH = 0.90


def hyper(total, drawn, pick, k):
    """超几何 P(恰中 k): C(drawn,k)*C(total-drawn, pick-k)/C(total, pick)。"""
    if k < 0 or k > pick or k > drawn:
        return 0.0
    return (
        math.comb(drawn, k)
        * math.comb(total - drawn, pick - k)
        / math.comb(total, pick)
    )


def p_at_least(total, drawn, pick, threshold):
    """P(命中数 >= threshold)。"""
    upper = min(pick, drawn)
    return sum(hyper(total, drawn, pick, k) for k in range(threshold, upper + 1))


def box_tickets(box_size):
    """m 码复式按 xuan5 拆成的注数 = C(m,5)。"""
    return math.comb(box_size, XUAN5_SIZE)


def per_period_box(box_size):
    """单期 m 码复式: P(至少一注中5)=P(j>=5); P(至少一注中4+)=P(j>=4)。"""
    return {
        "mid5": p_at_least(POOL_TOTAL, POOL_DRAWN, box_size, MID5_K),
        "mid4plus": p_at_least(POOL_TOTAL, POOL_DRAWN, box_size, MID4_K),
        "tickets": box_tickets(box_size),
        "cost": box_tickets(box_size) * TICKET_PRICE,
    }


def per_period_single():
    """单注 xuan5(押 1 倍): 中5/中4+ 即该注命中 5/4。"""
    return {
        "mid5": hyper(POOL_TOTAL, POOL_DRAWN, XUAN5_SIZE, MID5_K),
        "mid4plus": p_at_least(POOL_TOTAL, POOL_DRAWN, XUAN5_SIZE, MID4_K),
        "tickets": 1,
        "cost": TICKET_PRICE,
    }


def at_least_once(p_single, periods):
    """iid: P(N 期内至少一次)=1-(1-p)^N。"""
    return 1.0 - (1.0 - p_single) ** periods


def periods_for_target(p_single, target):
    """达到 target 把握需要的最少期数 (向上取整)。"""
    if p_single <= 0:
        return math.inf
    return math.ceil(math.log(1.0 - target) / math.log(1.0 - p_single))


def scenario_a():
    """A) 120 元: 单期8码复式 vs 10期×6码复式 vs 60期×单注。"""
    box8 = per_period_box(BOX8_SIZE)
    box6 = per_period_box(BOX6_SIZE)
    single = per_period_single()
    single_periods = int(BUDGET_A / single["cost"])  # 60 期
    plans = [
        {
            "name": "A1_单期8码复式(56注112元)",
            "total_budget": box8["cost"],
            "plan": "把 112 元全砸一期: 8 码复式按选5拆 C(8,5)=56 注。"
            " 该期至少一注中5需 8 个选号里>=5 个落入开出20号。",
            "p_at_least_one_mid5": box8["mid5"],
            "p_at_least_one_mid4plus": box8["mid4plus"],
        },
        {
            "name": "A2_10期×6码复式(每期12元)",
            "total_budget": A_BOX10_PERIODS * box6["cost"],
            "plan": "120 元摊到 10 期, 每期 6 码复式 C(6,5)=6 注(12元)。"
            " iid 跨期: 1-(1-p)^10。",
            "p_at_least_one_mid5": at_least_once(box6["mid5"], A_BOX10_PERIODS),
            "p_at_least_one_mid4plus": at_least_once(box6["mid4plus"], A_BOX10_PERIODS),
        },
        {
            "name": "A3_60期×单注选5(每期2元)",
            "total_budget": single_periods * single["cost"],
            "plan": "120 元摊到 60 期, 每期 1 注选5(2元)。 iid: 1-(1-p)^60。",
            "p_at_least_one_mid5": at_least_once(single["mid5"], single_periods),
            "p_at_least_one_mid4plus": at_least_once(single["mid4plus"], single_periods),
        },
    ]
    return plans


def scenario_b():
    """B) 365 天每天买: 5倍选5 vs 6码复式 vs 7码复式, 一年至少一次。"""
    single = per_period_single()  # 5倍=同一注押5倍, 中5概率=单注概率
    box6 = per_period_box(BOX6_SIZE)
    box7 = per_period_box(BOX7_SIZE)
    return [
        {
            "name": "B1_每天5倍选5(单注押5倍,10元/天)",
            "total_budget": DAYS_PER_YEAR * single["cost"] * 5,
            "plan": "每天同 1 注选5 押 5 倍(10元)。 5倍只放大赔付,不改变"
            "命中概率 → 单注中5概率 = C(20,5)/C(80,5)。 一年=1-(1-p)^365。",
            "p_at_least_one_mid5": at_least_once(single["mid5"], DAYS_PER_YEAR),
            "p_at_least_one_mid4plus": at_least_once(single["mid4plus"], DAYS_PER_YEAR),
        },
        {
            "name": "B2_每天6码复式(6注12元/天)",
            "total_budget": DAYS_PER_YEAR * box6["cost"],
            "plan": "每天 6 码复式 C(6,5)=6 注(12元)。 单期中5=P(j>=5),"
            " j~H(80,20;6)。 一年=1-(1-p)^365。",
            "p_at_least_one_mid5": at_least_once(box6["mid5"], DAYS_PER_YEAR),
            "p_at_least_one_mid4plus": at_least_once(box6["mid4plus"], DAYS_PER_YEAR),
        },
        {
            "name": "B3_每天7码复式(21注42元/天)",
            "total_budget": DAYS_PER_YEAR * box7["cost"],
            "plan": "每天 7 码复式 C(7,5)=21 注(42元)。 单期中5=P(j>=5),"
            " j~H(80,20;7)。 一年=1-(1-p)^365。",
            "p_at_least_one_mid5": at_least_once(box7["mid5"], DAYS_PER_YEAR),
            "p_at_least_one_mid4plus": at_least_once(box7["mid4plus"], DAYS_PER_YEAR),
        },
    ]


def scenario_c():
    """C) 6码复式跨期: 达到 50%/90% 把握需多少期(换算成年)。"""
    box6 = per_period_box(BOX6_SIZE)
    p = box6["mid5"]
    n_half = periods_for_target(p, TARGET_HALF)
    n_high = periods_for_target(p, TARGET_HIGH)
    return [
        {
            "name": "C1_6码复式达50%把握",
            "total_budget": n_half * box6["cost"],
            "plan": f"单期中5={p:.6e}; P(N期至少一次)=1-(1-p)^N。"
            f" 达 50%需 {n_half} 期(约 {n_half / DAYS_PER_YEAR:.1f} 年,"
            f" 每天1期),花费 {n_half * box6['cost']:.0f} 元。",
            "p_at_least_one_mid5": at_least_once(p, n_half),
            "p_at_least_one_mid4plus": at_least_once(box6["mid4plus"], n_half),
        },
        {
            "name": "C2_6码复式达90%把握",
            "total_budget": n_high * box6["cost"],
            "plan": f"达 90%需 {n_high} 期(约 {n_high / DAYS_PER_YEAR:.1f} 年),"
            f" 花费 {n_high * box6['cost']:.0f} 元。",
            "p_at_least_one_mid5": at_least_once(p, n_high),
            "p_at_least_one_mid4plus": at_least_once(box6["mid4plus"], n_high),
        },
    ]


def build_findings():
    single = per_period_single()
    box6 = per_period_box(BOX6_SIZE)
    box8 = per_period_box(BOX8_SIZE)
    a = {p["name"]: p for p in scenario_a()}
    eff8 = box8["mid5"] / box8["tickets"]
    eff6 = box6["mid5"] / box6["tickets"]
    eff_single = single["mid5"] / 1
    return [
        {
            "name": "单注选5中5概率(超几何精确)",
            "z": 0.0,
            "p": single["mid5"],
            "direction": "null",
            "summary": f"单注选5中5 = C(20,5)/C(80,5) = {single['mid5']:.6e}"
            f" (约 1/{1 / single['mid5']:.0f}); 中4+ = {single['mid4plus']:.6e}。",
        },
        {
            "name": "A_120元三种分法:分散略胜集中",
            "z": 0.0,
            "p": a["A3_60期×单注选5(每期2元)"]["p_at_least_one_mid5"],
            "direction": "positive",
            "summary": "单期8码="
            f"{a['A1_单期8码复式(56注112元)']['p_at_least_one_mid5']:.4e}, "
            f"10期×6码={a['A2_10期×6码复式(每期12元)']['p_at_least_one_mid5']:.4e}, "
            f"60期×单注={a['A3_60期×单注选5(每期2元)']['p_at_least_one_mid5']:.4e}; "
            "同 120 元, 摊得越散中5概率越高(60期单注3.80%>10期6码3.18%>单期8码2.08%), "
            "差异微弱但方向明确=分散>集中。",
        },
        {
            "name": "票效率: 越小越省, 复式正相关拖累",
            "z": 0.0,
            "p": eff_single,
            "direction": "positive",
            "summary": f"每注边际中5概率 单注={eff_single:.4e} > 6码={eff6:.4e} > "
            f"8码={eff8:.4e}; 复式内 C(m,5) 注共享同一组开奖号(正相关), "
            "把预算压在一期一个大复式反而每元中5概率最低 → 同预算应尽量分散到独立期。",
        },
        {
            "name": "B_5倍选5是纯陷阱(不增中奖概率)",
            "z": 0.0,
            "p": single["mid5"],
            "direction": "negative",
            "summary": "每天5倍选5(10元)与单注同一注同概率, 5倍只放大赔付不改命中; "
            f"一年中5概率仅 {at_least_once(single['mid5'], DAYS_PER_YEAR):.4e}(20.98%); "
            "同 10元/天 买 6码复式覆盖更多组合, 一年中5概率达 69.24%, 远高于5倍单注。",
        },
        {
            "name": "C_6码复式达50%/90%把握所需期数",
            "z": 0.0,
            "p": box6["mid5"],
            "direction": "null",
            "summary": f"6码复式单期中5={box6['mid5']:.4e}; 达50%需 "
            f"{periods_for_target(box6['mid5'], TARGET_HALF)} 期"
            f"(约{periods_for_target(box6['mid5'], TARGET_HALF) / DAYS_PER_YEAR:.1f}年,花费"
            f"{periods_for_target(box6['mid5'], TARGET_HALF) * box6['cost']:.0f}元), 达90%需 "
            f"{periods_for_target(box6['mid5'], TARGET_HIGH)} 期"
            f"(约{periods_for_target(box6['mid5'], TARGET_HIGH) / DAYS_PER_YEAR:.1f}年,花费"
            f"{periods_for_target(box6['mid5'], TARGET_HIGH) * box6['cost']:.0f}元); "
            "想较稳中一次中5要花数千元跨数年, 且赔付仅放大彩民数量不改超几何天花板。",
        },
    ]


def main():
    scenarios = scenario_a() + scenario_b() + scenario_c()
    findings = build_findings()
    summary = (
        "同样的钱, 分散到更多独立期略胜单期集中: 120元下 60期×单注(3.80%)"
        ">10期×6码(3.18%)>单期8码复式(2.08%), 因复式内 C(m,5) 注共享同一组"
        "开奖号正相关、每元中5概率反而最低。但三者都是同量级小概率, 绝对差距"
        "微弱。真正决定中5把握的是总期数: 6码复式要50%把握需约215期(2580元), "
        "90%需约713期(8556元)。'5倍选5'是纯陷阱——只放大赔付不增命中, 同10元/天"
        "不如买6码复式(一年中5概率20.98% vs 69.24%)。诚实结论: 想最大化'这辈子"
        "中一次中5'就把固定预算尽量摊薄到最多的独立期(单注或小复式), 而非砸在一期"
        "买大复式; 但中5本身是 1/1551 的超几何小概率, 任何分法都别指望回本。"
    )
    payload = {
        "meta": {
            "stage": "stage125_mid5_optimization",
            "pool": f"H({POOL_TOTAL},{POOL_DRAWN})",
            "ticket_price": TICKET_PRICE,
            "payout_xuan5": PAYOUT_TABLES["xuan5"],
            "method": "hypergeometric exact (math.comb), periods iid",
        },
        "scenarios": scenarios,
        "findings": findings,
        "summary": summary,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
