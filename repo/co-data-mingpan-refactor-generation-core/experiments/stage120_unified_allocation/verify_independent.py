"""Stage120 独立数字复算 (不 import run_allocator, 独立代码路径).

1. 解析期望: E_final = BUDGET×HORIZON×Σ w_i·ev_i — 对 results.json 全部 rules×tracks 核对
2. 独立重仿真 2 个代表 cell (不同实现/不同种子): all_in_best_ev structural / uniform_keno8_only structural
3. min_variance 权重审查: 选中资产是否全为零方差(从未中奖)资产
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B, H, NP_ = 100.0, 100, 20000
TOL_ANALYTIC = 0.03   # MC 均值 vs 解析期望相对容差
TOL_RESIM = 0.05      # 独立重仿真容差 (P(>0) 绝对差)


def load():
    assets = []
    for n in ("keno8_assets.json", "multi_assets.json"):
        assets += json.load(open(os.path.join(HERE, "assets", n), encoding="utf-8"))["assets"]
    res = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))
    return assets, res


def per_yuan(a):
    return np.array([p["net"] / a["stake_per_period"] for p in a["periods"]])


def main():
    assets, res = load()
    ids = [a["id"] for a in assets]
    r_bt = {a["id"]: per_yuan(a) for a in assets}
    ev_bt = {i: float(r_bt[i].mean()) for i in ids}
    ev_st = {a["id"]: a["ev_structural_per_yuan"] for a in assets}
    fails = []

    print("== 1. 解析期望核对 (E_final vs 10000×Σw·ev) ==")
    for rule, tracks in res["rules"].items():
        for tk, m in tracks.items():
            ev = ev_bt if tk == "backtest" else ev_st
            exp = B * H * sum(w * ev[i] for i, w in m["weights"].items())
            mc = m["E_final"]
            denom = max(abs(exp), 100.0)  # 全现金等近零基准用绝对值兜底
            rel = abs(mc - exp) / denom
            flag = "OK" if rel < TOL_ANALYTIC else "FAIL"
            if flag == "FAIL":
                fails.append(f"{rule}/{tk}: MC={mc} 解析={exp:.0f}")
            print(f"  {rule:<20}{tk:<11} MC={mc:>9} 解析={exp:>9.0f} rel={rel:.3f} {flag}")

    print("== 2. 独立重仿真 (新实现, seed 别系) ==")
    rng = np.random.default_rng(424242)
    for rule in ("all_in_best_ev", "uniform_keno8_only"):
        m = res["rules"][rule]["structural"]
        finals = np.zeros(NP_)
        for i, w in m["weights"].items():
            r = r_bt[i] + (ev_st[i] - ev_bt[i])  # structural 平移
            draw = rng.choice(r, size=(NP_, H))   # 独立采样 (E/P 对单资产cell等价)
            finals += w * B * draw.sum(axis=1)
        e2, p2 = float(finals.mean()), float((finals > 0).mean())
        de = abs(e2 - m["E_final"]) / max(abs(m["E_final"]), 100)
        dp = abs(p2 - m["P_final_gt0"])
        flag = "OK" if (de < TOL_ANALYTIC and dp < TOL_RESIM) else "FAIL"
        if flag == "FAIL":
            fails.append(f"resim {rule}: E={e2:.0f} vs {m['E_final']}, P={p2:.3f} vs {m['P_final_gt0']}")
        print(f"  {rule:<22} E={e2:>9.0f} (报告 {m['E_final']})  P(>0)={p2:.4f} (报告 {m['P_final_gt0']}) {flag}")

    print("== 3. min_variance 权重审查 ==")
    mv = res["rules"]["min_variance"]["structural"]["weights"]
    for i, w in mv.items():
        v = float(r_bt[i].var(ddof=1))
        never_won = bool((r_bt[i] == -1.0).all())
        print(f"  {i:<18} w={w} var={v:.6f} 从未中奖={never_won}")
        if v > 1e-9:
            fails.append(f"min_variance 选了非零方差资产 {i} (var={v:.4g})")

    print("== 结论 ==")
    print("FAILS:", fails if fails else "无 — 全部通过")
    json.dump({"fails": fails, "passed": not fails},
              open(os.path.join(HERE, "_independent_verify.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
