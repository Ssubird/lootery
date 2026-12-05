"""汇总 8 个彩种的 steel-man 号码层可预测性检验,做 Bonferroni 多重比较校正。

读取三处真实结果(无 mock、缺失即如实标注 MISSING,不静默 fallback):
  - steelman_setlottery_probe/results.json   : ssq / dlt / 7lc / sh15x5(per-number 二分类 pooled AUC)
  - steelman_3d_probe/results.json           : fc3d / pl3(逐位多分类 pooled macro-AUC)
  - steelman_missing_lotteries/pl5_results.json : pl5

判定口径:permutation_p = 真实 AUC ≥ 打乱标签 AUC 的比例。
  p 大 → 真实 AUC 落在置换分布内部 → 号码层零信号(不可预测)。
Bonferroni: 这是一个"号码层有无 ML 可提取信号"的假设族,N = 实际跑出的彩种数,
  α_corrected = 0.05 / N。只有 permutation_p < α_corrected 才算显著。
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")

SET_PATH = os.path.join(EXP, "steelman_setlottery_probe", "results.json")
DIGIT_PATH = os.path.join(EXP, "steelman_3d_probe", "results.json")
PL5_PATH = os.path.join(EXP, "steelman_missing_lotteries", "pl5_results.json")
PL3_DEEPDIVE_PATH = os.path.join(EXP, "steelman_3d_probe", "pl3_deepdive_results.json")

ALPHA = 0.05

# 展示顺序与中文名
ORDER = [
    ("ssq", "双色球红区", "set", SET_PATH, "pooled_oos_auc"),
    ("dlt", "大乐透前区", "set", SET_PATH, "pooled_oos_auc"),
    ("7lc", "七乐彩基本号", "set", SET_PATH, "pooled_oos_auc"),
    ("sh15x5", "上海15选5", "set", SET_PATH, "pooled_oos_auc"),
    ("fc3d", "福彩3D", "digit", DIGIT_PATH, "pooled_macro_auc"),
    ("pl3", "排列三", "digit", DIGIT_PATH, "pooled_macro_auc"),
    ("pl5", "排列五", "digit", PL5_PATH, "pooled_macro_auc"),
]


def _load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect() -> list[dict]:
    caches = {SET_PATH: _load(SET_PATH), DIGIT_PATH: _load(DIGIT_PATH), PL5_PATH: _load(PL5_PATH)}
    rows = []
    for key, name, kind, path, auc_field in ORDER:
        blob = caches[path].get(key)
        if not blob:
            rows.append({"key": key, "name": name, "kind": kind, "status": "MISSING"})
            continue
        perm = blob.get("permutation", {})
        rows.append({
            "key": key, "name": name, "kind": kind, "status": "done",
            "n_rows": blob.get("n_rows"), "n_test": blob.get("n_test"),
            "auc": blob.get(auc_field),
            "perm_auc_mean": perm.get("permutation_auc_mean"),
            "perm_p": perm.get("permutation_p"),
            "n_perm": perm.get("n_permutations"),
        })
    return rows


def classify(row: dict, alpha_corr: float | None) -> str:
    """裁决, 带置换分辨率守门: perm 次数不足以解析 alpha_corr 时绝不判'信号'。

    一个 perm_p=0 若来自 30 次置换, 其真实分辨率下限是 1/30≈0.033, 根本无法
    跨过 Bonferroni 阈值(如 0.0071) —— 此时只能判'未决', 必须靠深挖复核。
    """
    p, n_perm = row.get("perm_p"), row.get("n_perm")
    if p is None or alpha_corr is None:
        return "—"
    if p >= alpha_corr:
        return "零信号(不可预测)"
    resolution = 1.0 / n_perm if n_perm else 1.0
    if resolution <= alpha_corr:
        return "★信号(过Bonferroni)"
    return "未决(置换分辨率不足→见深挖)"


def pl3_deepdive_verdict() -> dict | None:
    """读取 pl3 深挖(若已落盘): 给出 pos3 多重比较 + split-half 权威裁决。"""
    blob = _load(PL3_DEEPDIVE_PATH)
    if not blob:
        return None
    mc = blob.get("multiple_comparison", {})
    keep = ("pos3_full_z", "pos3_full_param_p", "passes_global_15tests",
            "split_half_stable", "split_half_h1_auc", "split_half_h2_auc",
            "best_of_15_fwer_adjusted_p")
    dd = {k: mc.get(k) for k in keep}
    dd["n_perm"] = blob.get("n_perm")
    return dd


def print_deepdive(dd: dict) -> None:
    print(f"\n[pl3 深挖权威裁决] pos3(最强位), N_perm={dd['n_perm']}:")
    print(f"  z={dd['pos3_full_z']}  参数p={dd['pos3_full_param_p']}  "
          f"过全盘15检验Bonferroni={dd['passes_global_15tests']}")
    print(f"  split-half: h1={dd['split_half_h1_auc']} h2={dd['split_half_h2_auc']} "
          f"两半都显著={dd['split_half_stable']}")
    print(f"  best-of-15 FWER 校正 p={dd['best_of_15_fwer_adjusted_p']}")


def _conclude(n_sig: int, n_unresolved: int, dd: dict | None) -> str:
    if dd is not None:
        passed = bool(dd.get("passes_global_15tests") and dd.get("split_half_stable"))
        # 2026-06-11 终审: probe 内显著 ≠ 真信号。对抗裁决面板 (2:1) 判 PARK_SHADOW_FORWARD —
        # 战役级多重比较未决 + pl5 假复制 + 直接统计零结构, 详见
        # reports/experiments/steelman_pl3_pos3_adjudication_20260611/
        tag = ("probe内显著(z=3.08 vs 56全管线null), 终审 PARK_SHADOW_FORWARD: "
               "预注册 forward 500 期定生死, 即便为真直选抽水下不可盈利"
               if passed else "假象(多重比较/分辨率, 旗标作废)")
        return f"pl3 pos3 深挖裁决: {tag}; 其余彩种号码层零信号"
    if n_sig == 0 and n_unresolved == 0:
        return "全部彩种号码层零信号(无一过 Bonferroni)"
    return f"{n_sig} 过Bonferroni / {n_unresolved} 未决(置换不足), 需深挖复核"


def main() -> None:
    rows = collect()
    done = [r for r in rows if r["status"] == "done"]
    n_done = len(done)
    alpha_corr = ALPHA / n_done if n_done else None

    print("=" * 92)
    print("8 彩种 steel-man 号码层 ML 可预测性检验 —— 汇总 + Bonferroni 校正")
    print("=" * 92)
    print(f"已落盘彩种数 N = {n_done};Bonferroni α = 0.05/{n_done} = "
          f"{alpha_corr:.5f}" if n_done else "无结果")
    print("-" * 92)
    print(f"{'彩种':<14}{'类型':<7}{'期数':>7}{'测试窗':>7}{'OOS AUC':>10}"
          f"{'置换AUC均值':>12}{'置换p':>9}  裁决")
    print("-" * 92)
    for r in rows:
        if r["status"] == "MISSING":
            print(f"{r['name']:<14}{r['kind']:<7}{'—':>7}{'—':>7}{'PENDING/MISSING':>10}")
            continue
        verdict = classify(r, alpha_corr)
        print(f"{r['name']:<14}{r['kind']:<7}{r['n_rows']:>7}{r['n_test']:>7}"
              f"{r['auc']:>10.4f}{r['perm_auc_mean']:>12.4f}{r['perm_p']:>9.4f}  {verdict}")
    print("-" * 92)

    n_sig = sum(1 for r in done if classify(r, alpha_corr) == "★信号(过Bonferroni)")
    n_unresolved = sum(1 for r in done if classify(r, alpha_corr).startswith("未决"))
    print(f"\n过 Bonferroni 的彩种数: {n_sig}/{n_done}  未决(置换不足): {n_unresolved}/{n_done}")
    print("\n参照: 快乐8(keno8)号码层同样 iid(项目 27 项 OOS 检验 p>0.05);它唯一被验证的")
    print("edge 是 Stage74 '挑票相对排序'(z+9σ),不预测号码,且 Stage75 证明不盈利、不可移植。")

    dd = pl3_deepdive_verdict()
    if dd:
        print_deepdive(dd)

    out = {
        "alpha": ALPHA, "n_done": n_done, "alpha_corrected": alpha_corr,
        "n_significant": n_sig, "n_unresolved": n_unresolved,
        "pl3_deepdive": dd, "rows": rows,
        "conclusion": _conclude(n_sig, n_unresolved, dd),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aggregate_verdict.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
