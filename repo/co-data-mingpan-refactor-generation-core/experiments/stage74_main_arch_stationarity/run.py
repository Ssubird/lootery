"""Stage74: 主架构 stage39 GBM 链 240 期 walk-forward OOS 自查.

数据源: reports/experiments/v83_stage39_topk30_20260521/stage39_verifier_rows.json
  - 240 期 walk-forward OOS (warmup=60)
  - 11 policies x 240 = 2640 rows, 每行有 hits + net_profit
  - 与 Stage66 (公众号短窗持续性) / Stage70 (公众号杀号) 使用同等强度统计框架

三类测试 (对每个 policy 都跑):
  A. Hit-rate stationarity   : 240 期切 4 段 x 60, 段间 mean hits 是否平稳 (KS + one-way ANOVA)
  B. vs 5/80 random ticket   : H(80,20,5) E=1.25, σ≈0.91. 主架构 policy 是否显著优于 random?
  C. 短窗 best-policy 持续性 : last-30/60 最优 policy 在下 30/60 是否继续最优 (复刻 Stage66)

输出: reports/stage74_main_arch_stationarity/summary.json + final_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]

import numpy as np
from scipy import stats

VERIFIER_ROWS = ROOT / "reports/experiments/v83_stage39_topk30_20260521/stage39_verifier_rows.json"

# 5 选 1 票, H(80, 20, 5) baseline
TICKET_SIZE = 5
KENO_DRAW_SIZE = 20
TOTAL_NUMBERS = 80
BASELINE_HITS_E = TICKET_SIZE * KENO_DRAW_SIZE / TOTAL_NUMBERS  # = 1.25
BASELINE_HITS_VAR = (
    TICKET_SIZE
    * KENO_DRAW_SIZE
    / TOTAL_NUMBERS
    * (TOTAL_NUMBERS - KENO_DRAW_SIZE)
    / TOTAL_NUMBERS
    * (TOTAL_NUMBERS - TICKET_SIZE)
    / (TOTAL_NUMBERS - 1)
)
BASELINE_HITS_SD = float(np.sqrt(BASELINE_HITS_VAR))  # ≈ 0.91


def load_rows() -> list[dict]:
    rows = json.load(open(VERIFIER_ROWS, encoding="utf-8"))
    return rows


def build_policy_hits(rows: list[dict]) -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    """返回 policies, periods (sorted), {policy: hits array shape (n_periods,)}.

    Periods 排序按字符串字典序即时间序 (YYYYDDD 格式)。
    """
    policies = sorted(set(r["policy"] for r in rows))
    periods = sorted(set(r["period"] for r in rows))
    n = len(periods)
    period_idx = {p: i for i, p in enumerate(periods)}
    out: dict[str, np.ndarray] = {pol: np.full(n, -1, dtype=int) for pol in policies}
    for r in rows:
        out[r["policy"]][period_idx[r["period"]]] = int(r["hits"])
    # 确认无缺
    for pol, arr in out.items():
        if (arr < 0).any():
            missing = (arr < 0).sum()
            print(f"  [WARN] policy={pol} missing {missing} periods")
    return policies, periods, out


def hit_rate_stationarity(arr: np.ndarray, n_segments: int = 4) -> dict:
    """按时间分 N 段, 段间 mean hits 是否一致.

    用 one-way ANOVA + Kruskal-Wallis (rank-based, 不需要正态).
    """
    n = len(arr)
    seg_len = n // n_segments
    segments = [arr[i * seg_len : (i + 1) * seg_len] for i in range(n_segments)]
    seg_means = [float(s.mean()) for s in segments]
    seg_stds = [float(s.std()) for s in segments]
    f_stat, p_anova = stats.f_oneway(*segments)
    h_stat, p_kw = stats.kruskal(*segments)
    return {
        "n_segments": n_segments,
        "segment_size": seg_len,
        "segment_means": seg_means,
        "segment_stds": seg_stds,
        "max_diff_between_segments": float(max(seg_means) - min(seg_means)),
        "anova_F": float(f_stat),
        "anova_p": float(p_anova),
        "kruskal_H": float(h_stat),
        "kruskal_p": float(p_kw),
        "stationary": bool(p_anova > 0.05 and p_kw > 0.05),
    }


def vs_random_ticket(arr: np.ndarray, rng: np.random.Generator, bootstrap_n: int = 2000) -> dict:
    """policy vs H(80,20,5) random ticket baseline 的 paired bootstrap.

    Random ticket per period: 抽 5/80, 算 |ticket ∩ actual_20|.
    但我们没有 actual_numbers 这里, 用 H(80,20,5) iid sampling 近似 (理论分布精确).
    """
    n = len(arr)
    # Sample random ticket hits via hypergeometric distribution
    random_hits = rng.hypergeometric(20, 60, 5, size=n)
    diff = arr - random_hits
    mean_hits = float(arr.mean())
    mean_random = float(random_hits.mean())
    se = BASELINE_HITS_SD / np.sqrt(n)
    z_theoretical = (mean_hits - BASELINE_HITS_E) / se
    # Paired bootstrap one-sided: H1 = policy > random
    boot_means = np.empty(bootstrap_n, dtype=np.float64)
    for b in range(bootstrap_n):
        sample = rng.integers(0, n, n)
        boot_means[b] = diff[sample].mean()
    p_not_better = float((boot_means <= 0).mean())
    return {
        "n_periods": n,
        "mean_hits_policy": mean_hits,
        "mean_hits_random_paired": mean_random,
        "theory_E": BASELINE_HITS_E,
        "theory_sigma": BASELINE_HITS_SD,
        "z_vs_theory": float(z_theoretical),
        "observed_mean_diff": float(diff.mean()),
        "p_method_not_better_than_random": p_not_better,
        "hit_ge_3_rate": float((arr >= 3).mean()),
        "hit_ge_4_rate": float((arr >= 4).mean()),
        "hit_ge_5_rate": float((arr >= 5).mean()),
    }


def short_window_persistence(
    policy_hits: dict[str, np.ndarray],
    lookback: int,
    lock_k: int,
    rng: np.random.Generator,
    bootstrap_n: int = 2000,
) -> dict:
    """复刻 Stage66 思路: 在前 lookback 期选 mean_hits 最高的 policy,
    锁定到下 lock_k 期, 看是否继续最高.

    H0: random policy selection (从 11 policy 中随机抽 1).
    """
    policies = list(policy_hits.keys())
    n = len(next(iter(policy_hits.values())))
    rolling_hits: list[float] = []
    random_hits: list[float] = []
    fixed_best_hits: list[float] = []  # 用整 240 期最优 policy 锁定
    overall_means = {pol: float(arr.mean()) for pol, arr in policy_hits.items()}
    fixed_best = max(overall_means, key=overall_means.get)
    fixed_best_arr = policy_hits[fixed_best]

    idx = lookback
    while idx + lock_k <= n:
        # 用 idx-lookback..idx 选 best
        scores = {pol: arr[idx - lookback : idx].mean() for pol, arr in policy_hits.items()}
        best = max(scores, key=scores.get)
        # 在 idx..idx+lock_k 评估
        for j in range(idx, idx + lock_k):
            rolling_hits.append(float(policy_hits[best][j]))
            rand_pol = rng.choice(policies)
            random_hits.append(float(policy_hits[rand_pol][j]))
            fixed_best_hits.append(float(fixed_best_arr[j]))
        idx += lock_k

    rolling = np.array(rolling_hits)
    rand = np.array(random_hits)
    fixed = np.array(fixed_best_hits)
    n_eval = len(rolling)

    # paired bootstrap: rolling vs random
    diff_r = rolling - rand
    boot_r = np.empty(bootstrap_n, dtype=np.float64)
    for b in range(bootstrap_n):
        sample = rng.integers(0, n_eval, n_eval)
        boot_r[b] = diff_r[sample].mean()
    p_vs_random = float((boot_r <= 0).mean())
    # paired bootstrap: rolling vs fixed (整窗最优 policy)
    diff_f = rolling - fixed
    boot_f = np.empty(bootstrap_n, dtype=np.float64)
    for b in range(bootstrap_n):
        sample = rng.integers(0, n_eval, n_eval)
        boot_f[b] = diff_f[sample].mean()
    p_vs_fixed = float((boot_f <= 0).mean())

    return {
        "lookback": lookback,
        "lock_k": lock_k,
        "n_eval_periods": n_eval,
        "rolling_select_best_mean_hits": float(rolling.mean()),
        "random_policy_mean_hits": float(rand.mean()),
        "fixed_best_policy_overall_mean_hits": float(fixed.mean()),
        "fixed_best_policy_name": fixed_best,
        "diff_rolling_vs_random": float(diff_r.mean()),
        "p_rolling_not_better_than_random": p_vs_random,
        "diff_rolling_vs_fixed_best": float(diff_f.mean()),
        "p_rolling_not_better_than_fixed_best": p_vs_fixed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--output", default="reports/stage74_main_arch_stationarity")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    print(f"[stage74] loading {VERIFIER_ROWS.name}")
    rows = load_rows()
    policies, periods, policy_hits = build_policy_hits(rows)
    n = len(periods)
    print(f"[stage74] n_periods={n}, n_policies={len(policies)}, range={periods[0]}~{periods[-1]}")
    print(f"[stage74] random baseline H(80,20,5): E={BASELINE_HITS_E:.3f}, σ={BASELINE_HITS_SD:.3f}")

    # ============== A. Hit-rate stationarity per policy ==============
    print(f"\n=== A. Stationarity (240 期切 4 段 x 60) ===")
    stationarity = {}
    for pol in policies:
        s = hit_rate_stationarity(policy_hits[pol], n_segments=4)
        stationarity[pol] = s
        verdict = "✓ stationary" if s["stationary"] else "✗ NOT stationary"
        print(
            f"  {pol:<22} seg_means={[f'{m:.2f}' for m in s['segment_means']]}  "
            f"max_diff={s['max_diff_between_segments']:.2f}  "
            f"ANOVA p={s['anova_p']:.3f}  Kruskal p={s['kruskal_p']:.3f}  {verdict}"
        )

    # ============== B. Each policy vs H(80,20,5) random ticket ==============
    print(f"\n=== B. Each policy vs H(80,20,5) random ticket (paired bootstrap) ===")
    vs_random = {}
    for pol in policies:
        r = vs_random_ticket(policy_hits[pol], rng, args.bootstrap_n)
        vs_random[pol] = r
        verdict = (
            "🟢 显著优于 random"
            if r["p_method_not_better_than_random"] < 0.05
            else ("🟡 边缘" if r["p_method_not_better_than_random"] < 0.20 else "⚪ 无 edge")
        )
        print(
            f"  {pol:<22} mean_hits={r['mean_hits_policy']:.3f}  "
            f"z={r['z_vs_theory']:+.2f}σ  diff={r['observed_mean_diff']:+.3f}  "
            f"p={r['p_method_not_better_than_random']:.3f}  hit≥4={r['hit_ge_4_rate']:.1%}  {verdict}"
        )

    # Bonferroni for B
    bonferroni = 0.05 / len(policies)
    print(f"\n  Bonferroni threshold (n={len(policies)} policies): {bonferroni:.4f}")
    significant = [
        pol for pol, r in vs_random.items() if r["p_method_not_better_than_random"] < bonferroni
    ]
    print(f"  Significant after Bonferroni: {significant if significant else 'none'}")

    # ============== C. 短窗 best-policy 持续性 ==============
    print(f"\n=== C. 短窗 best-policy 持续性 (lookback × lock_k 网格) ===")
    persistence = {}
    grid = [(30, 30), (60, 30), (60, 60), (120, 30), (120, 60)]
    for lb, lk in grid:
        key = f"lb{lb}_lock{lk}"
        try:
            p = short_window_persistence(policy_hits, lb, lk, rng, args.bootstrap_n)
            persistence[key] = p
            verdict_r = "🟢" if p["p_rolling_not_better_than_random"] < 0.05 else "⚪"
            verdict_f = "🟢" if p["p_rolling_not_better_than_fixed_best"] < 0.05 else "⚪"
            print(
                f"  {key:<14} n_eval={p['n_eval_periods']:>3}  "
                f"rolling={p['rolling_select_best_mean_hits']:.3f}  "
                f"rand={p['random_policy_mean_hits']:.3f}  "
                f"fixed_best({p['fixed_best_policy_name']})={p['fixed_best_policy_overall_mean_hits']:.3f}  "
                f"p_vs_rand={p['p_rolling_not_better_than_random']:.3f}{verdict_r}  "
                f"p_vs_fixed={p['p_rolling_not_better_than_fixed_best']:.3f}{verdict_f}"
            )
        except Exception as e:
            print(f"  [WARN] {key} failed: {e}")
            persistence[key] = {"error": str(e)}

    # ============== output ==============
    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "stage74_main_arch_stationarity",
        "data_source": str(VERIFIER_ROWS.relative_to(ROOT)),
        "n_periods": n,
        "n_policies": len(policies),
        "period_range": [periods[0], periods[-1]],
        "policies": policies,
        "random_baseline_h_80_20_5": {"E": BASELINE_HITS_E, "sigma": BASELINE_HITS_SD},
        "stationarity_per_policy": stationarity,
        "vs_random_per_policy": vs_random,
        "bonferroni_threshold": bonferroni,
        "significant_policies_after_bonferroni": significant,
        "short_window_persistence": persistence,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
