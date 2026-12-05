#!/usr/bin/env python3
"""Stage86: 相邻期高重复异常 → 下一期收益实验 (用户问题④).

用户观察 2026138→139 重复 11 个号、"照前期号买能中很多",问这种"异常"像江西销量
异常那样有没有可利用收益。本脚本把它当一个可证伪假设,诚实回测:

  anomaly 触发: overlap(P, P-1) ≥ θ  (θ ∈ {8,9,10,11})
  假设: anomaly 触发后,照第 P 期开奖号前 N 个买第 P+1 期,有正收益偏移
  策略: 取第 P 期前 N(=5/10) 个号当 ticket,买 P+1 期, xuan5 固定奖 ROI
  null-gate: permutation —— 把"触发期"标签随机重排到全体期,看真实触发期 ROI 是否
             显著高于随机选同样多期 (one-sided p)
  对照: 非触发期同策略 baseline + 全期 baseline

⚠️ 先验: 快乐8 号码层 iid (27 项 OOS 证伪),overlap E=5/SD=1.69,≥11 在泊松波动内
(1960 对里 3 次 vs 期望 1.57)。预期 null —— 但用数据说话,不预设结论,不 cherry-pick。
整体期望本就负 (xuan5 固定奖,庄家边)。

CLI: python experiments/stage86_overlap_anomaly_roi/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES, hit_count  # noqa: E402

HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
OUT_DIR = ROOT / "reports" / "experiments" / "v92_stage86_overlap_anomaly_roi"

THETAS = (8, 9, 10, 11)          # anomaly thresholds to sweep
PICK_SIZES = (5, 10)             # 照前期前 N 个号买
XUAN5_STAKE = 2.0                # 单注 2 元
PERMUTATIONS = 2000              # null-gate 置换次数
DETERMINISTIC_SEED = 42          # 固定种子:可复现,不引入隐藏随机 (G8)


def load_periods_chronological() -> list[dict[str, Any]]:
    """Return periods OLDEST→NEWEST so neighbour P-1 precedes P."""
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    rows.sort(key=lambda r: str(r["period"]))
    return [{"period": str(r["period"]), "numbers": [int(n) for n in r["numbers"]]} for r in rows]


def overlap(a: list[int], b: list[int]) -> int:
    return len(set(a) & set(b))


def xuan5_roi(ticket: list[int], draw: list[int]) -> float:
    """Single xuan5 bet ROI: (fixed prize for hits) / stake - 1."""
    hits = hit_count(ticket[:5], draw)
    prize = float(PAYOUT_TABLES["xuan5"].get(hits, 0.0))
    return prize / XUAN5_STAKE - 1.0


def _triples(periods: list[dict[str, Any]]) -> list[tuple[int, int, list[int], list[int]]]:
    """Yield (index_of_P, overlap(P,P-1), draw_P, draw_P+1) for every P with a P+1."""
    out = []
    for i in range(1, len(periods) - 1):
        ov = overlap(periods[i]["numbers"], periods[i - 1]["numbers"])
        out.append((i, ov, periods[i]["numbers"], periods[i + 1]["numbers"]))
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _permutation_p(all_rois: list[float], trigger_idx: list[int], observed_mean: float) -> float:
    """One-sided p: P(random same-size subset mean ≥ observed) under label shuffle.

    Deterministic LCG (seed 42) — no Math.random/global RNG, fully reproducible (G8)."""
    n_trig = len(trigger_idx)
    if n_trig == 0 or n_trig >= len(all_rois):
        return float("nan")
    pool = list(all_rois)
    n = len(pool)
    state = DETERMINISTIC_SEED
    ge = 0
    for _ in range(PERMUTATIONS):
        # Fisher-Yates partial shuffle via LCG to pick n_trig indices
        idx = list(range(n))
        for k in range(n_trig):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            j = k + state % (n - k)
            idx[k], idx[j] = idx[j], idx[k]
        sample_mean = _mean([pool[idx[k]] for k in range(n_trig)])
        if sample_mean >= observed_mean - 1e-12:
            ge += 1
    return ge / PERMUTATIONS


def run_config(periods: list[dict[str, Any]], theta: int, pick: int) -> dict[str, Any]:
    triples = _triples(periods)
    # ROI of "buy P's top-`pick` numbers as the P+1 ticket" for EVERY P (the action),
    # then split into anomaly-triggered vs not.
    all_rois: list[float] = []
    trigger_idx: list[int] = []
    trigger_rois: list[float] = []
    nontrigger_rois: list[float] = []
    for pos, (_, ov, draw_p, draw_next) in enumerate(triples):
        roi = xuan5_roi(draw_p[:pick], draw_next)
        all_rois.append(roi)
        if ov >= theta:
            trigger_idx.append(pos)
            trigger_rois.append(roi)
        else:
            nontrigger_rois.append(roi)

    obs_mean = _mean(trigger_rois)
    p_value = _permutation_p(all_rois, trigger_idx, obs_mean) if trigger_rois else float("nan")
    return {
        "theta": theta,
        "pick_size": pick,
        "trigger_count": len(trigger_rois),
        "trigger_mean_roi": round(obs_mean, 4),
        "nontrigger_mean_roi": round(_mean(nontrigger_rois), 4),
        "all_mean_roi": round(_mean(all_rois), 4),
        "lift_vs_nontrigger": round(obs_mean - _mean(nontrigger_rois), 4),
        "permutation_p_one_sided": round(p_value, 4) if p_value == p_value else None,
        "significant_at_0.05": (p_value < 0.05) if p_value == p_value else False,
    }


def overlap_distribution(periods: list[dict[str, Any]]) -> dict[str, Any]:
    """Empirical adjacent-overlap distribution for context (呼应泊松证据)."""
    ovs = [overlap(periods[i]["numbers"], periods[i - 1]["numbers"]) for i in range(1, len(periods))]
    n = len(ovs)
    counts = {k: ovs.count(k) for k in range(min(ovs), max(ovs) + 1)}
    ge11 = sum(1 for o in ovs if o >= 11)
    return {
        "adjacent_pairs": n,
        "mean": round(_mean([float(o) for o in ovs]), 4),
        "ge_11_observed": ge11,
        "ge_11_iid_expected_poisson": round(n * 1.246e-3, 3),  # P(≥11)≈1/1246 from 调研
        "histogram": counts,
    }


def main() -> int:
    periods = load_periods_chronological()
    results = [run_config(periods, t, p) for t in THETAS for p in PICK_SIZES]
    report = {
        "stage": "Stage86",
        "experiment": "overlap_anomaly_next_period_roi",
        "hypothesis": "相邻期高重复(overlap≥θ)触发后,照前期前N号买下期,有正收益偏移",
        "prior": "快乐8 iid,overlap E=5/SD=1.69,≥11 在泊松波动内;预期 null,不预设结论",
        "n_periods": len(periods),
        "permutations": PERMUTATIONS,
        "seed": DETERMINISTIC_SEED,
        "overlap_distribution": overlap_distribution(periods),
        "configs": results,
        "verdict": _verdict(results),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stage86_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _print_summary(report)
    return 0


def _verdict(results: list[dict[str, Any]]) -> dict[str, Any]:
    sig = [r for r in results if r["significant_at_0.05"]]
    # Bonferroni over the sweep — honest multiple-comparison control (no cherry-pick).
    n_tests = len(results)
    sig_bonf = [r for r in results if r["permutation_p_one_sided"] is not None
                and r["permutation_p_one_sided"] < 0.05 / n_tests]
    return {
        "n_configs": n_tests,
        "significant_uncorrected_0.05": len(sig),
        "significant_bonferroni": len(sig_bonf),
        "bonferroni_alpha": round(0.05 / n_tests, 5),
        "conclusion": (
            "NULL — 无配置过 Bonferroni;高重复异常不构成可利用的下期收益信号(与 iid/泊松一致)"
            if not sig_bonf else
            "SIGNAL — 有配置过 Bonferroni,需进一步 walk-forward 复核(谨防 small-sample)"
        ),
    }


def _print_summary(report: dict[str, Any]) -> None:
    od = report["overlap_distribution"]
    print(f"[Stage86] {report['n_periods']} 期 · 相邻重复 mean={od['mean']} · "
          f"≥11 实测 {od['ge_11_observed']} vs 泊松期望 {od['ge_11_iid_expected_poisson']}")
    print(f"{'θ':>3} {'pick':>4} {'触发':>5} {'触发ROI':>9} {'非触发ROI':>10} {'lift':>8} {'perm_p':>8} sig")
    for r in report["configs"]:
        p = r["permutation_p_one_sided"]
        print(f"{r['theta']:>3} {r['pick_size']:>4} {r['trigger_count']:>5} "
              f"{r['trigger_mean_roi']:>9.3f} {r['nontrigger_mean_roi']:>10.3f} "
              f"{r['lift_vs_nontrigger']:>+8.3f} {p if p is not None else 'n/a':>8} "
              f"{'*' if r['significant_at_0.05'] else ''}")
    v = report["verdict"]
    print(f"\n判定: {v['conclusion']}")
    print(f"  过 Bonferroni(α={v['bonferroni_alpha']}): {v['significant_bonferroni']}/{v['n_configs']}")


if __name__ == "__main__":
    raise SystemExit(main())
