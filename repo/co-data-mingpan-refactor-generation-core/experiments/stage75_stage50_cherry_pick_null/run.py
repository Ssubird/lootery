"""Stage75: stage50 buy strategy max-of-N cherry-pick null 评估.

问题: stage50 用 60 期 archive rolling 把 102+ 个 (source × play × mode × multiplier) 配置按 ROI
排序选 top-20. 由于 multiple-testing, "看起来最优"的配置 ROI 可能仅仅是噪声.

H0 (Gumbel max-of-N): 如果 N 个配置 ROI 都是 iid 噪声 (mean=0, sigma=observed_sd),
则 max-of-N 期望 ≈ μ + σ × √(2 ln N), 95% percentile ≈ μ + σ × (√(2 ln N) + 1.6448 / √(2 ln N)).

如果 actual_top1_ROI ≤ H0_95th_pctl → 无法排除 cherry-picking false positive.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

STAGE50_REPORT_PATHS = [
    "reports/archive/2026134/stage50_report.json",
    "reports/archive/2026135/stage50_report.json",
    "reports/archive/2026136/stage50_report.json",
    "reports/archive/2026137/stage50_report.json",
    "reports/experiments/v79_buy_strategy_sweep_20260521/stage50_report.json",
    "reports/experiments/v85_adaptive_test/stage50_report.json",
]

STAGE57_REPORT_PATHS = [
    "reports/archive/2026134/stage57_report.json",
    "reports/archive/2026135/stage57_report.json",
    "reports/archive/2026136/stage57_report.json",
    "reports/archive/2026137/stage57_report.json",
    "reports/stage57_wheeling/stage57_report.json",
]


def analyze_max_of_n(rois: np.ndarray, label: str) -> dict:
    """Gumbel max-of-N analysis on observed ROIs."""
    n = len(rois)
    mu = float(rois.mean())
    sigma = float(rois.std())
    median = float(np.median(rois))
    actual_max = float(rois.max())
    actual_min = float(rois.min())
    if n < 2 or sigma == 0:
        return {
            "label": label,
            "n_configs": n,
            "mean": mu,
            "std": sigma,
            "actual_max": actual_max,
            "h0_max_E": None,
            "h0_max_95th": None,
            "actual_max_beats_h0_95th": None,
        }
    # Gumbel approximation for max of N iid normal
    sq = np.sqrt(2 * np.log(n))
    h0_max_E = mu + sigma * sq
    h0_max_95 = mu + sigma * (sq + 1.6448 / sq)
    # Monte Carlo refinement (since real data may not be normal)
    rng = np.random.default_rng(42)
    # Resample ROI distribution with replacement under H0 (assumes shuffling configs ranking)
    mc_iters = 5000
    mc_maxes = np.empty(mc_iters)
    for i in range(mc_iters):
        # H0: ROIs are exchangeable -- 没有"真信号配置", 排名随机
        # 抽 N 个 from same distribution → max
        sampled = rng.choice(rois, size=n, replace=True)
        mc_maxes[i] = sampled.max()
    h0_max_mc_95 = float(np.percentile(mc_maxes, 95))
    h0_max_mc_E = float(mc_maxes.mean())
    # p-value: under H0 with replacement, fraction of MC maxes >= actual_max
    p_value = float((mc_maxes >= actual_max).mean())

    return {
        "label": label,
        "n_configs": n,
        "roi_distribution": {
            "mean": mu,
            "std": sigma,
            "median": median,
            "min": actual_min,
            "max": actual_max,
            "percent_profitable": float((rois > 0).mean()),
        },
        "h0_gumbel_max_E": float(h0_max_E),
        "h0_gumbel_max_95th": float(h0_max_95),
        "h0_montecarlo_max_E": h0_max_mc_E,
        "h0_montecarlo_max_95th": h0_max_mc_95,
        "actual_max": actual_max,
        "actual_max_beats_gumbel_95th": bool(actual_max > h0_max_95),
        "actual_max_beats_mc_95th": bool(actual_max > h0_max_mc_95),
        "p_value_under_h0": p_value,
    }


def collect_stage50(paths: list[str]) -> list[dict]:
    results = []
    for p in paths:
        fp = ROOT / p
        if not fp.exists():
            continue
        d = json.load(open(fp, encoding="utf-8"))
        configs = d.get("historical_configs", []) or []
        if not configs:
            continue
        rois = np.array([c["roi"] for c in configs])
        period_count = configs[0].get("period_count")
        top1 = max(configs, key=lambda c: c["roi"])
        analysis = analyze_max_of_n(rois, p)
        analysis["period_count"] = period_count
        analysis["top1_config"] = {
            k: top1.get(k) for k in ["source", "play", "mode", "multiplier", "roi"]
        }
        results.append(analysis)
    return results


def collect_stage57(paths: list[str]) -> list[dict]:
    results = []
    for p in paths:
        fp = ROOT / p
        if not fp.exists():
            continue
        d = json.load(open(fp, encoding="utf-8"))
        # stage57 schema: configs list with roi field
        configs = d.get("configs") or d.get("historical_configs") or []
        if not configs:
            # try alternate keys
            for k in d.keys():
                if isinstance(d[k], list) and d[k] and isinstance(d[k][0], dict) and "roi" in d[k][0]:
                    configs = d[k]
                    print(f"  [{p}] found configs under key '{k}'")
                    break
        if not configs:
            print(f"  [{p}] no configs found, keys={list(d.keys())[:10]}")
            continue
        rois = np.array([c.get("roi", c.get("roi_overall", 0)) for c in configs])
        top1 = max(configs, key=lambda c: c.get("roi", c.get("roi_overall", 0)))
        analysis = analyze_max_of_n(rois, p)
        analysis["top1_config"] = {
            k: top1.get(k) for k in ["play", "mode", "label", "pool_size", "roi", "roi_overall"]
            if k in top1
        }
        results.append(analysis)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/stage75_stage50_57_cherry_pick_null")
    args = parser.parse_args()

    print("=" * 70)
    print("Stage50 max-of-N cherry-pick null evaluation")
    print("=" * 70)
    s50 = collect_stage50(STAGE50_REPORT_PATHS)
    for r in s50:
        print(f"\n--- {r['label']}")
        print(f"  n_configs={r['n_configs']}, period_count={r.get('period_count')}")
        d = r["roi_distribution"]
        print(f"  ROI dist: mean={d['mean']:+.4f} std={d['std']:.4f} median={d['median']:+.4f} "
              f"min={d['min']:+.4f} max={d['max']:+.4f} %profitable={d['percent_profitable']:.1%}")
        print(f"  H0 Gumbel  max-of-N: E={r['h0_gumbel_max_E']:+.4f} 95th={r['h0_gumbel_max_95th']:+.4f}")
        print(f"  H0 MonteCarlo (n=5000): E={r['h0_montecarlo_max_E']:+.4f} 95th={r['h0_montecarlo_max_95th']:+.4f}")
        print(f"  Actual max ROI = {r['actual_max']:+.4f}  --> p_value_under_h0={r['p_value_under_h0']:.3f}")
        t = r["top1_config"]
        print(f"  Top-1: {t.get('source')}/{t.get('play')}/{t.get('mode')}/x{t.get('multiplier')} ROI={t.get('roi'):+.4f}")
        verdict = (
            "FALSE POSITIVE RISK" if not r["actual_max_beats_mc_95th"]
            else "real edge (passes MC 95th)"
        )
        print(f"  Verdict: {verdict}")

    print("\n" + "=" * 70)
    print("Stage57 wheeling configs max-of-N cherry-pick null")
    print("=" * 70)
    s57 = collect_stage57(STAGE57_REPORT_PATHS)
    for r in s57:
        print(f"\n--- {r['label']}")
        print(f"  n_configs={r['n_configs']}")
        d = r["roi_distribution"]
        print(f"  ROI dist: mean={d['mean']:+.4f} std={d['std']:.4f} median={d['median']:+.4f} "
              f"min={d['min']:+.4f} max={d['max']:+.4f} %profitable={d['percent_profitable']:.1%}")
        print(f"  H0 Gumbel  max-of-N: E={r['h0_gumbel_max_E']:+.4f} 95th={r['h0_gumbel_max_95th']:+.4f}")
        print(f"  H0 MonteCarlo (n=5000): E={r['h0_montecarlo_max_E']:+.4f} 95th={r['h0_montecarlo_max_95th']:+.4f}")
        print(f"  Actual max ROI = {r['actual_max']:+.4f}  --> p_value_under_h0={r['p_value_under_h0']:.3f}")
        print(f"  Top-1: {r['top1_config']}")
        verdict = (
            "FALSE POSITIVE RISK" if not r["actual_max_beats_mc_95th"]
            else "real edge (passes MC 95th)"
        )
        print(f"  Verdict: {verdict}")

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "stage75_stage50_57_cherry_pick_null",
        "description": "Gumbel + Monte Carlo max-of-N null evaluation for stage50/57 top-config ROI",
        "stage50_results": s50,
        "stage57_results": s57,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
