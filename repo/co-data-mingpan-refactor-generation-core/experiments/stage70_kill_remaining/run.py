"""Stage70: 公众号方向.md 中剩余 4 个 killer 的 OOS 实证。

补充 Stage65 没测的 4 个:
  parity_balance_kill   : 近 N 期奇偶失衡 → 杀偏多那一边
  diagonal_minus_kill   : 上期号码两两相减 |a-b|, freq top 20 → 杀
  golden_gap_kill       : 黄金遗漏窗口 [8,12] 反面 → 杀 gap 远离该窗口的号
  cv_sweet_spot_kill    : 杀掉破坏 CV 0.6-0.75 sweet spot 的 outlier 20 号
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np

from co_data_mingpan.config import load_config
from co_data_mingpan.data.repositories import PredictDataRepository
from experiments.stage65_kill_heuristics.run import KENO_RANGE, KILL_SIZE, _pad_to_kill_size


def parity_balance_kill(history: list[set[int]], short_window: int = 5) -> list[int]:
    """近 N 期奇/偶 imbalance: 杀偏多那一边的 hot 号 → 不足补低位。"""
    if len(history) < short_window:
        return _pad_to_kill_size([])
    recent = history[-short_window:]
    odd_cnt = sum(1 for d in recent for n in d if n % 2 == 1)
    even_cnt = sum(1 for d in recent for n in d if n % 2 == 0)
    target_odd = odd_cnt > even_cnt
    pool = [n for n in KENO_RANGE if (n % 2 == 1) == target_odd]
    # rank by recent frequency desc
    counter: Counter[int] = Counter()
    for d in recent:
        for n in d:
            counter[n] += 1
    pool.sort(key=lambda n: (-counter.get(n, 0), n))
    return _pad_to_kill_size(pool)


def diagonal_minus_kill(history: list[set[int]]) -> list[int]:
    """上期号码两两相减 |a-b|, 取 freq top 20."""
    if not history:
        return _pad_to_kill_size([])
    last = sorted(history[-1])
    counter: Counter[int] = Counter()
    for i, a in enumerate(last):
        for b in last[i + 1 :]:
            d = abs(a - b)
            if 1 <= d <= 80:
                counter[d] += 1
    top = [n for n, _ in counter.most_common(KILL_SIZE)]
    return _pad_to_kill_size(top)


def golden_gap_kill(
    history: list[set[int]], window_low: int = 8, window_high: int = 12
) -> list[int]:
    """文章: 号码在 gap ∈ [8,12] 时出号率最高。
    反向 killer = 杀掉 gap 远离 [8,12] 窗口的 20 号 (gap 大/小都杀, 优先大)。"""
    n_periods = len(history)
    if n_periods == 0:
        return _pad_to_kill_size([])
    last_seen: dict[int, int] = {}
    for idx, d in enumerate(history):
        for n in d:
            last_seen[n] = idx
    distances: list[tuple[int, int]] = []
    for n in KENO_RANGE:
        gap = n_periods - last_seen.get(n, -1) - 1 if n in last_seen else n_periods
        # distance to golden window center
        if gap < window_low:
            dist = window_low - gap
        elif gap > window_high:
            dist = gap - window_high
        else:
            dist = 0  # in golden zone → keep
        distances.append((n, dist))
    distances.sort(key=lambda x: (-x[1], x[0]))
    return _pad_to_kill_size([n for n, d in distances if d > 0] + [n for n, d in distances if d == 0])


def _cv(numbers: list[int]) -> float:
    if not numbers:
        return 0.0
    m = mean(numbers)
    if m == 0:
        return 0.0
    s = pstdev(numbers)
    return s / m


def cv_sweet_spot_kill(history: list[set[int]], target_low: float = 0.6, target_high: float = 0.75) -> list[int]:
    """杀掉 20 号使剩余 60 号 CV 落在 [0.6, 0.75] 区间。

    贪心: 从两端最不平衡的号码开始删, 直到 CV 进入区间或杀满 20。"""
    pool = list(KENO_RANGE)
    killed: list[int] = []
    while len(killed) < KILL_SIZE:
        cv_now = _cv(pool)
        if target_low <= cv_now <= target_high and len(killed) >= 10:
            # 达标后还要凑满 20 杀号: 继续杀离 mean 最近的中位号
            m = mean(pool)
            pool.sort(key=lambda n: abs(n - m))
        else:
            m = mean(pool)
            # 杀掉离 mean 最远的 (降低 std → 降低 CV); 或最近的 (升高 CV)
            if cv_now > target_high:
                pool.sort(key=lambda n: -abs(n - m))  # kill outliers first
            else:
                pool.sort(key=lambda n: abs(n - m))  # kill center first
        victim = pool.pop(0)
        killed.append(victim)
    return _pad_to_kill_size(killed)


PREDICTORS = {
    "parity_balance_kill": parity_balance_kill,
    "diagonal_minus_kill": diagonal_minus_kill,
    "golden_gap_kill": golden_gap_kill,
    "cv_sweet_spot_kill": cv_sweet_spot_kill,
}


def random_kill(rng: np.random.Generator) -> list[int]:
    return rng.choice(KENO_RANGE, size=KILL_SIZE, replace=False).tolist()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--last-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--output", default="reports/stage70_kill_remaining")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = load_config()
    rows = PredictDataRepository(cfg.paths.predict_data).rows()
    history_rows = [r for r in rows if r.get("numbers")]
    draws = [set(int(n) for n in r["numbers"]) for r in history_rows]
    n = len(draws)
    start = max(0, n - args.last_n)
    print(f"[stage70] eval idx [{start}, {n}) = {n-start} periods")

    per_period: dict[str, list[int]] = {name: [] for name in PREDICTORS}
    per_period["random_kill"] = []
    for idx in range(start, n):
        history = draws[:idx]
        actual = draws[idx]
        for name, fn in PREDICTORS.items():
            kills = set(fn(history))
            per_period[name].append(len(kills & actual))
        per_period["random_kill"].append(len(set(random_kill(rng)) & actual))

    BASELINE_MEAN = 5.0
    BASELINE_STD = 1.94
    n_eval = n - start
    SE = BASELINE_STD / np.sqrt(n_eval)

    print(f"\n=== summary (BASELINE mean=5.0, SE={SE:.3f}) ===")
    summary_results = []
    bootstrap_results = {}
    random_arr = np.array(per_period["random_kill"])
    for name in PREDICTORS:
        arr = np.array(per_period[name])
        mean_miss = float(arr.mean())
        z = float((BASELINE_MEAN - mean_miss) / SE)
        # paired bootstrap one-sided
        diff = arr - random_arr
        boot_means = np.empty(args.bootstrap_n, dtype=np.float64)
        for b in range(args.bootstrap_n):
            sample = rng.integers(0, n_eval, n_eval)
            boot_means[b] = diff[sample].mean()
        p_value = float((boot_means >= 0).mean())
        miss_le4 = float((arr <= 4).mean())
        bootstrap_results[name] = {
            "mean_miss": mean_miss,
            "z_vs_random": z,
            "miss_le_4_rate": miss_le4,
            "observed_mean_diff": float(diff.mean()),
            "p_method_not_better_than_random": p_value,
        }
        summary_results.append(bootstrap_results[name])
        verdict = "🟢 显著" if p_value < 0.05 else ("🟡 边缘" if p_value < 0.20 else "⚪ 无 edge")
        print(f"  {name:<22} mean_miss={mean_miss:.3f}  z={z:+.2f}σ  p={p_value:.3f}  miss<=4={miss_le4:.1%}  {verdict}")

    # Bonferroni 4 methods
    bonferroni_threshold = 0.05 / len(PREDICTORS)
    print(f"\nBonferroni threshold (n={len(PREDICTORS)}): {bonferroni_threshold:.4f}")
    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps({
            "stage": "stage70_kill_remaining",
            "eval_window_periods": n_eval,
            "bonferroni_threshold": bonferroni_threshold,
            "results": bootstrap_results,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
