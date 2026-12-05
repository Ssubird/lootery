"""Stage65: OOS validation of 公众号杀号术 vs random baseline + repo lines.

测试 6 大经典杀号方法是否真的能把"杀 20 码错≤4 个" 做到显著优于随机。

杀号定义: 给定 history, 选出 20 个号码作为下一期「杀号集」。
评估: 杀号集与实际开奖 20 个号码的交集 (= 错杀数)。
基线: 随机杀 20 码, 期望交集 = 20*20/80 = 5 (二项分布 σ ≈ 1.94)。

Predictors:
  1. hot_kill          连续出现 >=3 次 (短窗 5) → 杀
  2. cold_kill         遗漏 >=15 期 → 杀
  3. tail_kill         过去 N 期最热的尾数 (整组 8 个号) → 杀, 补到 20
  4. prime_kill        质数池前 23 个排序后取前 20 (近期热质数)
  5. row_col_kill      8 行 10 列, 连续 5 期断档的整行/列 → 杀
  6. dispersion_kill   离散系数视角: 杀掉与近 N 期开奖号最聚集的 20 号
  7. sum_pair_kill     上期开奖号两两相加 mod 80, 取 freq top 20
基线:
  random_kill       np.random.choice(80, 20, replace=False)
  mingpan_bottom20  本仓 native mingpan_line ranking 后 20
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np

from co_data_mingpan.config import load_config
from co_data_mingpan.data.repositories import PredictDataRepository
from co_data_mingpan.sources.native import mingpan_scores_for_target, ranked_numbers

KENO_RANGE = list(range(1, 81))
KILL_SIZE = 20
TARGET_MISS_KPI = 4  # 公众号 KPI: 错杀 ≤ 4
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
PAD_PRIORITY = list(range(1, 81))  # 不足 20 时按号码从小到大补


def _pad_to_kill_size(numbers: list[int]) -> list[int]:
    """Pad/truncate to exactly KILL_SIZE numbers, never duplicate."""
    out = list(dict.fromkeys(numbers))
    for n in PAD_PRIORITY:
        if len(out) >= KILL_SIZE:
            break
        if n not in out:
            out.append(n)
    return out[:KILL_SIZE]


# ------------------- predictors -------------------


def hot_kill(history: list[set[int]], short_window: int = 5, min_hits: int = 3) -> list[int]:
    """连续短窗内出现 >= min_hits 次 → 热号 → 杀。"""
    if len(history) < short_window:
        return _pad_to_kill_size([])
    counter: Counter[int] = Counter()
    for draw in history[-short_window:]:
        counter.update(draw)
    hot = sorted(
        (n for n, c in counter.items() if c >= min_hits),
        key=lambda n: (-counter[n], n),
    )
    return _pad_to_kill_size(hot)


def cold_kill(history: list[set[int]], min_gap: int = 15) -> list[int]:
    """遗漏 >= min_gap 期的号 → 杀。"""
    last_seen: dict[int, int] = {}
    for idx, draw in enumerate(history):
        for n in draw:
            last_seen[n] = idx
    n_periods = len(history)
    cold = []
    for n in KENO_RANGE:
        gap = n_periods - last_seen.get(n, -1) - 1 if n in last_seen else n_periods
        if gap >= min_gap:
            cold.append((n, gap))
    cold.sort(key=lambda x: (-x[1], x[0]))
    return _pad_to_kill_size([n for n, _ in cold])


def tail_kill(history: list[set[int]], short_window: int = 5) -> list[int]:
    """近 N 期出现最频繁的尾数, 整组 8 个号杀掉。"""
    if len(history) < short_window:
        return _pad_to_kill_size([])
    tail_counter: Counter[int] = Counter()
    for draw in history[-short_window:]:
        for n in draw:
            tail_counter[n % 10] += 1
    top_tails = [t for t, _ in tail_counter.most_common()]
    out = []
    for t in top_tails:
        for n in KENO_RANGE:
            if n % 10 == t:
                out.append(n)
        if len(out) >= KILL_SIZE:
            break
    return _pad_to_kill_size(out)


def prime_kill(history: list[set[int]], short_window: int = 5) -> list[int]:
    """近期最热的质数 → 杀 (公众号: 质数占比 >25% 时压质数)。"""
    if not history:
        return _pad_to_kill_size(sorted(PRIMES))
    counter: Counter[int] = Counter()
    for draw in history[-short_window:]:
        for n in draw:
            if n in PRIMES:
                counter[n] += 1
    primes_sorted = sorted(PRIMES, key=lambda n: (-counter.get(n, 0), n))
    return _pad_to_kill_size(primes_sorted)


def row_col_kill(history: list[set[int]], cont_periods: int = 5) -> list[int]:
    """8 行 10 列布局; 连续 cont_periods 期断档的整行或整列 → 杀。"""
    if len(history) < cont_periods:
        return _pad_to_kill_size([])
    # row r in [0..7], col c in [0..9], number = r*10 + c + 1
    rows_dead = []  # row indices not appearing in last cont_periods draws
    cols_dead = []
    recent = history[-cont_periods:]
    for r in range(8):
        row_numbers = set(range(r * 10 + 1, r * 10 + 11))
        if all(not (row_numbers & draw) for draw in recent):
            rows_dead.append(r)
    for c in range(10):
        col_numbers = {r * 10 + c + 1 for r in range(8)}
        if all(not (col_numbers & draw) for draw in recent):
            cols_dead.append(c)
    out: list[int] = []
    for r in rows_dead:
        out.extend(range(r * 10 + 1, r * 10 + 11))
    for c in cols_dead:
        out.extend(r * 10 + c + 1 for r in range(8))
    return _pad_to_kill_size(out)


def dispersion_kill(history: list[set[int]], short_window: int = 5) -> list[int]:
    """与近 N 期均值"最远"的号（离群点）的对立面: 杀掉离均值最远的 20 个 → 留下中心区。

    注: 公众号原意是「平衡组合, 留 CV 0.6-0.75」, 这里反过来:
    杀掉最不平衡（离质心最远）的 20 码。
    """
    if len(history) < short_window:
        return _pad_to_kill_size([])
    recent_nums: list[int] = []
    for draw in history[-short_window:]:
        recent_nums.extend(draw)
    if not recent_nums:
        return _pad_to_kill_size([])
    mu = mean(recent_nums)
    scored = sorted(KENO_RANGE, key=lambda n: -abs(n - mu))
    return _pad_to_kill_size(scored)


def sum_pair_kill(history: list[set[int]]) -> list[int]:
    """上期开奖号两两相加 mod 80, 取频次 top 20 (公众号「两两相加和值杀号」)。"""
    if not history:
        return _pad_to_kill_size([])
    last = list(history[-1])
    counter: Counter[int] = Counter()
    for i, a in enumerate(last):
        for b in last[i + 1 :]:
            s = (a + b - 1) % 80 + 1
            counter[s] += 1
    top = [n for n, _ in counter.most_common(KILL_SIZE)]
    return _pad_to_kill_size(top)


def random_kill(rng: np.random.Generator) -> list[int]:
    return rng.choice(KENO_RANGE, size=KILL_SIZE, replace=False).tolist()


def mingpan_bottom20(target_row: dict, history_rows: list[dict]) -> list[int]:
    """本仓 mingpan_line ranking 取 bottom 20 (排名最低的 20 个)。"""
    scores = mingpan_scores_for_target(target_row, history_rows)
    ranked = list(ranked_numbers(scores))
    # ranked is descending by score, so bottom-20 are the last 20
    return _pad_to_kill_size(ranked[-KILL_SIZE:])


# ------------------- evaluation -------------------


def evaluate(
    predictor_name: str,
    kill_fn: Callable[[int], list[int]],
    draws: list[set[int]],
    start_idx: int,
) -> dict:
    """Evaluate `kill_fn(idx)` for idx in [start_idx, len(draws))."""
    miss_counts: list[int] = []
    correct_periods = 0
    for idx in range(start_idx, len(draws)):
        kills = set(kill_fn(idx))
        actual = draws[idx]
        miss = len(kills & actual)
        miss_counts.append(miss)
        if miss <= TARGET_MISS_KPI:
            correct_periods += 1
    n = len(miss_counts)
    arr = np.array(miss_counts)
    return {
        "predictor": predictor_name,
        "periods_evaluated": n,
        "mean_miss": float(arr.mean()) if n else None,
        "std_miss": float(arr.std()) if n else None,
        "median_miss": float(np.median(arr)) if n else None,
        "miss_le_4_count": int(correct_periods),
        "miss_le_4_rate": correct_periods / n if n else None,
        "miss_le_3_count": int((arr <= 3).sum()),
        "miss_le_3_rate": float((arr <= 3).mean()) if n else None,
        "miss_distribution": {int(k): int(v) for k, v in zip(*np.unique(arr, return_counts=True))},
    }


def random_baseline_distribution(n_periods: int, rng: np.random.Generator, n_sim: int = 5000) -> dict:
    """Theoretical & simulated random baseline (no need for history-conditioning)."""
    # E[miss] = 20*20/80 = 5; Var = 20*20*60*60 / (80*80*79) for hypergeometric
    # Simulate to get miss_le_4_rate distribution
    miss_arr = np.zeros(n_sim, dtype=np.int32)
    for i in range(n_sim):
        kills = rng.choice(KENO_RANGE, size=KILL_SIZE, replace=False)
        actual = set(rng.choice(KENO_RANGE, size=20, replace=False))
        miss_arr[i] = len(set(kills) & actual)
    return {
        "predictor": "random_baseline",
        "periods_simulated": n_sim,
        "mean_miss": float(miss_arr.mean()),
        "std_miss": float(miss_arr.std()),
        "median_miss": float(np.median(miss_arr)),
        "miss_le_4_rate": float((miss_arr <= 4).mean()),
        "miss_le_3_rate": float((miss_arr <= 3).mean()),
        "theoretical_mean": 5.0,
    }


def z_score(method: dict, baseline_mean: float, baseline_std: float, n: int) -> float:
    """Z-score for "method's mean_miss is significantly below baseline_mean"."""
    if not n or baseline_std == 0:
        return 0.0
    se = baseline_std / np.sqrt(n)
    return (baseline_mean - method["mean_miss"]) / se  # positive z = method is better


# ------------------- main -------------------


def load_draws() -> tuple[list[dict], list[set[int]]]:
    config = load_config()
    rows = PredictDataRepository(config.paths.predict_data).rows()
    history_rows = [r for r in rows if r.get("numbers")]
    draws = [set(int(n) for n in r["numbers"]) for r in history_rows]
    return history_rows, draws


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage65: OOS validation of 公众号杀号术")
    parser.add_argument("--last-n", type=int, default=180, help="OOS window (last N periods)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/stage65_kill_heuristics")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, draws = load_draws()
    total = len(draws)
    start_idx = max(0, total - args.last_n)
    print(f"[stage65] history rows={total}, eval window={total - start_idx} periods (idx {start_idx}..{total-1})")

    predictors = {
        "hot_kill": lambda i: hot_kill(draws[:i]),
        "cold_kill": lambda i: cold_kill(draws[:i]),
        "tail_kill": lambda i: tail_kill(draws[:i]),
        "prime_kill": lambda i: prime_kill(draws[:i]),
        "row_col_kill": lambda i: row_col_kill(draws[:i]),
        "dispersion_kill": lambda i: dispersion_kill(draws[:i]),
        "sum_pair_kill": lambda i: sum_pair_kill(draws[:i]),
        "random_kill": lambda i: random_kill(rng),
        "mingpan_bottom20": lambda i: mingpan_bottom20(rows[i], rows[:i]),
    }
    results: list[dict] = []
    for name, fn in predictors.items():
        print(f"[stage65] eval {name} ...")
        res = evaluate(name, fn, draws, start_idx)
        results.append(res)
        print(f"  mean_miss={res['mean_miss']:.3f}  miss<=4 rate={res['miss_le_4_rate']:.3%}  miss<=3 rate={res['miss_le_3_rate']:.3%}")

    # random theoretical baseline
    baseline = random_baseline_distribution(n_periods=args.last_n, rng=rng)
    print(f"[stage65] random theoretical baseline: mean={baseline['mean_miss']:.3f}  miss<=4 rate={baseline['miss_le_4_rate']:.3%}")

    # z-score each method vs random theoretical baseline
    baseline_mean = baseline["mean_miss"]
    baseline_std = baseline["std_miss"]
    for r in results:
        r["z_vs_random"] = z_score(r, baseline_mean, baseline_std, r["periods_evaluated"])

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "stage65_kill_heuristics",
        "eval_window_periods": total - start_idx,
        "history_total": total,
        "kpi_target_miss_le": TARGET_MISS_KPI,
        "random_baseline": baseline,
        "results": sorted(results, key=lambda r: r["mean_miss"]),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, output_dir / "summary.md")
    print(f"[OK] wrote {output_dir}/summary.json")
    print(f"[OK] wrote {output_dir}/summary.md")
    return 0


def write_markdown(summary: dict, path: Path) -> None:
    lines = ["# Stage65 公众号杀号术 OOS 实证", ""]
    lines.append(f"- OOS 窗口：last {summary['eval_window_periods']} 期（history total {summary['history_total']}）")
    lines.append(f"- KPI 目标：每期错杀 ≤ {summary['kpi_target_miss_le']} 个")
    rb = summary["random_baseline"]
    lines.append(f"- 随机基线：mean={rb['mean_miss']:.3f} ± {rb['std_miss']:.3f}，miss≤4 比例 {rb['miss_le_4_rate']:.1%}，miss≤3 比例 {rb['miss_le_3_rate']:.1%}")
    lines.append("")
    lines.append("## 各 predictor 表现（按 mean_miss 升序）")
    lines.append("")
    lines.append("| Predictor | mean_miss | std | miss≤4 比例 | miss≤3 比例 | z_vs_random | 评级 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in summary["results"]:
        z = r.get("z_vs_random", 0.0)
        verdict = "🟢 显著优于随机" if z >= 2.0 else ("🟡 边缘信号" if z >= 1.0 else ("⚪ 无 edge" if z >= -1.0 else "🔴 显著劣于随机"))
        lines.append(
            f"| {r['predictor']} | {r['mean_miss']:.3f} | {r['std_miss']:.3f} | "
            f"{r['miss_le_4_rate']:.1%} | {r['miss_le_3_rate']:.1%} | "
            f"{z:+.2f}σ | {verdict} |"
        )
    lines.append("")
    lines.append("## 结论解读")
    lines.append("")
    lines.append("- 杀 20 码命中分布在二项分布 ~ Hypergeometric(80, 20, 20)，理论 mean=5，σ≈1.94。")
    lines.append("- 公众号目标 miss≤4 对应 z=−0.51（即每期错杀 ≤4），随机基线即可达约 36%。")
    lines.append("- 真正的 edge 需 z_vs_random ≥ 2.0（即 mean_miss 比随机低 2σ 以上）。")
    lines.append("- z < −1.0 表示该方法系统性地把热号/特定区域优先放进杀号池，但这些恰恰是高频开出的号，效果反而不如随机。")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
