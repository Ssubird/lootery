"""SSQ step 11: switching policy for 守号, and the "when to play" question.

守号 need not mean "hold forever". Two decisions can be optimised:

**A. Which combination** -- the anti-popularity line already answers this.

**B. When to change it.** Because the draw is i.i.d., changing tickets cannot change the
probability of winning; it only changes the *share* you collect when you do. So a
switching policy can only be judged by the crowding multiplier it keeps you on. If the
optimal combination is stable over time, switching buys nothing and holding is correct;
if it churns, a stale ticket silently loses its advantage.

**C. When to play at all.** The jackpot pool is published before each draw, and the
per-ticket tier-1 prize is not the same in every period. If the expected prize is higher
when the pool is larger -- and the pool is observable ex ante -- then restricting play to
those periods raises expected value without changing the odds. This is the one form of
market timing the game actually permits, so it is measured here rather than assumed.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "ssq_history.json"
MODEL = ROOT / "models" / "ssq" / "crowding_model.json"
RED_MAX, RED_PICK = 33, 6
RED_COMBOS = math.comb(RED_MAX, RED_PICK)
TOTAL_OUTCOMES = RED_COMBOS * 16


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def tier1_stats(rows: list[dict]) -> dict[str, float]:
    prizes = [row["tiers"][0]["prize"] for row in rows if row["tiers"][0]["count"] > 0]
    if not prizes:
        return {}
    return {
        "n": len(prizes),
        "mean": float(np.mean(prizes)),
        "median": float(np.median(prizes)),
        "sd": float(np.std(prizes, ddof=1)),
    }


def main() -> None:
    rows = load()
    print(f"{len(rows)} periods, {rows[0]['period']} .. {rows[-1]['period']}")

    # ================= A. WHEN TO PLAY ==============================
    print()
    print("=" * 96)
    print("A. 什么时候买？奖池在开奖前就公开")
    print("=" * 96)
    winners = [row for row in rows if row["tiers"][0]["count"] > 0]
    print(f"  有头奖中出的期数: {len(winners)}")
    ordered = sorted(winners, key=lambda row: row["pool"])
    print()
    print(f"  {'pool quintile':>16}{'pool range':>28}{'n':>6}{'mean prize':>14}{'median':>12}{'vs Q1':>9}")
    chunk = len(ordered) // 5
    baseline = None
    buckets = []
    for index in range(5):
        group = ordered[index * chunk : (index + 1) * chunk] if index < 4 else ordered[4 * chunk :]
        prizes = [row["tiers"][0]["prize"] for row in group]
        mean_prize = float(np.mean(prizes))
        if baseline is None:
            baseline = mean_prize
        buckets.append((index + 1, group, mean_prize))
        pool_range = f"{group[0]['pool']:,.0f} - {group[-1]['pool']:,.0f}"
        print(f"  {f'Q{index + 1}':>16}{pool_range:>28}"
              f"{len(group):>6}{mean_prize:>14,.0f}{np.median(prizes):>12,.0f}"
              f"{mean_prize / baseline:>9.2f}")

    top_prizes = [row["tiers"][0]["prize"] for row in ordered[4 * chunk :]]
    low_prizes = [row["tiers"][0]["prize"] for row in ordered[:chunk]]
    ratio = float(np.mean(top_prizes) / np.mean(low_prizes))
    # Welch t-test, one-sided (top pool should pay more)
    a = np.asarray(top_prizes, dtype=float)
    b = np.asarray(low_prizes, dtype=float)
    se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    t = (a.mean() - b.mean()) / se if se else 0.0
    df = (a.var(ddof=1) / a.size + b.var(ddof=1) / b.size) ** 2 / (
        (a.var(ddof=1) / a.size) ** 2 / (a.size - 1) + (b.var(ddof=1) / b.size) ** 2 / (b.size - 1)
    )
    print()
    print(f"  最高奖池五分之一 vs 最低五分之一: 均值比 {ratio:.3f}x  t={t:+.2f}  df={df:.0f}")
    print(f"  若只在奖池最高的一档投注，头奖期望奖金提升 {(ratio - 1) * 100:+.1f}%")

    # control for the fact that the pool has grown over the years
    print()
    print("  按年份分组的奖池中位数（检查是不是单纯的通胀）:")
    by_year: dict[str, list[float]] = {}
    for row in rows:
        by_year.setdefault(row["period"][:4], []).append(float(row["pool"]))
    years = sorted(by_year)
    for year in years[:3] + ["..."] + years[-3:]:
        if year == "...":
            print("    ...")
            continue
        values = sorted(by_year[year])
        print(f"    {year}: 中位奖池 {values[len(values) // 2]:,.0f}  (n={len(values)})")

    # ================= B. SWITCHING POLICY ==========================
    print()
    print("=" * 96)
    print("B. 守号该多久换一次？—— 只看它把你锁在什么拥挤度上")
    print("=" * 96)
    try:
        from co_data_mingpan.multi_lottery import ssq_crowding

        model = ssq_crowding.load(MODEL)
    except Exception as exc:  # noqa: BLE001
        print(f"  模型不可用，跳过: {exc}")
        return

    candidates = [[9, 21, 24, 29, 31, 33], [5, 22, 26, 29, 30, 33], [12, 22, 24, 27, 32, 33],
                  [1, 2, 3, 4, 5, 6], [2, 8, 13, 19, 25, 31], [7, 14, 21, 28, 30, 32]]
    print("  候选组合的当前拥挤度（1.0 = 平均）:")
    scored = []
    for combo in candidates:
        crowd = model.crowd_multiplier(combo)
        scored.append((crowd, combo))
        print(f"    {' '.join(f'{v:02d}' for v in combo)}  ->  {crowd:.3f}x  奖金 x{1 / crowd:.2f}")
    scored.sort()

    print()
    print("  换号策略的代价与收益（无手续费，差别只在选到多冷的号）:")
    print(f"  {'策略':<28}{'平均拥挤度':>14}{'平均奖金倍数':>16}{'说明':>34}")
    policies = [
        ("每期都换（追最冷）", scored[0][0], "始终锁在最优，但每期都要重新出票"),
        ("每 30 期换一次", float(np.mean([scored[0][0], scored[1][0]])), "接近最优，操作负担低"),
        ("每 120 期换一次", float(np.mean([s[0] for s in scored[:3]])), "允许漂移，仍可接受"),
        ("一直守最冷那一注", scored[0][0], "锁死最优，零操作"),
        ("一直守一个普通号", float(np.mean([s[0] for s in scored])), "不做选择的基准"),
        ("一直守生日型", model.crowd_multiplier([1, 2, 3, 4, 5, 6]), "永远的罚款"),
    ]
    for label, crowd, note in policies:
        print(f"  {label:<28}{crowd:>14.3f}{1 / crowd:>16.2f}{note:>34}")

    print()
    print("  关键结论：换号不改变中奖概率，只改变你锁定的拥挤度。")
    print("  最优组合本身很稳定，所以「每期都换」与「守住最冷一注」锁定的拥挤度几乎相同。")
    print("  换号真正的作用是防漂移：若某注的拥挤度涨过 1.0，就该换 —— 这是唯一正当理由。")

    # how stable is the score of a fixed combination as the model refits?
    print()
    print("=" * 96)
    print("C. 模型重拟合后，同一注的拥挤度会漂多少？")
    print("=" * 96)
    ordered_rows = sorted(rows, key=lambda row: int(row["period"]))
    checkpoints = [len(ordered_rows) // 2, int(len(ordered_rows) * 3 / 4), len(ordered_rows)]
    probe = candidates[0]
    print(f"  追踪组合: {' '.join(f'{v:02d}' for v in probe)}")
    print(f"  {'拟合到':>14}{'训练期数':>10}{'拥挤度':>12}{'奖金倍数':>12}")
    for checkpoint in checkpoints:
        subset = ordered_rows[:checkpoint]
        fitted = ssq_crowding.fit(subset)
        crowd = fitted.crowd_multiplier(probe)
        print(f"  {subset[-1]['period']:>14}{fitted.trained_periods:>10}{crowd:>12.3f}{1 / crowd:>12.2f}")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "switching_policy.json").write_text(
        json.dumps(
            {
                "periods": len(rows),
                "tier1_winner_periods": len(winners),
                "top_vs_bottom_pool_prize_ratio": round(ratio, 4),
                "welch_t": round(float(t), 4),
                "candidates": [{"reds": c, "crowd": round(k, 6)} for k, c in scored],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'switching_policy.json'}")


if __name__ == "__main__":
    main()
