"""SSQ step 12: does pool timing survive the time trend, and is the crowding model sane
at the extremes?

Two checks the earlier passes raised and did not settle.

**A. Pool timing.** s11 found the mean tier-1 prize rising 1.48x from the lowest pool
quintile to the highest (Welch t = 36.6). But the pool has grown every year (median 0 in
2003, 2.4 billion in 2025), so "high pool" is nearly "recent years". The only honest test
is *within a year*: does a larger pool predict a larger prize once the year is held fixed?
If yes, timing is real. If no, s11 measured inflation.

**B. Model sanity at the extremes.** The crowding model includes a quadratic sum term.
That lets the fitted score turn back down at extreme sums, so a maximally birthday-shaped
combination like 01 02 03 04 05 06 scores 0.556x -- i.e. "uncrowded" -- while the raw
measurement in s02 put all-birthday combinations at 0.886x, *above* the 0.817x median.
A model that inverts the tail would quietly steer the tickets to the wrong place, so the
quadratic is tested against a linear alternative on out-of-sample rank correlation and on
known shapes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "ssq_history.json"
RED_MAX, RED_PICK, BLUE_MAX = 33, 6, 16
RED_COMBOS = math.comb(RED_MAX, RED_PICK)
P_BLUE_MISS = (BLUE_MAX - 1) / BLUE_MAX


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt((x**2).sum() * (y**2).sum()))
    return float((x * y).sum() / denom) if denom else float("nan")


# ---------------------------------------------------------------- A
def within_year_pool_test(rows: list[dict]) -> dict[str, object]:
    """Pool vs prize, holding the year fixed."""
    by_year: dict[str, list[dict]] = {}
    for row in rows:
        if row["tiers"][0]["count"] <= 0 or row["tiers"][0]["prize"] <= 0:
            continue
        by_year.setdefault(row["period"][:4], []).append(row)

    print(f"  {'year':>6}{'n':>6}{'pool range':>30}{'rho(pool,prize)':>18}{'year median':>16}")
    rhos = []
    for year in sorted(by_year):
        group = by_year[year]
        if len(group) < 40:
            continue
        pools = [row["pool"] for row in group]
        prizes = [row["tiers"][0]["prize"] for row in group]
        rho = spearman(pools, prizes)
        rhos.append(rho)
        median_prize = float(np.median(prizes))
        print(f"  {year:>6}{len(group):>6}{f'{min(pools):,.0f}-{max(pools):,.0f}':>30}"
              f"{rho:>18.3f}{median_prize:>16,.0f}")
    mean_rho = float(np.mean(rhos)) if rhos else float("nan")
    print()
    print(f"  年内平均秩相关 rho = {mean_rho:+.4f}（{len(rhos)} 个年份）")

    # pooled within-year z-scores: the cleanest version of the same test
    pool_z, prize_z = [], []
    for year, group in by_year.items():
        if len(group) < 40:
            continue
        p = np.asarray([row["pool"] for row in group], dtype=float)
        r = np.asarray([row["tiers"][0]["prize"] for row in group], dtype=float)
        ps, rs = p.std(ddof=1), r.std(ddof=1)
        if ps == 0 or rs == 0:
            continue
        pool_z.extend(((p - p.mean()) / ps).tolist())
        prize_z.extend(((r - r.mean()) / rs).tolist())
    pooled = spearman(pool_z, prize_z)
    print(f"  合并年内标准化后 rho = {pooled:+.4f}（n={len(pool_z)}）")
    return {"mean_within_year_rho": mean_rho, "pooled_rho": pooled, "years": len(rhos)}


# ---------------------------------------------------------------- B
def featurise(reds, *, quadratic: bool = True) -> list[float]:
    values = sorted(int(r) for r in reds)
    total = sum(values)
    z = (total - 102.0) / 21.0
    consec = sum(1 for a, b in zip(values, values[1:]) if b - a == 1)
    tails = [v % 10 for v in values]
    same_tail = sum(1 for i in range(len(values)) for j in range(i + 1, len(values)) if tails[i] == tails[j])
    ac = len({abs(a - b) for i, a in enumerate(values) for b in values[i + 1 :]}) - (len(values) - 1)
    base = [1.0 if all(v <= 31 for v in values) else 0.0, z]
    if quadratic:
        base.append(z * z)
    base += [float(consec), float(same_tail), float(ac), float(max(values) - min(values))]
    return base


def fit_and_score(rows: list[dict], *, quadratic: bool, cutoff: int) -> tuple[dict, float]:
    train = rows[:cutoff]
    test = rows[cutoff:]
    X, y = [], []
    for row in train:
        if row["sales"] <= 0 or row["tiers"][1]["count"] <= 0:
            continue
        expected = (row["sales"] / 2.0) * (1.0 / RED_COMBOS) * P_BLUE_MISS
        if expected <= 0:
            continue
        crowd = row["tiers"][1]["count"] / expected
        if crowd <= 0:
            continue
        X.append(featurise(row["reds"], quadratic=quadratic))
        y.append(math.log(crowd))
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / sd])
    beta = np.linalg.solve(Z.T @ Z + 1e-3 * np.eye(Z.shape[1]), Z.T @ y)
    model = {"beta": beta, "mean": mean, "sd": sd}

    preds, actual = [], []
    for row in test:
        if row["sales"] <= 0 or row["tiers"][1]["count"] <= 0:
            continue
        expected = (row["sales"] / 2.0) * (1.0 / RED_COMBOS) * P_BLUE_MISS
        if expected <= 0:
            continue
        crowd = row["tiers"][1]["count"] / expected
        if crowd <= 0:
            continue
        features = np.asarray(featurise(row["reds"], quadratic=quadratic), dtype=float)
        z = (features - mean) / sd
        preds.append(float(np.r_[1.0, z] @ beta))
        actual.append(math.log(crowd))
    return model, spearman(preds, actual)


def score_combo(model: dict, reds, *, quadratic: bool) -> float:
    features = np.asarray(featurise(reds, quadratic=quadratic), dtype=float)
    z = (features - model["mean"]) / model["sd"]
    value = float(np.r_[1.0, z] @ model["beta"])
    return math.exp(max(-12.0, min(12.0, value)))


def main() -> None:
    rows = sorted(load(), key=lambda row: int(row["period"]))
    print(f"{len(rows)} periods")

    print()
    print("=" * 96)
    print("A. 奖池择时：排除年份趋势后的检验")
    print("=" * 96)
    pool_stats = within_year_pool_test(rows)

    print()
    print("=" * 96)
    print("B. 模型在极值上是否失真？线性 vs 二次和值项")
    print("=" * 96)
    cutoff = int(len(rows) * 0.6)
    print(f"  训练 {cutoff} 期（到 {rows[cutoff - 1]['period']}），样本外 {len(rows) - cutoff} 期")
    linear_model, linear_rho = fit_and_score(rows, quadratic=False, cutoff=cutoff)
    quad_model, quad_rho = fit_and_score(rows, quadratic=True, cutoff=cutoff)
    print()
    print(f"  {'variant':<22}{'样本外 rho':>14}")
    print(f"  {'线性（仅 sum_z）':<22}{linear_rho:>14.4f}")
    print(f"  {'二次（sum_z + sum_z^2）':<22}{quad_rho:>14.4f}")

    probes = {
        "全部生日 01-06": [1, 2, 3, 4, 5, 6],
        "全大号 28-33": [28, 29, 30, 31, 32, 33],
        "中段均衡": [9, 17, 22, 26, 30, 33],
        "生日+大号混合": [3, 11, 19, 28, 31, 33],
    }
    print()
    print(f"  {'组合':<20}{'线性':>10}{'二次':>10}{'实测参考':>14}")
    reference = {
        "全部生日 01-06": 0.886,
        "全大号 28-33": 0.682,
        "中段均衡": 0.817,
        "生日+大号混合": 0.780,
    }
    for label, combo in probes.items():
        linear_score = score_combo(linear_model, combo, quadratic=False)
        quad_score = score_combo(quad_model, combo, quadratic=True)
        print(f"  {label:<20}{linear_score:>10.3f}{quad_score:>10.3f}{reference[label]:>14.3f}")
    print()
    print("  实测参考来自 s02：全部生日的组合中位拥挤度 0.886，含大号的组合 0.682，")
    print("  全样本中位 0.817。模型应把生日型排在平均之上（更拥挤）。")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing_and_model_shape.json").write_text(
        json.dumps(
            {
                **pool_stats,
                "oos_rho_linear": round(linear_rho, 4),
                "oos_rho_quadratic": round(quad_rho, 4),
                "probes": {
                    label: {
                        "linear": round(score_combo(linear_model, combo, quadratic=False), 4),
                        "quadratic": round(score_combo(quad_model, combo, quadratic=True), 4),
                        "measured": reference[label],
                    }
                    for label, combo in probes.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'timing_and_model_shape.json'}")


if __name__ == "__main__":
    main()
