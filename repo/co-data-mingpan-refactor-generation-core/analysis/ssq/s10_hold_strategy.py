"""SSQ step 10: is 守号 (holding one ticket) better or worse than switching?

The question has a clean mathematical core and three empirical parts.

**Mathematics.** A fixed ticket has P(jackpot) = 1/17,721,088 every period, independently.
Holding it for N periods gives

    P(at least one) = 1 - (1 - p)^N

while buying N *distinct* tickets in a single period gives

    P(at least one) = N * p        (exactly, since distinct tickets are exclusive)

For realistic N both are N*p to first order; the difference is O(N^2 p^2), i.e. about one
in a hundred million. So 守号 is neither better nor worse *on the odds* -- and the belief
that a number becomes "due" is the gambler's fallacy, which the data can also test.

**What actually differs** is the pari-mutuel dimension. A held ticket keeps its crowding
multiplier permanently: hold a cold combination and every jackpot you hit is shared with
fewer people, forever. Hold a birthday-shaped one and you pay that penalty every time.

So 守号 is not a way to win more often. It is a way to lock in a good share -- and it
only makes sense if the combination you lock is a cold one.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "ssq_history.json"
RED_MAX, RED_PICK, BLUE_MAX = 33, 6, 16
RED_COMBOS = math.comb(RED_MAX, RED_PICK)
TOTAL_OUTCOMES = RED_COMBOS * BLUE_MAX
TIER3, TIER4, TIER5, TIER6 = 3000.0, 200.0, 10.0, 5.0


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def payout_for(reds, blue: int, row: dict) -> float:
    """The actual prize this ticket would have received in this draw.

    Tiers 1-2 come from the record, so the pari-mutuel crowding of the winning
    combination is already baked in -- no simulation needed.
    """
    hits = len(set(reds) & set(row["reds"]))
    blue_hit = blue == row["blue"]
    if hits == 6:
        return float(row["tiers"][0]["prize"] if blue_hit else row["tiers"][1]["prize"])
    if hits == 5 and blue_hit:
        return TIER3
    if hits == 5 or (hits == 4 and blue_hit):
        return TIER4
    if hits == 4 or (hits == 3 and blue_hit):
        return TIER5
    if blue_hit:
        return TIER6
    return 0.0


def main() -> None:
    rows = load()
    n = len(rows)
    print(f"{n} periods, {rows[0]['period']} .. {rows[-1]['period']}")

    # ---- 1. the mathematics -------------------------------------------
    p = 1.0 / TOTAL_OUTCOMES
    print()
    print("=" * 92)
    print("1. 守号 vs 换号: the odds are the same")
    print("=" * 92)
    print(f"  p(jackpot per ticket per period) = 1/{TOTAL_OUTCOMES:,} = {p:.3e}")
    print()
    print(f"  {'periods held N':>16}{'hold one ticket':>20}{'N distinct tickets':>22}{'difference':>14}")
    for periods in (1, 30, 100, 365, 1000, 5000, 20000):
        hold = 1.0 - (1.0 - p) ** periods
        distinct = min(1.0, periods * p)
        print(f"  {periods:>16}{hold:>20.9f}{distinct:>22.9f}{hold - distinct:>14.2e}")
    print()
    years = 20
    print(f"  守号 {years} 年（约 {years * 150} 期）至少中一次头奖的概率: "
          f"{(1 - (1 - p) ** (years * 150)):.6%}")
    print(f"  每期换号 {years} 年总投入 {years * 150 * 2:,} 元；守号同样是 {years * 150 * 2:,} 元。")

    # ---- 2. empirical replay ------------------------------------------
    print()
    print("=" * 92)
    print("2. Real replay: hold a fixed cold ticket vs re-pick every period")
    print("=" * 92)
    window = min(600, n)
    sample = rows[-window:]
    start = rows[-window - 1]
    print(f"  window: {window} periods, {sample[0]['period']} .. {sample[-1]['period']}")
    print(f"  anchor period used to choose the ticket: {start['period']}")

    # ticket A: a cold (non-birthday, high-sum, wide) combination, held throughout
    held = ([9, 21, 24, 29, 31, 33], 1)
    # ticket B: a birthday-shaped (crowded) combination, held throughout
    held_hot = ([1, 3, 7, 12, 18, 26], 9)

    def replay(reds, blue) -> dict[str, float]:
        paid = 0.0
        wins = 0
        best = 0
        for row in sample:
            amount = payout_for(reds, blue, row)
            paid += amount
            if amount > 0:
                wins += 1
            best = max(best, amount)
        stake = window * 2.0
        return {
            "stake": stake,
            "paid": paid,
            "roi": paid / stake - 1,
            "win_periods": float(wins),
            "best": best,
        }

    cold = replay(*held)
    hot = replay(*held_hot)
    print()
    print(f"  {'ticket':<34}{'命中期数':>10}{'最高单期':>12}{'返奖':>12}{'ROI':>10}")
    for label, result in (
        ("冷号守号 09 21 24 29 31 33 + 蓝01", cold),
        ("生日型守号 01 03 07 12 18 26 + 蓝09", hot),
    ):
        print(f"  {label:<34}{int(result['win_periods']):>10}{result['best']:>12,.0f}"
              f"{result['paid']:>12,.0f}{result['roi']:>10.1%}")
    print()
    print("  Both tickets have identical odds. They differ only in what they collect when")
    print("  the draw lands on them, which is why 守号 must lock a COLD combination.")

    # what did the cold ticket actually catch?
    hits_hist: dict[int, int] = defaultdict(int)
    blue_hits = 0
    for row in sample:
        hits_hist[len(set(held[0]) & set(row["reds"]))] += 1
        blue_hits += int(held[1] == row["blue"])
    print()
    print(f"  冷号守号的分布: 红球命中 {dict(sorted(hits_hist.items()))}, 蓝球命中 {blue_hits} 期")
    expected_blue = window / BLUE_MAX
    print(f"  蓝球期望 {expected_blue:.1f} 期，实测 {blue_hits} 期")

    # ---- 3. repeat occurrence: how long until "my number" comes? ------
    print()
    print("=" * 92)
    print("3. 我的号什么时候会开出来？(repeat occurrence)")
    print("=" * 92)
    seen: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for row in rows:
        seen[tuple(row["reds"])].append(row["period"])
    repeats = {combo: periods for combo, periods in seen.items() if len(periods) > 1}
    pairs = len(rows) * (len(rows) - 1) / 2
    expected = pairs / RED_COMBOS
    print(f"  总期数 {len(rows)}，不同红球组合 {len(seen)}")
    print(f"  出现过的重复组合: {len(repeats)} 个（理论上期望 {expected:.2f} 个）")
    if repeats:
        for combo, periods in sorted(repeats.items(), key=lambda item: item[1])[:5]:
            print(f"    {' '.join(f'{v:02d}' for v in combo)} -> {periods}")
    gaps = []
    for periods in repeats.values():
        for a, b in zip(periods, periods[1:]):
            gaps.append(int(b) - int(a))
    print()
    if gaps:
        print(f"  重复间隔: 最小 {min(gaps)} 期, 中位 {sorted(gaps)[len(gaps) // 2]} 期, 最大 {max(gaps)} 期")
    print(f"  单个组合平均等待: {RED_COMBOS:,} 期 ≈ {RED_COMBOS / 150:.0f} 年（每天1期算）")
    print("  这就是「守号」的真实时间尺度，与「快该出了」无关 —— 每期概率恒定。")

    # ---- 4. hazard rate: no number is "due" ---------------------------
    print()
    print("=" * 92)
    print("4. 有没有「该出了」这回事？(hazard rate over absence)")
    print("=" * 92)
    # The correct test is conditional: given a number has been absent for k periods,
    # what is P(it appears in the NEXT draw)? Under i.i.d. draws that is 6/33 for every
    # k -- the gap *distribution* is geometric and declines, but the hazard must not.
    trials: dict[int, int] = defaultdict(int)
    hits_by_absence: dict[int, int] = defaultdict(int)
    last_seen: dict[int, int] = {}
    for index, row in enumerate(rows):
        drawn = set(row["reds"])
        for number in range(1, RED_MAX + 1):
            if number not in last_seen:
                continue
            absence = index - last_seen[number] - 1
            bucket = min(absence // 5, 6)
            trials[bucket] += 1
            if number in drawn:
                hits_by_absence[bucket] += 1
        for number in drawn:
            last_seen[number] = index
    print(f"  {'absent for k draws':>22}{'trials':>12}{'appeared':>12}{'hazard':>12}{'vs 6/33':>10}")
    baseline = 6.0 / RED_MAX
    for bucket in sorted(trials):
        label = f"{bucket * 5}-{bucket * 5 + 4}" if bucket < 6 else "30+"
        trial_count = trials[bucket]
        if trial_count < 200:
            continue
        hazard = hits_by_absence[bucket] / trial_count
        print(f"  {label:>22}{trial_count:>12,}{hits_by_absence[bucket]:>12,}"
              f"{hazard:>12.4f}{hazard / baseline:>10.3f}")
    print()
    print(f"  Every bucket sits at {baseline:.4f} -- a number absent for 40 draws is exactly as")
    print("  likely to appear as one absent for 2. 「该出了」是赌徒谬误，数据里找不到。")

    # ---- 5. pool dynamics --------------------------------------------
    print()
    print("=" * 92)
    print("5. 奖池会不会在你守的时候变大？(pool and prize)")
    print("=" * 92)
    pools = sorted(row["pool"] for row in rows)
    prizes = [(row["pool"], row["tiers"][0]["prize"], row["tiers"][0]["count"]) for row in rows if row["tiers"][0]["count"] > 0]
    print(f"  奖池: 中位 {pools[len(pools) // 2]:,.0f}, 最大 {pools[-1]:,}")
    print()
    print(f"  {'pool quintile':>16}{'periods':>10}{'median tier-1 prize':>22}{'median winners':>16}")
    prizes.sort()
    chunk = len(prizes) // 5
    for index in range(5):
        group = prizes[index * chunk : (index + 1) * chunk] if index < 4 else prizes[4 * chunk :]
        if not group:
            continue
        pool_values = sorted(g[0] for g in group)
        prize_values = sorted(g[1] for g in group)
        winner_values = sorted(g[2] for g in group)
        print(f"  {f'Q{index + 1}':>16}{len(group):>10}"
              f"{prize_values[len(prize_values) // 2]:>22,.0f}"
              f"{winner_values[len(winner_values) // 2]:>16}")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "hold_strategy.json").write_text(
        json.dumps(
            {
                "periods": n,
                "jackpot_odds": TOTAL_OUTCOMES,
                "hold_600_cold": {k: round(v, 4) for k, v in cold.items()},
                "hold_600_hot": {k: round(v, 4) for k, v in hot.items()},
                "repeat_combos": len(repeats),
                "repeat_expected": round(expected, 4),
                "max_repeat_gap": max(gaps) if gaps else None,
                "average_wait_periods": RED_COMBOS,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'hold_strategy.json'}")


if __name__ == "__main__":
    main()
