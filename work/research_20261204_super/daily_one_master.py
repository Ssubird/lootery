"""One-Click Daily Unified Master Panel (`OneMaster` + Creative Orthogonal-9 & Stage Advisor + SSQ Hold).

Run any day before 21:00 to output ONLY ONE clean, decisive screen:
  1. KL8 Unified Master Chain (`选3 ⊂ 选4 ⊂ 选5六码复式 ⊂ 9码6注正交轮转票 ⊂ 选10`)
  2. Today's Regime Gate & 3D Hard-Cap Stage Bet Action (given your remaining stage draws & net P&L)
  3. SSQ Monthly Anti-Crowding Hold Status (6红+10蓝 20-yuan promo-qualifying ticket)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(HERE))

import stagectl as sc  # noqa: E402
from stage_capital_super import solve_hard_stake_cap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="OneMaster Unified Daily Panel")
    ap.add_argument("--draws-left", type=int, default=30, help="Remaining draws in current 30-draw stage (1..30)")
    ap.add_argument("--rem-budget", type=float, default=360.0, help="Remaining gross stake cap in current stage (0..360)")
    ap.add_argument("--current-net", type=float, default=0.0, help="Realized net profit so far in current stage (yuan)")
    ap.add_argument("--mode", choices=["standard", "dual_keep5"], default="standard", help="standard (+24 target) or dual_keep5 (keep 1x Pick5 +20 target)")
    args = ap.parse_args()

    res = json.loads((HERE / "one_master_results.json").read_text(encoding="utf-8"))
    panel = res["today_unified_master_panel"]
    ssq = json.loads((HERE / "ssq_synced_2026139.json").read_text(encoding="utf-8"))

    if args.mode == "standard":
        bets = sc.menu(plays=(3, 4, 5), tickets=(1, 2, 3), mults=(1, 2, 3, 4, 5, 6, 8, 10, 12, 15), fushi=True)
        V, pol, S_max, top_idx = solve_hard_stake_cap(bets, max_stake=360.0, draws=30, target_net=24.0)
    else:
        bets = sc.menu(plays=(3, 4), tickets=(1, 2), mults=(1, 2, 3, 4, 5, 6, 8, 10, 12, 15), fushi=True, side=5)
        V, pol, S_max, top_idx = solve_hard_stake_cap(bets, max_stake=360.0, draws=30, target_net=20.0)

    d_left = max(1, min(30, args.draws_left))
    s_rem = max(0, min(S_max, int(round(args.rem_budget / sc.UNIT))))
    n_idx = max(0, min(top_idx, int(round(args.current_net / sc.UNIT)) + S_max))
    act = int(pol[d_left, s_rem, n_idx])
    win_prob = float(V[d_left, s_rem, n_idx])

    chain = list(panel["ONE_MASTER_CHAIN_10"])
    # Ensure at least 30 distinct priority balls if a multi-line + side bet needs >10 balls
    extra_fill = [n for n in range(1, 81) if n not in set(chain)]
    chain30 = chain + extra_fill[:20]
    print("=" * 72)
    print(f"【OneMaster 唯一主线实战面板】 目标期: {panel['target_period']} ({panel['target_date']})")
    print("=" * 72)
    print(f"▶ 变点能量门控: {panel['regime_gate_today']['gate_signal']} "
          f"(分化度={panel['regime_gate_today']['bocpd_dispersion']} vs 阈值={panel['regime_gate_today']['trailing60_q30_threshold']})")
    print(f"▶ 唯一嵌套母链 (10码按强度排序): {chain}")
    print(f"  ├─ 唯一选3 (取前3):       {panel['pick3_only_one']}")
    print(f"  ├─ 唯一选4 (取前4):       {panel['pick4_only_one']}")
    print(f"  ├─ 唯一选5六码复式(12元): {panel['pick5_wheel6_only_one']}")
    print(f"  └─ 唯一选10 (10码):       {panel['pick10_only_one']}")
    print("-" * 72)
    print(f"▶ 创新结构推荐【9码6注正交覆盖轮转票 · 同样12元 · 中奖面翻倍且保留千元奖】")
    print(f"  9码核心池: {panel['pick5_orthogonal9_6tickets_12yuan']['pool9']}")
    for idx_t, tkt in enumerate(panel["pick5_orthogonal9_6tickets_12yuan"]["tickets_6x2yuan"], 1):
        print(f"    注{idx_t}: {tkt}")
    print("-" * 72)
    print(f"▶ 3D硬上限阶段控制器 (剩余{d_left}期 | 剩余硬上限¥{args.rem_budget:.0f} | 当前净利¥{args.current_net:+.1f} | 达标率={win_prob*100:.1f}%)")
    if act < 0:
        print("  ★ 今日阶段动作: 【停手锁利 / 不下注】(已达阶段目标或剩余额度不足)")
    else:
        b = bets[act]
        lines = sc.tickets_for(b, chain30)
        print(f"  ★ 今日阶段动作: 【{b.label}】 成本 ¥{b.cost * sc.UNIT:.0f}")
        for lbl, nums in lines:
            print(f"    -> {lbl}: {nums}")
    print("-" * 72)
    print(f"▶ 双色球月度守号 (已同步至 {ssq['synced_through_official_period']} 期 · 6红+10蓝=20元卡派奖门槛)")
    print(f"  首选红球: {ssq['recommended_red_sets_synced'][0]['reds']} (预测分摊系数 {ssq['recommended_red_sets_synced'][0]['predicted_crowding_ratio']})")
    print(f"  10码蓝球: {ssq['recommended_10_blues_synced']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
