"""Today's 快乐8 bet under the stage-control policy, with numbers from the project's fusion line.

  python stage_advisor.py --wallet 360 --left 30                    # first draw of a stage (preset: 平衡)
  python stage_advisor.py --wallet 338 --left 27 --preset 稳健        # later: money left of the stage budget, winnings included
  python stage_advisor.py --wallet 360 --left 30 --side5            # keep one 选5 line on every draw
  python stage_advisor.py --wallet 360 --left 30 --promo "2023式"    # during a national 派奖

--budget is the stage's stop-loss (never top it up mid-stage); --left counts today.
The policy changes the shape of a stage's result, not the return per yuan (about -43%).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import stagectl as sc

sys.stdout.reconfigure(encoding="utf-8")
REPORT = Path(r"D:\lootery\repo\co-data-mingpan-refactor-generation-core\reports\daily_keno8\keno8_daily_prediction_report.json")
PRESETS = {"稳健": 1, "平衡": 50, "进取": 100, "博大": 300}       # target net profit of the stage, yuan

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=float, default=360)
ap.add_argument("--draws", type=int, default=30)
ap.add_argument("--preset", choices=list(PRESETS), default="平衡")
ap.add_argument("--target", type=float, help="overrides --preset")
ap.add_argument("--wallet", type=float, required=True)
ap.add_argument("--left", type=int, required=True)
ap.add_argument("--side5", action="store_true", help="carry one 选5 single line on every bet")
ap.add_argument("--with12", action="store_true", help="also allow 选1 / 选2")
ap.add_argument("--promo", choices=list(sc.PROMOS), help="prize table of a running national 派奖")
args = ap.parse_args()
if not 1 <= args.left <= args.draws:
    raise SystemExit("--left must be between 1 and --draws")
target = args.target if args.target is not None else PRESETS[args.preset]

bets = sc.menu(plays=(1, 2, 3, 4, 5) if args.with12 else (3, 4, 5), promo=args.promo, side=5 if args.side5 else 0)
V, policy, top = sc.solve(bets, args.budget, args.draws, target)
state = min(int(round(args.wallet / sc.UNIT)), top)
choice = policy[args.left][state]
print(f"阶段预算 {args.budget:.0f} 元 / {args.draws} 期，目标净赚 ≥ {target:g} 元；现在余额 {args.wallet:.0f} 元，还剩 {args.left} 期")
print(f"从现在起达标的概率: {V[args.left][state]:.1%}")
if choice < 0:
    print("今天不买：" + ("已达标，本阶段到此为止。" if args.wallet >= args.budget + target else "余额不足以下注。"))
    raise SystemExit(0)
bet = bets[choice]
report = json.loads(REPORT.read_text(encoding="utf-8"))
pool = next(line.get("pool") or line["pool12"] for line in report["three_lines"] if line["key"] == "fusion")
need = bet.covered + bet.side
if len(pool) < need:
    raise SystemExit(f"the fusion line lists {len(pool)} numbers but this bet needs {need}")
print(f"今天: {bet.label}，共 {bet.cost * sc.UNIT:.0f} 元（项目融合线，目标期 {report['target']['period']}）")
for name, numbers in sc.tickets_for(bet, pool):
    print(f"  {name}: " + " ".join(f"{n:02d}" for n in numbers))
if bet.mult > 15:
    print(f"  倍数上限是 15 倍/张，x{bet.mult} 需要拆成 {-(-bet.mult // 15)} 张票。")
print("号码不影响上面的概率（任何号码都一样）；用项目的号只是为了统一出处。")
