"""Refresh the 双色球 anti-popularity line: download, fit, validate, plan.

Run this to keep the SSQ page current. It never touches Keno8 artefacts.

    python scripts/run_ssq_update.py            # use the cached export
    python scripts/run_ssq_update.py --download  # fetch the latest export first
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.multi_lottery import ssq_crowding, ssq_history, ssq_hold, ssq_plan  # noqa: E402

EXPORT = ROOT / "data" / "raw" / "ssq_asc.txt"
HISTORY = ROOT / "data" / "raw" / "ssq_history.json"
MODEL = ROOT / "models" / "ssq" / "crowding_model.json"
PLAN = ROOT / "reports" / "ssq" / "plan.json"
HOLD = ROOT / "reports" / "ssq" / "hold.json"
SOURCE = "https://data.17500.cn/ssq_asc.txt"


def download(timeout: int = 90) -> int:
    request = urllib.request.Request(SOURCE, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    EXPORT.parent.mkdir(parents=True, exist_ok=True)
    EXPORT.write_bytes(payload)
    return len(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="refresh the 双色球 anti-popularity plan")
    parser.add_argument("--download", action="store_true", help="fetch the latest export first")
    parser.add_argument("--candidates", type=int, default=3, help="how many red sets to print")
    parser.add_argument("--blues", type=int, default=2, help="how many blues per red set")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="where to write ssq_summary.json when driven by the one-click refresh",
    )
    args = parser.parse_args()

    if args.download:
        size = download()
        print(f"[OK] downloaded {size:,} bytes -> {EXPORT}")
    if not EXPORT.exists():
        print(f"[BLOCKED] no export at {EXPORT}; rerun with --download")
        return 1

    rows, skipped = ssq_history.parse_export(EXPORT.read_text(encoding="utf-8", errors="replace"))
    if not rows:
        print("[BLOCKED] export parsed to zero rows")
        return 1
    ssq_history.save(rows, HISTORY)
    stats = ssq_history.coverage(rows)
    print(f"[OK] history {stats['rows']} periods {stats['first_period']}..{stats['last_period']} "
          f"({skipped} lines skipped)")

    model = ssq_crowding.fit(rows)
    ssq_crowding.save(model, MODEL)
    print(f"[OK] model fitted on {model.trained_periods} periods -> {MODEL}")

    plan = ssq_plan.build_plan(
        rows, candidate_count=args.candidates, blue_candidates=args.blues, model=model
    )
    ssq_plan.write_plan(plan, PLAN)
    validation = plan["validation"]
    print(f"[OK] walk-forward: {validation.get('points')} out-of-sample periods "
          f"{validation.get('first_period')}..{validation.get('last_period')}")
    if validation.get("points"):
        print(f"     rho all {validation['rho_all']:+.4f}   "
              f"rho recent {validation['rho_recent']:+.4f} (n={validation['recent_window']})")
    print(f"     claim: {plan['claim']['status']} -- {plan['claim']['text']}")
    print(f"[OK] plan -> {PLAN}")

    print()
    print(f"  latest settled period: {plan['last_period']} ({plan['last_date']})")
    print(f"  crowding band: {plan['band'][0]}..{plan['band'][1]}")
    for ticket in plan["tickets"]:
        reds = " ".join(f"{v:02d}" for v in ticket["reds"])
        pay = ticket["payout_multiplier"]
        print(f"  #{ticket['rank']}  红 {reds}  蓝 {ticket['blue']:02d}  "
              f"红拥挤 {ticket['red_crowd']:.3f}x 蓝拥挤 {ticket['blue_crowd']:.3f}x "
              f"-> 一等 x{pay['tier1']:.2f} 二等 x{pay['tier2']:.2f}")

    # ---- 守号 -------------------------------------------------------
    print()
    hold, created = ssq_hold.ensure_hold(rows, model, HOLD)
    hold, advice, switched = ssq_hold.auto_switch(hold, rows, model)
    evaluation = ssq_hold.evaluate_hold(hold, rows)
    ssq_hold.save(hold, HOLD)
    state = "新建立" if created else ("已换号" if switched else "沿用既有")
    reds = " ".join(f"{v:02d}" for v in hold.reds)
    print(f"[OK] 守号（{state}，自 {hold.start_period} / {hold.start_date} 起）")
    print(f"     红 {reds}  蓝 {hold.blue:02d}")
    print(f"     已守 {evaluation['periods_held']} 期 | 投入 {evaluation['stake']:.0f} 元 "
          f"| 返奖 {evaluation['paid']:.0f} 元 | 命中期 {evaluation['win_periods']}")
    if evaluation["roi"] is not None:
        print(f"     累计 ROI {evaluation['roi']:+.2%} | 最好单期 {evaluation['best_payout']:.0f} 元")
    print(f"     建议：{advice['action']} —— {advice['text']}")
    print(f"     一注 20 年（3000 期）至少中一次头奖的概率: "
          f"{evaluation['twenty_year_chance']:.4%}")
    print(f"[OK] 守号产物 -> {HOLD}")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "ok": True,
            "game": "ssq",
            "period": plan["last_period"],
            "date": plan["last_date"],
            "claim": plan["claim"],
            "band": plan["band"],
            "band_fallback": plan["band_fallback"],
            "tickets": [
                {
                    "reds": ticket["reds"],
                    "blue": ticket["blue"],
                    "red_crowd": ticket["red_crowd"],
                    "blue_crowd": ticket["blue_crowd"],
                    "payout_multiplier": ticket["payout_multiplier"],
                }
                for ticket in plan["tickets"]
            ],
            "hold": {
                "reds": list(hold.reds),
                "blue": hold.blue,
                "start_period": hold.start_period,
                "created": created,
                "evaluation": {
                    key: evaluation[key]
                    for key in (
                        "periods_held", "stake", "paid", "net", "roi",
                        "win_periods", "best_payout", "twenty_year_chance",
                    )
                },
                "advice": advice,
            },
        }
        (args.output_dir / "ssq_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[OK] summary -> {args.output_dir / 'ssq_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
