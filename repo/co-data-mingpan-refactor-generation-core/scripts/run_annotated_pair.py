"""出两张选5票：逐号标注来源，逐线标注证伪状态。

用法：
    python scripts/run_annotated_pair.py                     # 默认 objective=balanced
    python scripts/run_annotated_pair.py --objective payback  # 最大化"回本"
    python scripts/run_annotated_pair.py --objective jackpot  # 最大化"至少中一注 hit>=4"
    python scripts/run_annotated_pair.py --mine 7 33          # 加进你自己选的号
    python scripts/run_annotated_pair.py --rotation 1         # 换一批（确定性轮换）
    python scripts/run_annotated_pair.py --kill-mode lane     # 把杀号当来源线取号

杀号（DBSCAN negative_pool）默认按 --kill-mode exclude 使用，因为本仓唯一的方向性
证据就是"排除它们"（120 期 holdout 命中 1.292 vs 随机 1.500，z=-2.223）。
--kill-mode lane 是反方向用法，没有证据支持，只是把选择权交回给你。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.constants import BASE_STAKE, PICK5_SIZE  # noqa: E402
from co_data_mingpan.predict.annotated_pair import (  # noqa: E402
    OBJECTIVE_SHARED_NUMBERS,
    AnnotatedPair,
    AnnotatedTicket,
    PairRequest,
    build_pair,
)
from co_data_mingpan.predict.live_lanes import (  # noqa: E402
    LiveLaneRequest,
    build_live_lanes,
    lane_quotas,
)

LIVE_FORECAST = ROOT / "reports" / "experiments" / "live_forecast" / "live_forecast.json"


def _ticket_lines(ticket: AnnotatedTicket, labels: dict[str, str]) -> list[str]:
    out = [f"  {ticket.label}:  {' '.join(f'{n:02d}' for n in ticket.plain)}"]
    for item in sorted(ticket.numbers, key=lambda i: i.number):
        origin = f"  ←由 {item.shifted_from:02d} ±1 而来" if item.shifted_from else ""
        out.append(
            f"      {item.number:02d}  {labels.get(item.lane, item.lane)}"
            f" 第{item.lane_rank}位{origin}"
        )
    return out


def render(pair: AnnotatedPair, labels: dict[str, str]) -> str:
    win4, payback, zero = pair.profile
    stake = BASE_STAKE * 2
    shared = set(pair.ticket_a.plain) & set(pair.ticket_b.plain)
    lines = [
        f"目标期 {pair.period}   换一批 rotation={pair.rotation}   共号目标={pair.shared_numbers}",
        "",
        *_ticket_lines(pair.ticket_a, labels),
        "",
        *_ticket_lines(pair.ticket_b, labels),
        "",
        f"  实际共号 {len(shared)} 个: {sorted(shared) or '无'}",
        f"  杀号(已排除): {list(pair.blocked) or '无'}",
        "",
        f"  两张 ¥{stake:.0f}  E[奖金]=¥2.3013 (ROI -42.47%, 与任何旋钮无关)",
        f"  至少中一注 hit>=4 : {100 * win4:.4f}%",
        f"  回本(>=¥{stake:.0f})     : {100 * payback:.4f}%",
        f"  颗粒无收          : {100 * zero:.4f}%",
        "",
        "  各线证据状态:",
    ]
    for item in pair.evidence:
        lines.append(f"    [{item.verdict}] {labels.get(item.lane, item.lane)}")
        lines.append(f"        {item.detail}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", choices=sorted(OBJECTIVE_SHARED_NUMBERS), default="balanced")
    parser.add_argument("--shared", type=int, default=None, help="直接指定共号数，覆盖 --objective")
    parser.add_argument("--mine", type=int, nargs="*", default=[], help="你自己选的号")
    parser.add_argument("--rotation", type=int, default=0, help="换一批：确定性轮换，零预测含义")
    parser.add_argument("--kill-mode", choices=("exclude", "lane"), default="exclude")
    args = parser.parse_args()

    live = build_live_lanes(
        LiveLaneRequest(
            live_forecast=LIVE_FORECAST,
            quotas=lane_quotas(PICK5_SIZE, len(args.mine)),
            kill_as_lane=args.kill_mode == "lane",
            user_picks=tuple(args.mine),
        )
    )
    shared = args.shared if args.shared is not None else OBJECTIVE_SHARED_NUMBERS[args.objective]
    pair = build_pair(
        PairRequest(
            period=live.period,
            lanes=live.lanes,
            blocked=live.blocked,
            rotation=args.rotation,
            shared_numbers=shared,
        )
    )
    print(render(pair, live.labels))


if __name__ == "__main__":
    main()
