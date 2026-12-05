"""出 M 码选5复式：逐码标注来源，赔付分布闭式精确给出。

用法：
    python scripts/run_wheel_codes.py                      # 6 码，分散排布
    python scripts/run_wheel_codes.py --mine 7 33          # 加进你自己选的号
    python scripts/run_wheel_codes.py --arrangement anchor_pair
    python scripts/run_wheel_codes.py --codes 8            # 8 码 = 56 注 = ¥112
    python scripts/run_wheel_codes.py --rotation 1         # 换一批（确定性轮换）
    python scripts/run_wheel_codes.py --kill-mode lane     # 把杀号当来源线（无证据支持）

两种排布，**赔付分布完全一样**，差别只在"锚点 ±1"这件事上：
    spread       各码 ±1 邻域互不重叠 -> 覆盖 3M 个号，"锚点或邻号中了"最大化，
                 但邻号本身赔 0 元。
    anchor_pair  M/2 个锚点各带一个 ±1 邻号一起进池 -> "加1减1中了"变成真赔钱的事件。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.predict.live_lanes import (  # noqa: E402
    LiveLaneRequest,
    LiveLanes,
    build_live_lanes,
    lane_quotas,
)
from co_data_mingpan.predict.wheel_codes import (  # noqa: E402
    ANCHOR_PAIR,
    ARRANGEMENTS,
    DEFAULT_CODE_COUNT,
    SPREAD,
    AnnotatedWheel,
    WheelRequest,
    build_wheel,
)

LIVE_FORECAST = ROOT / "reports" / "experiments" / "live_forecast" / "live_forecast.json"


def render(wheel: AnnotatedWheel, labels: dict[str, str]) -> str:
    profile = wheel.profile
    coverage = wheel.anchor_coverage
    lines = [
        f"目标期 {wheel.period}   排布={wheel.arrangement}   换一批 rotation={wheel.rotation}",
        "",
        f"  {profile.code_count} 个码:  {' '.join(f'{n:02d}' for n in wheel.plain)}",
        "",
    ]
    for item in sorted(wheel.codes, key=lambda i: i.number):
        origin = f"  ←锚点 {item.shifted_from:02d} 的 ±1 邻号" if item.shifted_from else ""
        lines.append(
            f"      {item.number:02d}  {labels.get(item.lane, item.lane)}"
            f" 第{item.lane_rank}位{origin}"
        )
    lines += [
        "",
        f"  选5复式 {profile.ticket_count} 注 = ¥{profile.cost:.0f}",
        f"  E[奖金] = ¥{profile.expected_prize:.2f}   ROI = {profile.roi:.2%}"
        "（与码数、排布、来源线全部无关）",
        "",
        f"  至少一注中5(¥1000) : {100 * profile.win5:.4f}%",
        f"  至少一注中4+(¥21)  : {100 * profile.win4:.4f}%",
        f"  至少一注中3+(¥3)   : {100 * profile.win3:.4f}%",
        "",
        f"  锚点±1 覆盖 {len(coverage)} 个号: {' '.join(f'{n:02d}' for n in coverage)}",
        f"  其中至少一个被开出 = {100 * wheel.coverage_hit_rate:.2f}%"
        "  ←几乎必然发生，因此不含任何预测信息",
        f"  真正赔钱的只有码本身 {profile.code_count} 个；"
        f"其余 {len(coverage) - profile.code_count} 个邻号赔 0 元",
        "",
        f"  杀号(已排除): {list(wheel.blocked) or '无'}",
        "",
        "  各线证据状态:",
    ]
    for item in wheel.evidence:
        lines.append(f"    [{item.verdict}] {labels.get(item.lane, item.lane)}")
        lines.append(f"        {item.detail}")
    return "\n".join(lines)


def resolve_lanes(args: argparse.Namespace) -> LiveLanes:
    anchors = args.codes // 2 if args.arrangement == ANCHOR_PAIR else args.codes
    return build_live_lanes(
        LiveLaneRequest(
            live_forecast=LIVE_FORECAST,
            quotas=lane_quotas(anchors, len(args.mine)),
            kill_as_lane=args.kill_mode == "lane",
            user_picks=tuple(args.mine),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", type=int, default=DEFAULT_CODE_COUNT, help="复式码数")
    parser.add_argument("--arrangement", choices=sorted(ARRANGEMENTS), default=SPREAD)
    parser.add_argument("--mine", type=int, nargs="*", default=[], help="你自己选的号")
    parser.add_argument("--rotation", type=int, default=0, help="换一批：确定性轮换")
    parser.add_argument("--kill-mode", choices=("exclude", "lane"), default="exclude")
    args = parser.parse_args()

    live = resolve_lanes(args)
    wheel = build_wheel(
        WheelRequest(
            period=live.period,
            lanes=live.lanes,
            code_count=args.codes,
            blocked=live.blocked,
            rotation=args.rotation,
            arrangement=args.arrangement,
        )
    )
    print(render(wheel, live.labels))


if __name__ == "__main__":
    main()
