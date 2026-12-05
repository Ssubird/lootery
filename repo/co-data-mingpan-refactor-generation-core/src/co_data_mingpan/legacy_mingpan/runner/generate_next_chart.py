import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成下一期预测命盘
- 自动计算下一期期号
- 使用当前日期和时间生成命盘
- 只生成简化的核心字段
- 保存到独立的预测目录
"""

import sys
import io
import json
import argparse
from pathlib import Path
from datetime import datetime, timedelta

# Windows系统设置UTF-8输出
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DAILY_NEXT_DATE_GAMES = {"keno8"}


def print_header(text: str, char: str = "=", width: int = 70):
    """打印格式化的标题"""
    print(f"\n{char * width}")
    print(f"{text:^{width}}")
    print(f"{char * width}\n")


def print_section(text: str):
    """打印章节标题"""
    print(f"\n{'─' * 70}")
    print(f"▶ {text}")
    print(f"{'─' * 70}")


def get_next_period(game: str) -> tuple[str, str, dict]:
    """获取下一期期号"""
    history_path = PROJECT_ROOT / "data" / "raw" / f"{game}_history.json"

    if not history_path.exists():
        raise FileNotFoundError(f"历史数据文件不存在: {history_path}")

    with open(history_path, 'r', encoding='utf-8') as f:
        history_data = json.load(f)

    if not history_data:
        raise ValueError("历史数据为空")

    # 获取最新一期的期号
    latest = history_data[0]
    latest_period = str(latest.get('period'))

    # 计算下一期期号 (简单递增)
    next_period = str(int(latest_period) + 1)

    return next_period, latest_period, latest


def default_prediction_date(game: str, latest: dict) -> str:
    if game in DAILY_NEXT_DATE_GAMES:
        return (latest_draw_date(latest) + timedelta(days=1)).strftime("%Y-%m-%d")
    return datetime.now().strftime("%Y-%m-%d")


def latest_draw_date(row: dict) -> datetime:
    raw = row.get("timestamp") or row.get("date") or row.get("draw_date")
    if not raw:
        raise ValueError(f"missing latest draw date for period {row.get('period')}")
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))


def warn_if_prediction_date_lags(game: str, date_str: str) -> None:
    if game not in DAILY_NEXT_DATE_GAMES:
        return
    predicted_date = datetime.fromisoformat(date_str).date()
    current_date = datetime.now().date()
    if predicted_date >= current_date:
        return
    days = (current_date - predicted_date).days
    print(f"  ⚠️ 历史数据可能滞后: 预测日期 {date_str} 落后当前日期 {current_date.isoformat()} {days} 天")


def simplify_chart_data(chart: dict, period: str, date_str: str) -> dict:
    """简化命盘数据,只保留核心字段"""
    horoscope = chart.get("horoscope", {})
    daily = horoscope.get("daily", {})
    hourly = horoscope.get("hourly", {})
    astrolabe = chart.get("astrolabe", {})

    lite_item = {
        "period": period,
        "date": date_str,
        "chineseDate": astrolabe.get("chineseDate"),
        "numbers": [],  # 预测期没有开奖号码

        # 提取流日能量
        "daily_energy": {
            "stem": daily.get("heavenlyStem"),
            "branch": daily.get("earthlyBranch"),
            "mutagen": daily.get("mutagen", [])
        },

        # 提取流时能量
        "hourly_energy": {
            "stem": hourly.get("heavenlyStem"),
            "branch": hourly.get("earthlyBranch"),
            "mutagen": hourly.get("mutagen", [])
        }
    }

    return lite_item


def generate_next_chart(game: str, custom_date: str = None, custom_time: int = None):
    """生成下一期预测命盘"""

    print_section(f"生成 {game} 下一期预测命盘")

    # 1. 获取下一期期号
    print(f"  [1/4] 计算下一期期号...")
    try:
        next_period, latest_period, latest = get_next_period(game)
        print(f"  ✅ 最新期号: {latest_period}")
        print(f"  ✅ 下一期号: {next_period}")
    except Exception as e:
        print(f"  ❌ 获取期号失败: {e}")
        return False

    # 2. 确定预测日期和时间
    print(f"\n  [2/4] 确定预测时间...")
    if custom_date:
        date_str = custom_date
        print(f"  ✅ 使用自定义日期: {date_str}")
    else:
        # 由最新开奖号推算下一期日期
        date_str = default_prediction_date(game, latest)
        print(f"  ✅ 预测日期(由最新开奖号+1): {date_str}")

    warn_if_prediction_date_lags(game, date_str)

    if custom_time is not None:
        time_index = custom_time
        print(f"  ✅ 使用自定义时辰: {time_index}")
    else:
        # 使用默认时辰 (亥时 21:00-23:00)
        time_index = 11
        print(f"  ✅ 使用默认时辰: {time_index} (亥时 21:00-23:00)")

    # 3. 生成命盘
    print(f"\n  [3/4] 生成命盘...")
    try:
        from iztro.tools.gen_mingpan import get_mingpan

        chart = get_mingpan(
            date_str,
            time_index=time_index,
            gender="male",
            calendar="solar",
            is_leap=False,
            fix_leap=True,
            language="zh-CN",
            astro_type="heaven",
            config=None
        )

        print(f"  ✅ 命盘生成成功")

    except Exception as e:
        print(f"  ❌ 命盘生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 4. 简化并保存
    print(f"\n  [4/4] 简化并保存...")
    try:
        # 简化命盘数据
        lite_chart = simplify_chart_data(chart, next_period, date_str)

        # 保存到预测目录
        predict_dir = PROJECT_ROOT / "data" / "predict"
        predict_dir.mkdir(parents=True, exist_ok=True)

        output_path = predict_dir / f"{game}_next_chart.json"

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(lite_chart, f, ensure_ascii=False, indent=2)

        print(f"  ✅ 预测命盘已保存")
        print(f"  💾 文件: {output_path}")
        print(f"\n  📊 预测信息:")
        print(f"     期号: {next_period}")
        print(f"     日期: {date_str}")
        print(f"     干支: {lite_chart.get('chineseDate')}")
        print(f"     流日: {lite_chart['daily_energy']['stem']}{lite_chart['daily_energy']['branch']}")
        print(f"     流时: {lite_chart['hourly_energy']['stem']}{lite_chart['hourly_energy']['branch']}")

        return True

    except Exception as e:
        print(f"  ❌ 保存失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="生成下一期预测命盘",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
支持的彩票类型:
  ssq      - 双色球
  keno8    - 快乐8
  7lc      - 七乐彩
  3d       - 福彩3D
  sh15x5   - 上海15选5
  df61     - 东方6+1
  ttx4     - 天天选四

示例:
  python scripts/generate_next_chart.py keno8                    # 使用当前日期
  python scripts/generate_next_chart.py keno8 --date 2025-12-29 # 指定日期
  python scripts/generate_next_chart.py keno8 --time 10         # 指定时辰
        """
    )

    parser.add_argument(
        'game',
        choices=['ssq', 'keno8', '7lc', '3d', 'sh15x5', 'df61', 'ttx4'],
        help='指定彩票类型'
    )

    parser.add_argument(
        '--date',
        help='指定预测日期 (格式: YYYY-MM-DD, 默认使用当前日期)'
    )

    parser.add_argument(
        '--time',
        type=int,
        choices=range(0, 13),
        help='指定时辰 (0-12, 默认11=亥时21:00-23:00)'
    )

    args = parser.parse_args()

    # 打印开始信息
    print_header("下一期预测命盘生成工具", "=")
    print(f"  执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  目标彩票: {args.game}")

    # 生成预测命盘
    success = generate_next_chart(args.game, args.date, args.time)

    # 打印总结
    print_header("生成完成", "=")
    if success:
        print(f"  ✅ 预测命盘生成成功!")
        print(f"\n  数据存储位置:")
        print(f"     预测命盘: dataset/predict/{args.game}_next_chart.json")
    else:
        print(f"  ❌ 预测命盘生成失败")

    print_header("", "=")

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
