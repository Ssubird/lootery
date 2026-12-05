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
一键更新所有彩票数据并生成命盘
- 支持多种彩票玩法
- 自动下载最新开奖数据
- 生成最近7期命盘数据
- 显示时间对比和开奖时间
"""

import sys
import io
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Windows系统设置UTF-8输出
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.update_history import update_history
from tools.update_charts import update_charts



# 彩票配置:包含各个玩法的开奖时间和基本信息
LOTTERY_CONFIGS = {
    "ssq": {
        "name": "双色球",
        "draw_days": "周二、周四、周日",
        "draw_time": "21:15",
        "description": "6红1蓝,红球1-33,蓝球1-16",
        "latest_periods": 7,  # 生成最近7期命盘
    },
    "keno8": {
        "name": "快乐8",
        "draw_days": "每天",
        "draw_time": "约每10分钟一期",
        "description": "20个号码,范围1-80",
        "latest_periods": 7,
    },
    "7lc": {
        "name": "七乐彩",
        "draw_days": "周一、周三、周五",
        "draw_time": "21:15",
        "description": "7个基本号+1个特别号,范围1-30",
        "latest_periods": 7,
    },
    "3d": {
        "name": "福彩3D",
        "draw_days": "每天",
        "draw_time": "21:15",
        "description": "3个数字,每个0-9",
        "latest_periods": 7,
    },
    "sh15x5": {
        "name": "上海15选5",
        "draw_days": "每天",
        "draw_time": "20:30",
        "description": "5个号码,范围1-15",
        "latest_periods": 7,
    },
    "df61": {
        "name": "东方6+1",
        "draw_days": "周三、周六",
        "draw_time": "20:30",
        "description": "6个数字+1个生肖",
        "latest_periods": 7,
    },
    "ttx4": {
        "name": "天天选四",
        "draw_days": "每天",
        "draw_time": "20:30",
        "description": "4个数字,每个0-9",
        "latest_periods": 7,
    },
}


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


def format_timestamp(ts: str) -> str:
    """格式化时间戳为可读格式"""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return ts


def get_latest_periods_from_history(game: str, n: int = 7) -> List[str]:
    """从历史数据中获取最近N期的期号"""
    history_file = PROJECT_ROOT / "data" / "raw" / f"{game}_history.json"

    if not history_file.exists():
        return []

    try:
        with open(history_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not data:
            return []

        # 获取最近N期
        recent = data[:n] if len(data) >= n else data
        periods = [str(item.get("period")) for item in recent]
        return periods

    except Exception as e:
        print(f"  ⚠️  读取历史数据失败: {e}")
        return []


def update_game_data(game: str, force: bool = False):
    """更新单个彩票的数据"""
    config = LOTTERY_CONFIGS.get(game)
    if not config:
        print(f"  ❌ 未知的彩票类型: {game}")
        return False

    print_section(f"更新 {config['name']} ({game})")
    print(f"  玩法说明: {config['description']}")
    print(f"  开奖时间: {config['draw_days']} {config['draw_time']}")
    print()

    # 1. 更新历史数据
    print(f"  [1/3] 下载开奖历史...")
    history_path = PROJECT_ROOT / "data" / "raw" / f"{game}_history.json"

    try:
        update_history(
            game=game,
            output_path=history_path,
            force=force,
            max_count=None  # 不限制数量
        )
        print(f"  ✅ 历史数据已更新")
    except Exception as e:
        print(f"  ❌ 历史数据更新失败: {e}")
        return False

    # 2. 读取历史数据,显示最新一期
    try:
        with open(history_path, 'r', encoding='utf-8') as f:
            history_data = json.load(f)

        if history_data:
            latest = history_data[0]
            print(f"\n  📊 最新一期信息:")
            print(f"     期号: {latest.get('period')}")

            timestamp = latest.get('timestamp')
            if timestamp:
                print(f"     开奖时间: {format_timestamp(timestamp)}")

            # 显示号码
            numbers = latest.get('numbers', [])
            special = latest.get('special')
            if numbers:
                print(f"     号码: {' '.join(map(str, numbers))}", end="")
                if special is not None:
                    print(f" + {special}")
                else:
                    print()

            # 显示生肖(如果有)
            zodiac = latest.get('zodiac')
            if zodiac:
                print(f"     生肖: {zodiac}")

            print(f"\n  📈 共有 {len(history_data)} 期历史数据")
        else:
            print(f"  ⚠️  历史数据为空")
    except Exception as e:
        print(f"  ⚠️  读取历史数据失败: {e}")

    # 3. 生成命盘数据(仅最近N期)
    print(f"\n  [2/3] 生成命盘数据(最近{config['latest_periods']}期)...")
    charts_path = PROJECT_ROOT / "data" / "interim" / f"{game}_charts.json"

    try:
        # 读取完整历史数据
        with open(history_path, 'r', encoding='utf-8') as f:
            full_history = json.load(f)

        if not full_history:
            print(f"  ⚠️  历史数据为空,跳过命盘生成")
            return False

        # 只取最近N期
        latest_history = full_history[:config['latest_periods']]
        latest_periods = [str(item.get('period')) for item in latest_history]

        print(f"  📋 需要生成的期号: {', '.join(latest_periods)}")

        # 读取现有命盘数据
        if charts_path.exists():
            with open(charts_path, 'r', encoding='utf-8') as f:
                charts_data = json.load(f)
        else:
            charts_data = []

        # 获取已存在的期号
        existing_periods = {str(chart.get('period')) for chart in charts_data}

        # 筛选出需要生成的期号
        periods_to_generate = [p for p in latest_periods if p not in existing_periods]

        if periods_to_generate:
            print(f"  🔄 需要新生成 {len(periods_to_generate)} 期命盘")

            # 创建临时历史文件(只包含最近N期)
            temp_history_path = PROJECT_ROOT / "data" / "raw" / f"{game}_history_temp.json"
            with open(temp_history_path, 'w', encoding='utf-8') as f:
                json.dump(latest_history, f, ensure_ascii=False, indent=2)

            # 清空命盘文件,准备重新生成
            with open(charts_path, 'w', encoding='utf-8') as f:
                json.dump([], f)

            try:
                # 创建临时参数对象
                class ChartArgs:
                    def __init__(self):
                        self.history = temp_history_path
                        self.charts = charts_path
                        self.time_index = 11
                        self.gender = "male"
                        self.calendar = "solar"
                        self.is_leap = False
                        self.no_fix_leap = False
                        self.language = "zh-CN"
                        self.astro_type = "heaven"
                        self.limit = None  # 生成全部(因为临时文件只有N期)

                args = ChartArgs()

                # 调用命盘更新
                from tools.update_charts import update_charts as update_charts_func
                update_charts_func(args)

            finally:
                # 删除临时文件
                if temp_history_path.exists():
                    temp_history_path.unlink()

            # 重新读取生成的命盘数据
            with open(charts_path, 'r', encoding='utf-8') as f:
                charts_data = json.load(f)

            print(f"  ✅ 命盘数据已生成({len(charts_data)}期)")
        else:
            print(f"  ✅ 最近{config['latest_periods']}期命盘已存在,无需重新生成")

        # 显示命盘概况
        if charts_data:
            print(f"\n  🔮 命盘数据概况:")
            for chart in charts_data[:3]:  # 只显示前3期
                period = chart.get('period')
                date_str = chart.get('option', {}).get('dateStr', 'N/A')
                print(f"     期号 {period}: {date_str}")
            if len(charts_data) > 3:
                print(f"     ... 还有 {len(charts_data) - 3} 期")

    except Exception as e:
        print(f"  ❌ 命盘生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 4. 时间对比
    print(f"\n  [3/3] 时间对比分析...")
    try:
        now = datetime.now()
        print(f"     当前时间: {now.strftime('%Y-%m-%d %H:%M:%S %A')}")

        if history_data:
            latest_ts = history_data[0].get('timestamp')
            if latest_ts:
                latest_dt = datetime.fromisoformat(latest_ts.replace("Z", "+00:00"))
                time_diff = now - latest_dt.replace(tzinfo=None)

                hours = int(time_diff.total_seconds() // 3600)
                minutes = int((time_diff.total_seconds() % 3600) // 60)

                print(f"     最新开奖: {format_timestamp(latest_ts)}")
                print(f"     时间差: {hours}小时{minutes}分钟前")

                # 判断数据是否最新
                if hours < 24:
                    print(f"     状态: ✅ 数据较新")
                elif hours < 72:
                    print(f"     状态: ⚠️  数据稍旧")
                else:
                    print(f"     状态: ⚠️  数据较旧,建议检查")
    except Exception as e:
        print(f"     ⚠️  时间对比失败: {e}")

    print(f"\n  ✅ {config['name']} 数据更新完成!\n")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="一键更新所有彩票数据并生成命盘",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
支持的彩票类型:
  ssq      - 双色球 (周二、周四、周日 21:15)
  keno8    - 快乐8 (每天,约每10分钟)
  7lc      - 七乐彩 (周一、周三、周五 21:15)
  3d       - 福彩3D (每天 21:15)
  sh15x5   - 上海15选5 (每天 20:30)
  df61     - 东方6+1 (周三、周六 20:30)
  ttx4     - 天天选四 (每天 20:30)

示例:
  python scripts/update_all_data.py                # 更新所有彩票
  python scripts/update_all_data.py --games ssq keno8  # 只更新双色球和快乐8
  python scripts/update_all_data.py --force        # 强制重新下载
        """
    )

    parser.add_argument(
        '--games',
        nargs='+',
        choices=list(LOTTERY_CONFIGS.keys()),
        help='指定要更新的彩票类型(不指定则更新全部)'
    )

    parser.add_argument(
        '--force',
        action='store_true',
        help='强制重新下载数据(覆盖现有数据)'
    )

    args = parser.parse_args()

    # 确定要更新的彩票列表
    games_to_update = args.games if args.games else list(LOTTERY_CONFIGS.keys())

    # 打印开始信息
    print_header("彩票数据一键更新工具", "=")
    print(f"  执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  更新模式: {'强制覆盖' if args.force else '增量更新'}")
    print(f"  目标彩票: {', '.join([LOTTERY_CONFIGS[g]['name'] for g in games_to_update])}")
    print(f"  总计: {len(games_to_update)} 个彩票")

    # 逐个更新
    success_count = 0
    failed_games = []

    for game in games_to_update:
        try:
            if update_game_data(game, force=args.force):
                success_count += 1
            else:
                failed_games.append(game)
        except Exception as e:
            print(f"\n  ❌ {game} 更新异常: {e}")
            import traceback
            traceback.print_exc()
            failed_games.append(game)

    # 打印总结
    print_header("更新完成", "=")
    print(f"  ✅ 成功: {success_count}/{len(games_to_update)}")

    if failed_games:
        print(f"  ❌ 失败: {len(failed_games)} 个")
        print(f"     失败列表: {', '.join(failed_games)}")

    print(f"\n  数据存储位置:")
    print(f"     历史数据: dataset/raw/")
    print(f"     命盘数据: dataset/interim/")

    print_header("", "=")

    return 0 if not failed_games else 1


if __name__ == "__main__":
    sys.exit(main())
