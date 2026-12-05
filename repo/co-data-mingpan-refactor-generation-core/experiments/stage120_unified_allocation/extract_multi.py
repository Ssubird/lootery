#!/usr/bin/env python
"""Stage120: 导出 6 彩种"可投注资产"的逐期净收益序列 (multi_assets.json).

薄包装: 只 import co_data_mingpan.multi_lottery 并调用其内部函数逐期重放
walk-forward 回测 (与 reports/multi_lottery 同一管线, window=100), 不修改模块。

每彩种选 2 个配置 (诚实红线: 绝不选 top ROI, 避免 max-of-N 选择偏差):
  - median:   全部可回放配置按回测 ROI 升序排列后的中位 (index n//2);
              若与 minstake 重合则取相邻名次 (优先 n//2+1)。
  - minstake: 每期投入最小的简单配置 (单式/最小复式)。

双锚点 (诚实红线 #3 同口径):
  - ev_backtest_per_yuan:   100 期实证回测 net/stake (乐观锚, 小样本噪声大)
  - ev_structural_per_yuan: ev_baselines.random_expected_roi 理论随机票 EV
                            (浮动顶奖记 0 → 真实期望的下界, 悲观锚)
两个锚点下所有资产 EV 均为负 — 本导出量化方差画像, 不是盈利策略。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.multi_lottery import backtest, ev_baselines, plays  # noqa: E402
from co_data_mingpan.multi_lottery.backtest import PeriodNet  # noqa: E402
from co_data_mingpan.multi_lottery.history import load_existing  # noqa: E402
from co_data_mingpan.multi_lottery.plays import PlayConfig  # noqa: E402
from co_data_mingpan.multi_lottery.specs import get_spec  # noqa: E402

WINDOW = 100          # 与 reports/multi_lottery 报告同窗
MULTIPLIER = 1
LOTTERIES = ("ssq", "dlt", "7lc", "3d", "pl3", "pl5")
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"
OUT_PATH = ROOT / "experiments" / "stage120_unified_allocation" / "assets" / "multi_assets.json"

# 3d/pl3 的 random_expected_roi 按玩法分键; 把 builder mode 映射到 EV 键。
_DIGIT_MODE_TO_EV_KEY = {
    "zhixuan": "zhixuan",
    "zhixuan_fushi": "zhixuan",
    "zhixuan_pos": "zhixuan",
    "zu6": "zu6",
    "zu6_wheel": "zu6",
}

HONEST_NOTES = (
    "号码层严格 iid (27 项 OOS 检验 p>0.05), 本序列不含任何号码预测 edge; "
    "选号池为 recency 声明式非预测规则。配置选择刻意排除 top ROI (Stage75 max-of-N 教训)。"
    "两个 EV 锚点下期望均为负: 融合/分配不可能把负 EV 组合成正 EV, "
    "本资产仅用于量化最优分配形态与分散 vs 集中的方差权衡。"
)


def replay_rows(cfg: PlayConfig, history: Sequence[dict]) -> list[PeriodNet] | None:
    """逐期重放一个配置, 返回带 period 标签的 PeriodNet 行 (模块内部函数)."""
    spec = get_spec(cfg.lottery)
    targets = backtest._target_draws(backtest._settled_sorted(history), WINDOW)
    if targets is None:
        return None
    rows: list[PeriodNet] = []
    for draw in targets:
        r = backtest._replay_period(spec, cfg, history, draw, MULTIPLIER)
        if r is None:
            return None  # 配置对某期不适用 (pool 太小) — 与 run_lottery 同口径跳过
        rows.append(r)
    return rows


def structural_ev_per_yuan(cfg: PlayConfig) -> float:
    """理论随机票每元期望净收益 (浮动顶奖记 0 → 下界)."""
    base = ev_baselines.random_expected_roi(cfg.lottery, multiplier=MULTIPLIER)
    if "expected_roi" in base:
        return float(base["expected_roi"])
    key = _DIGIT_MODE_TO_EV_KEY.get(cfg.mode)
    if key is None or key not in base:
        raise KeyError(f"{cfg.lottery}/{cfg.mode}: 无对应结构 EV 锚点 (拒绝静默回退)")
    return float(base[key]["expected_roi"])


def summarize(cfg: PlayConfig, rows: Sequence[PeriodNet]) -> dict[str, Any]:
    stakes = {round(r.stake, 4) for r in rows}
    if len(stakes) != 1:
        raise ValueError(f"{cfg.lottery}/{cfg.label}: 每期投入不恒定 {sorted(stakes)}")
    total_stake = sum(r.stake for r in rows)
    total_net = sum(r.net for r in rows)
    return {
        "cfg": cfg,
        "rows": rows,
        "stake_per_period": rows[0].stake,
        "roi": total_net / total_stake,
    }


def select_two(summaries: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """中位 ROI 配置 + 最小投入配置; 重合时中位取相邻名次 (绝不取 top)."""
    by_roi = sorted(summaries, key=lambda s: (s["roi"], s["cfg"].label))
    minstake = min(summaries, key=lambda s: (s["stake_per_period"], s["cfg"].label))
    mid = len(by_roi) // 2
    median = by_roi[mid]
    if median["cfg"].label == minstake["cfg"].label:
        alt = mid + 1 if mid + 1 < len(by_roi) else mid - 1
        median = by_roi[alt]
    return median, minstake


def build_asset(asset_id: str, summary: dict[str, Any], selection: str) -> dict[str, Any]:
    cfg, rows = summary["cfg"], summary["rows"]
    return {
        "id": asset_id,
        "lottery": cfg.lottery,
        "play": cfg.label,
        "mode": cfg.mode,
        "selection_rule": selection,
        "stake_per_period": round(summary["stake_per_period"], 2),
        "periods": [{"period": r.period, "net": round(r.net, 2)} for r in rows],
        "ev_backtest_per_yuan": round(summary["roi"], 6),
        "ev_structural_per_yuan": round(structural_ev_per_yuan(cfg), 6),
        "notes": (
            f"selection={selection}; window={WINDOW} 期 walk-forward; "
            "ev_backtest 为小样本实证锚(乐观), ev_structural 为随机票理论锚"
            "(浮动顶奖记0→下界, 悲观); 两锚点均为负 EV。"
        ),
    }


def run_lottery_assets(key: str, log: list[str]) -> list[dict[str, Any]]:
    history = load_existing(DATA_DIR / f"{key}_history.json")
    summaries: list[dict[str, Any]] = []
    for cfg in plays.plays_for(key):
        rows = replay_rows(cfg, history)
        if rows is None:
            log.append(f"{key}/{cfg.label}: 不可回放 (pool 不足), 跳过")
            continue
        summaries.append(summarize(cfg, rows))
    if len(summaries) < 2:
        raise ValueError(f"{key}: 可回放配置不足 2 个 ({len(summaries)}), 拒绝静默降级")
    median, minstake = select_two(summaries)
    log.append(
        f"{key}: {len(summaries)} 配置可回放; median={median['cfg'].label} "
        f"(roi={median['roi']:+.4f}), minstake={minstake['cfg'].label} "
        f"(roi={minstake['roi']:+.4f}, stake/期={minstake['stake_per_period']:.0f})"
    )
    return [
        build_asset(f"{key}_median", median, "roi_median_of_catalog"),
        build_asset(f"{key}_minstake", minstake, "min_stake_simple"),
    ]


def flag_degenerate(assets: Sequence[dict[str, Any]], log: list[str]) -> None:
    """红线 #4: 零命中序列 = 常数 -stake/期, 明确留痕而非静默。"""
    for a in assets:
        hits = sum(1 for p in a["periods"] if p["net"] != -a["stake_per_period"])
        if hits == 0:
            log.append(
                f"{a['id']}: {len(a['periods'])} 期窗口内 0 中奖期, 序列退化为常数 "
                f"-{a['stake_per_period']}/期; 回测 EV=-100% 低于结构锚 "
                f"{a['ev_structural_per_yuan']:+.2f} 是小样本效应 (期望命中数 <1), "
                "方差估计请以结构锚为准"
            )


def main() -> int:
    log: list[str] = []
    assets: list[dict[str, Any]] = []
    for key in LOTTERIES:
        assets.extend(run_lottery_assets(key, log))
    flag_degenerate(assets, log)
    payload = {
        "experiment": "stage120_unified_allocation/multi_assets",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": WINDOW,
        "multiplier": MULTIPLIER,
        "honest_notes": HONEST_NOTES,
        "extraction_log": log,
        "assets": assets,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for line in log:
        print(f"[extract_multi] {line}")
    print(f"[extract_multi] {len(assets)} assets -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
