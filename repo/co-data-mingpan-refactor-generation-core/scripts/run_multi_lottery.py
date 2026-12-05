#!/usr/bin/env python
"""Run the multi-lottery honest wheeling backtest for ssq / 3d / 7lc / dlt / pl3 / pl5.

Usage:
  python scripts/run_multi_lottery.py [--window 100] [--lotteries ssq,3d,7lc,dlt,pl3,pl5]
                                      [--refresh]  # 重新下载，否则用本地 JSON

诚实定位见 src/co_data_mingpan/multi_lottery/__init__.py：本工具不预测号码，
只在真实开奖上回测确定性投注结构，整体期望为负。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from co_data_mingpan.multi_lottery import backtest, history, plays, prediction_log, report  # noqa: E402
from co_data_mingpan.multi_lottery.specs import SPECS  # noqa: E402

DATA_DIR = _ROOT / "data" / "raw" / "multi_lottery"
CROSS_DIR = _ROOT / "data" / "raw" / "cross_lottery"
OUTPUT_DIR = _ROOT / "reports" / "multi_lottery"
DEFAULT_WINDOW = 100
DEFAULT_NULL_TOP_N = 8


def _history_path(key: str) -> Path:
    return DATA_DIR / f"{key}_history.json"


def _ensure_history(key: str, *, refresh: bool) -> list[dict]:
    out = _history_path(key)
    if refresh or not out.exists():
        text_override = None
        local = CROSS_DIR / f"{key}.txt"
        if not refresh and local.exists():
            text_override = local.read_text(encoding="utf-8")
        summ = history.update_history(key, output_path=out, force=True, text_override=text_override)
        print(f"[multi_lottery] {key}: {summ.merged_count} 期 (latest {summ.latest_period}) -> {out}")
    return history.load_existing(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多彩种诚实缩水/复式/胆拖回测")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--lotteries", type=str, default=",".join(SPECS))
    parser.add_argument("--null-top-n", type=int, default=DEFAULT_NULL_TOP_N)
    parser.add_argument("--refresh", action="store_true", help="重新下载（默认用本地）")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    keys = [k.strip() for k in args.lotteries.split(",") if k.strip()]
    reports = []
    histories: dict[str, list[dict]] = {}
    for key in keys:
        recs = _ensure_history(key, refresh=args.refresh)
        histories[key] = recs
        rep = backtest.run_lottery(
            key, recs, window=args.window, multiplier=1, null_top_n=args.null_top_n,
        )
        print(
            f"[multi_lottery] {rep['lottery_name']}: 配置{rep['config_count']} "
            f"盈利{rep['profitable_count']} null过{rep['null_validated_count']}"
        )
        reports.append(rep)

    _log_next_predictions(histories)

    payload = report.build_payload(reports, generated_at=datetime.now(timezone.utc).isoformat())
    json_path, md_path = report.write_reports(payload, args.output_dir)
    print(f"[multi_lottery] 报告: {md_path}")
    return 0


# 每个彩种留痕的代表打法 (单式 / 中等复式 / 搏大奖) — 声明式非预测选号。
_PREDICTION_PLAYS: dict[str, tuple[str, ...]] = {
    "ssq": ("单式 6+1", "红复式 8+1", "胆拖搏一等 1胆9拖"),
    "dlt": ("单式 5+2", "前区复式 7+2", "胆拖搏一等 1胆7拖 +2"),
    "7lc": ("单式 7", "复式 9选7"),
    "3d": ("直选单式", "位置复式(各3码)"),
    "pl3": ("直选单式", "位置复式(各3码)"),
    "pl5": ("直选单式", "位置复式(各2码)"),
}


def _log_next_predictions(histories: dict[str, list[dict]]) -> None:
    """为下一期生成代表打法的选号并留痕 (append-only), 再回填已开奖期的命中。

    诚实: 选号是 recency 声明式非预测规则; 号码层已实测 iid 零信号。留痕只为
    事后对账, 不承诺命中。
    """
    for key, recs in histories.items():
        catalog = {cfg.label: cfg for cfg in plays.plays_for(key)}
        for label in _PREDICTION_PLAYS.get(key, ()):
            cfg = catalog.get(label)
            if cfg is None:
                continue
            try:
                entry = prediction_log.build_prediction(key, recs, cfg, multiplier=1)
            except ValueError as exc:  # pool 太小等 — 不静默, 打印后跳过该打法
                print(f"[multi_lottery] 留痕跳过 {key}/{label}: {exc}")
                continue
            prediction_log.append_prediction(entry)
    updated = prediction_log.update_outcomes(histories)
    print(f"[multi_lottery] 预测留痕: 已回填 {updated} 条历史开奖结果")


if __name__ == "__main__":
    raise SystemExit(main())
