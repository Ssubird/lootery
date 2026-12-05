"""Stage55 — Betting anomaly detection on kl8 销售额 / 中奖注数.

Hypothesis (user 2026-05-24): 内幕泄露不留 RNG correlation footprint (Stage54 已证)，
但会在 **销量 + 各奖级中奖注数** 上留 statistical anomaly。例：

  江西 2023-12-02 (期 2023322): 一人投 50050 注 "选七中七" 同号 → 2.2 亿
    "选七中七" 当期 winners=50159 (平均 233 → ~215× 正常)
    "选五中五" 当期 winners=11691 (远高于历史均值)
    schema 本身从 102 字段变 101 字段 (限赔规则触发)
  江西 2025-02-07 (期 2025028): 同站点 51 注"选十中十" → 2.54 亿

Method:
  对每期 P，从 kl8.txt 解析 sales / pool / 8 个关键奖级 winners
  features:
    log_sales, log_pool, xuan10_10, xuan9_9, xuan8_8, xuan7_7,
    xuan6_6, xuan5_5, schema_anomaly_flag
  trailing 60 期 (排除 P) 算 mean + std → z-score per feature
  anomaly_score(P) = max |z-score| across features

Validation: 已知 2 个公开异常事件 (2023322 江西 + 2025028 赣州)
            必须在 top-N outlier 里，否则 detector 无效。

Output: stage55_anomaly_report.json (含每期 anomaly score + top-50 ranking)
       webapp/services/risk_overview.py 读取，dashboard 显示本期风控信号
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("stage55")

# kl8 schema constants
STANDARD_FIELD_COUNT = 102
NUMBERS_START = 2
NUMBERS_END = 22
SALES_COL = 22
POOL_COL = 23
PAIRS_START = 24

# 39 奖级布局 (play, hit) — 按 17500.cn schema 顺序
PLAY_LEVELS = [
    ("xuan10", "10"), ("xuan10", "9"), ("xuan10", "8"), ("xuan10", "7"),
    ("xuan10", "6"), ("xuan10", "5"), ("xuan10", "0"),
    ("xuan9", "9"), ("xuan9", "8"), ("xuan9", "7"), ("xuan9", "6"),
    ("xuan9", "5"), ("xuan9", "4"), ("xuan9", "0"),
    ("xuan8", "8"), ("xuan8", "7"), ("xuan8", "6"), ("xuan8", "5"),
    ("xuan8", "4"), ("xuan8", "0"),
    ("xuan7", "7"), ("xuan7", "6"), ("xuan7", "5"), ("xuan7", "4"), ("xuan7", "0"),
    ("xuan6", "6"), ("xuan6", "5"), ("xuan6", "4"), ("xuan6", "3"),
    ("xuan5", "5"), ("xuan5", "4"), ("xuan5", "3"),
    ("xuan4", "4"), ("xuan4", "3"), ("xuan4", "2"),
    ("xuan3", "3"), ("xuan3", "2"),
    ("xuan2", "2"),
    ("xuan1", "1"),
]

# 监控的关键奖级 (top jackpot winners — 内幕泄露最先暴露这里)
KEY_LEVELS = [
    ("xuan10", "10"), ("xuan9", "9"), ("xuan8", "8"),
    ("xuan7", "7"),  # 江西 2023322 关键字段
    ("xuan6", "6"), ("xuan5", "5"),  # 江西 2023322 第二异常字段
]
TRAILING_WINDOW = 60


@dataclass(frozen=True)
class Stage55Config:
    data_path: Path
    output_dir: Path
    trailing_window: int


@dataclass
class PeriodRecord:
    period: str
    date: str
    field_count: int
    schema_anomaly: bool
    sales: float
    pool: float
    winners_by_level: dict[str, int]  # key = "xuan10_10" → winners count
    parse_warnings: list[str]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage55 — kl8 betting anomaly detection")
    parser.add_argument("--data-path", type=Path,
                        default=ROOT / "data" / "raw" / "cross_lottery" / "kl8.txt")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "reports" / "experiments" / "v89_stage55_betting_anomaly_detection")
    parser.add_argument("--trailing-window", type=int, default=TRAILING_WINDOW)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = Stage55Config(args.data_path, args.output_dir, args.trailing_window)
    payload = run(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    out = config.output_dir / "stage55_anomaly_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _print_summary(payload, out)
    return 0


def run(config: Stage55Config) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.time()

    records = _parse_all_periods(config.data_path)
    log.info("parsed %d periods (schema_anomaly: %d)",
             len(records), sum(1 for r in records if r.schema_anomaly))

    features_mat, feature_names = _build_feature_matrix(records)
    z_scores = _trailing_zscore(features_mat, config.trailing_window)
    composite = np.nan_to_num(np.abs(z_scores), nan=0.0).max(axis=1)

    schema_flag = np.array([r.schema_anomaly for r in records], dtype=bool)
    # schema_anomaly 一次性 binary：直接覆盖为标准化 100σ 等级 (优于参与 z-score)
    composite_aug = composite.copy()
    composite_aug[schema_flag] = 100.0

    return _assemble_report(config, records, feature_names, z_scores, composite_aug,
                            started_at, time.time() - started)


# ----------------------------- parser ----------------------------------

def _parse_all_periods(path: Path) -> list[PeriodRecord]:
    records: list[PeriodRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < PAIRS_START:
            continue
        records.append(_parse_period(parts))
    return records


def _parse_period(parts: list[str]) -> PeriodRecord:
    period, date = parts[0], parts[1]
    field_count = len(parts)
    schema_anomaly = field_count != STANDARD_FIELD_COUNT
    sales = _parse_money(parts[SALES_COL])
    pool = _parse_money(parts[POOL_COL])
    winners, warnings = _parse_winners_robust(parts[PAIRS_START:])
    return PeriodRecord(
        period=period, date=date, field_count=field_count,
        schema_anomaly=schema_anomaly, sales=sales, pool=pool,
        winners_by_level=winners, parse_warnings=warnings,
    )


def _parse_money(s: str) -> float:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return float("nan")


def _parse_winners_robust(pair_fields: list[str]) -> tuple[dict[str, int], list[str]]:
    """Standard schema: 39 (winners, prize) pairs. Special-event schema may differ.
    Strategy: try standard parse; if numeric pattern violated (winners is float >> integer),
    flag warning but still extract what we can."""
    winners: dict[str, int] = {}
    warnings: list[str] = []
    expected_pairs = len(PLAY_LEVELS)
    available_pairs = len(pair_fields) // 2

    for i in range(min(expected_pairs, available_pairs)):
        play, hit = PLAY_LEVELS[i]
        key = f"{play}_{hit}"
        raw_w = pair_fields[2 * i]
        raw_p = pair_fields[2 * i + 1] if (2 * i + 1) < len(pair_fields) else "0"
        w_val, _ = _coerce_winners(raw_w, raw_p)
        winners[key] = w_val
        # sanity: detect schema disruption — winners is huge decimal looking like a prize
        if "." in raw_w and float(raw_w) > 1000:
            warnings.append(f"{key}: raw winners='{raw_w}' looks like a prize (decimal w/ >1000), "
                            f"possibly limit-payout schema")
    return winners, warnings


def _coerce_winners(raw_w: str, raw_p: str) -> tuple[int, float]:
    """Robust: winners should be integer-like; prize is decimal-like."""
    try:
        w = int(raw_w) if "." not in raw_w else int(float(raw_w))
        p = float(raw_p)
        return w, p
    except (ValueError, TypeError):
        return 0, 0.0


# ----------------------- feature matrix --------------------------------

def _build_feature_matrix(records: list[PeriodRecord]) -> tuple[np.ndarray, list[str]]:
    feature_names = ["log_sales", "log_pool"] + [f"{p}_{h}_winners" for p, h in KEY_LEVELS]
    n_features = len(feature_names)
    n = len(records)
    M = np.full((n, n_features), np.nan, dtype=np.float64)
    for i, r in enumerate(records):
        if r.sales > 0:
            M[i, 0] = np.log10(r.sales)
        if r.pool > 0:
            M[i, 1] = np.log10(r.pool)
        if r.schema_anomaly:
            # schema 错位时 winners 字段不可信 (解析出的是奖金值)，设为 NaN 避免污染 z-score
            continue
        for j, (play, hit) in enumerate(KEY_LEVELS):
            key = f"{play}_{hit}"
            w = r.winners_by_level.get(key, 0)
            M[i, 2 + j] = float(w)
    return M, feature_names


def _trailing_zscore(M: np.ndarray, window: int) -> np.ndarray:
    """For each row i, z-score against trailing [i-window, i) mean+std."""
    n, k = M.shape
    z = np.full_like(M, np.nan)
    for i in range(window, n):
        block = M[i - window:i]   # (window, k)
        mu = np.nanmean(block, axis=0)
        sigma = np.nanstd(block, axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z[i] = (M[i] - mu) / np.where(sigma > 0, sigma, 1.0)
    return z


# ----------------------------- report ----------------------------------

def _assemble_report(
    config: Stage55Config,
    records: list[PeriodRecord],
    feature_names: list[str],
    z_scores: np.ndarray,
    composite: np.ndarray,
    started_at: str,
    elapsed: float,
) -> dict[str, Any]:
    order = np.argsort(-composite)
    top_50 = []
    for rank, idx in enumerate(order[:50], start=1):
        r = records[idx]
        z_row = z_scores[idx]
        top_features = sorted(
            [(feature_names[j], float(z_row[j])) for j in range(len(feature_names))
             if not np.isnan(z_row[j])],
            key=lambda x: -abs(x[1])
        )[:5]
        top_50.append({
            "rank": rank,
            "period": r.period,
            "date": r.date,
            "composite_anomaly_score": float(composite[idx]),
            "schema_anomaly": r.schema_anomaly,
            "field_count": r.field_count,
            "sales": r.sales,
            "pool": r.pool,
            "winners_sample": {key: r.winners_by_level.get(key, 0)
                               for key in ("xuan10_10", "xuan9_9", "xuan7_7", "xuan5_5")},
            "top_feature_z_scores": [{"feature": f, "z": z} for f, z in top_features],
            "parse_warnings": r.parse_warnings[:3],
        })

    series = [{
        "period": r.period, "date": r.date,
        "composite_anomaly_score": float(composite[i]),
        "schema_anomaly": r.schema_anomaly,
    } for i, r in enumerate(records)]

    # Validation: known events
    known_events = {
        "2023322": "江西南昌 2.2 亿快乐8 (一人投 50050 注同号触发限赔)",
        "2025028": "江西赣州 2.54 亿快乐8 (同站点 51 注'选十中十')",
    }
    validation = []
    for period, label in known_events.items():
        for i, r in enumerate(records):
            if r.period == period:
                rank = int((order == i).argmax()) + 1
                validation.append({
                    "period": period, "label": label,
                    "anomaly_score": float(composite[i]),
                    "rank_in_history": rank,
                    "schema_anomaly": r.schema_anomaly,
                })
                break

    return {
        "stage": "stage55_betting_anomaly_detection",
        "schema_version": "1.0",
        "generated_at": started_at,
        "elapsed_seconds": round(elapsed, 3),
        "config": {
            "data_path": str(config.data_path),
            "trailing_window": config.trailing_window,
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "key_levels": [f"{p}_{h}" for p, h in KEY_LEVELS],
        },
        "data_scope": {
            "n_periods": len(records),
            "first_period": records[0].period, "first_date": records[0].date,
            "last_period": records[-1].period, "last_date": records[-1].date,
            "schema_anomaly_count": sum(1 for r in records if r.schema_anomaly),
        },
        "validation_known_events": validation,
        "top_50_anomalies": top_50,
        "series": series,
        "purpose_note": (
            "Stage55 检测内幕/异常下注的销量层 footprint。Anomaly 信号只能事后识别 "
            "(无法预测号码) — 价值在风控：本期若 composite_anomaly_score > 5σ 建议观望。"
        ),
    }


def _print_summary(payload: dict[str, Any], path: Path) -> None:
    scope = payload["data_scope"]
    print(f"[stage55] parsed {scope['n_periods']} periods "
          f"({scope['first_date']} → {scope['last_date']}); "
          f"schema_anomaly_count = {scope['schema_anomaly_count']}")
    print(f"[stage55] elapsed: {payload['elapsed_seconds']:.1f}s")
    print()
    print(f"[stage55] Validation of known events:")
    for v in payload["validation_known_events"]:
        print(f"  {v['period']} ({v['label']})  z={v['anomaly_score']:.2f}  rank={v['rank_in_history']}/{scope['n_periods']}")
    print()
    print(f"[stage55] Top 10 anomalies (composite z-score):")
    for row in payload["top_50_anomalies"][:10]:
        warn = " [SCHEMA-ANOMALY]" if row["schema_anomaly"] else ""
        feats = ", ".join(f"{f['feature']}={f['z']:+.1f}σ" for f in row["top_feature_z_scores"][:3])
        print(f"  #{row['rank']:>2}  {row['period']} {row['date']}  z={row['composite_anomaly_score']:.2f}{warn}")
        print(f"        {feats}")
    print(f"[stage55] wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
