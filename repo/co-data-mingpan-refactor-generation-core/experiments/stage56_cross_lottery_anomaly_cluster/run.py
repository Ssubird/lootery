"""Stage56 — Cross-lottery anomaly cluster analysis.

Hypothesis (user 2026-05-24): 若多个彩种**同日**触发销量层 anomaly，可能指向
系统级问题（同发行机构、同公证组、同票务渠道异常、同周期性事件）。

Method:
  对 kl8/ssq/3d/7lc 各自做 Stage55 风格的 anomaly detection：
    features (3 个，schema-agnostic): log_sales, log_pool, log_top_winners
    trailing 60 期 z-score → composite = max|z|
  按日期对齐 → 同日 ≥2 个彩种 composite ≥ CLUSTER_Z_THRESHOLD 即 cluster_day

Output:
  reports/experiments/v90_stage56_cross_lottery_anomaly_cluster/stage56_cluster_report.json

Limits (诚实声明):
  - Stage54 已证号码层无 cross-RNG correlation，本 stage 测的是销量/中奖注数层
  - cluster 不证明阴谋；可能是节假日 / 系统升级 / 头奖滚存共同效应
  - 4 个彩种开奖频率不同 (kl8 日23次 / ssq 每周3 / 3d 日1次 / 7lc 每周2)，按日期聚合
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("stage56")

TRAILING_WINDOW = 60
CLUSTER_Z_THRESHOLD = 10.0
PER_LOTTERY_TOP_N = 20


@dataclass(frozen=True)
class Stage56Config:
    data_dir: Path
    output_dir: Path
    lotteries: tuple[str, ...] = ("kl8", "ssq", "3d", "7lc")


def _parse_number(token: str) -> float:
    if token is None:
        return float("nan")
    s = token.replace(",", "").strip()
    if not s:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _safe_log(x: float) -> float:
    if not np.isfinite(x) or x <= 0:
        return 0.0
    return float(np.log(x))


def parse_kl8(line: str) -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 24:
        return None
    sales = _parse_number(parts[22])
    pool = _parse_number(parts[23])
    schema_anomaly = len(parts) != 102
    top_winners = 0.0
    if not schema_anomaly:
        w10_10 = _parse_number(parts[24])
        w9_9 = _parse_number(parts[31])
        top_winners = max(w10_10 if np.isfinite(w10_10) else 0.0,
                          w9_9 if np.isfinite(w9_9) else 0.0)
    return {
        "period": parts[0], "date": parts[1],
        "log_sales": _safe_log(sales),
        "log_pool": _safe_log(pool),
        "log_top_winners": _safe_log(top_winners),
        "field_count": len(parts),
        "schema_anomaly": schema_anomaly,
    }


def parse_ssq(line: str) -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 19:
        return None
    sales = _parse_number(parts[15])
    pool = _parse_number(parts[16])
    w1 = _parse_number(parts[17])
    w2 = _parse_number(parts[19]) if len(parts) > 19 else float("nan")
    top_winners = max(
        w1 if np.isfinite(w1) else 0.0,
        w2 if np.isfinite(w2) else 0.0,
    )
    return {
        "period": parts[0], "date": parts[1],
        "log_sales": _safe_log(sales),
        "log_pool": _safe_log(pool),
        "log_top_winners": _safe_log(top_winners),
        "field_count": len(parts),
        "schema_anomaly": False,
    }


def parse_3d(line: str) -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 16:
        return None
    sales = _parse_number(parts[8])
    pool = _parse_number(parts[9])
    w_zhi = _parse_number(parts[10])
    w_zu3 = _parse_number(parts[12]) if len(parts) > 12 else float("nan")
    top_winners = max(
        w_zhi if np.isfinite(w_zhi) else 0.0,
        w_zu3 if np.isfinite(w_zu3) else 0.0,
    )
    return {
        "period": parts[0], "date": parts[1],
        "log_sales": _safe_log(sales),
        "log_pool": _safe_log(pool),
        "log_top_winners": _safe_log(top_winners),
        "field_count": len(parts),
        "schema_anomaly": False,
    }


def parse_7lc(line: str) -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 13:
        return None
    sales = _parse_number(parts[9])
    pool = _parse_number(parts[10])
    w1 = _parse_number(parts[11])
    w2 = _parse_number(parts[13]) if len(parts) > 13 else float("nan")
    top_winners = max(
        w1 if np.isfinite(w1) else 0.0,
        w2 if np.isfinite(w2) else 0.0,
    )
    return {
        "period": parts[0], "date": parts[1],
        "log_sales": _safe_log(sales),
        "log_pool": _safe_log(pool),
        "log_top_winners": _safe_log(top_winners),
        "field_count": len(parts),
        "schema_anomaly": False,
    }


PARSERS: dict[str, Callable[[str], dict[str, Any] | None]] = {
    "kl8": parse_kl8, "ssq": parse_ssq, "3d": parse_3d, "7lc": parse_7lc,
}


def load_records(data_dir: Path, lottery: str) -> list[dict[str, Any]]:
    parser = PARSERS[lottery]
    path = data_dir / f"{lottery}.txt"
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rec = parser(line)
            if rec:
                records.append(rec)
    return records


def compute_anomaly_series(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对 records 按 TRAILING_WINDOW 算 trailing z-score → composite per record."""
    n = len(records)
    feature_names = ["log_sales", "log_pool", "log_top_winners"]
    feat = np.array([[r[f] for f in feature_names] for r in records], dtype=float)
    series: list[dict[str, Any]] = []
    for i in range(n):
        rec = records[i]
        if rec.get("schema_anomaly"):
            series.append({
                "period": rec["period"], "date": rec["date"],
                "composite_anomaly_score": 100.0,
                "schema_anomaly": True,
                "max_z_feature": "schema_anomaly",
            })
            continue
        start = max(0, i - TRAILING_WINDOW)
        if start >= i:
            series.append({
                "period": rec["period"], "date": rec["date"],
                "composite_anomaly_score": 0.0,
                "schema_anomaly": False,
                "max_z_feature": None,
            })
            continue
        window = feat[start:i]
        # 排除 trailing 中 schema_anomaly 的行
        mask = np.array([not records[j].get("schema_anomaly") for j in range(start, i)])
        if mask.sum() < 5:
            series.append({
                "period": rec["period"], "date": rec["date"],
                "composite_anomaly_score": 0.0,
                "schema_anomaly": False,
                "max_z_feature": None,
            })
            continue
        clean = window[mask]
        mu = clean.mean(axis=0)
        sigma = clean.std(axis=0, ddof=1)
        sigma = np.where(sigma < 1e-9, 1.0, sigma)
        z = (feat[i] - mu) / sigma
        idx = int(np.argmax(np.abs(z)))
        series.append({
            "period": rec["period"], "date": rec["date"],
            "composite_anomaly_score": float(abs(z[idx])),
            "signed_z": float(z[idx]),
            "schema_anomaly": False,
            "max_z_feature": feature_names[idx],
        })
    return series


def find_clusters(per_lottery_series: dict[str, list[dict[str, Any]]],
                  threshold: float) -> list[dict[str, Any]]:
    """同日 ≥2 个彩种 composite ≥ threshold → cluster_day."""
    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lot, series in per_lottery_series.items():
        for s in series:
            if s["composite_anomaly_score"] >= threshold:
                by_date[s["date"]].append({"lottery": lot, **s})
    clusters = [
        {"date": date, "members": members, "n_lotteries": len(members),
         "max_z": max(m["composite_anomaly_score"] for m in members)}
        for date, members in by_date.items() if len(members) >= 2
    ]
    clusters.sort(key=lambda x: (-x["n_lotteries"], -x["max_z"]))
    return clusters


def find_window_clusters(per_lottery_series: dict[str, list[dict[str, Any]]],
                         threshold: float, window_days: int = 1) -> list[dict[str, Any]]:
    """±window_days 邻近日 ≥2 个彩种 composite ≥ threshold → cluster.

    用日期距离对齐，每个 anomaly 期作为 anchor，找前后 window_days 内是否有其他彩种 anomaly。
    """
    flat: list[tuple[datetime, str, dict[str, Any]]] = []
    for lot, series in per_lottery_series.items():
        for s in series:
            if s["composite_anomaly_score"] >= threshold:
                try:
                    d = datetime.strptime(s["date"], "%Y-%m-%d")
                except ValueError:
                    continue
                flat.append((d, lot, s))
    flat.sort(key=lambda x: x[0])
    seen: set[tuple] = set()
    clusters: list[dict[str, Any]] = []
    for i, (d_i, lot_i, s_i) in enumerate(flat):
        members = [{"lottery": lot_i, **s_i, "date_offset": 0}]
        members_set = {lot_i}
        for j in range(i + 1, len(flat)):
            d_j, lot_j, s_j = flat[j]
            delta = (d_j - d_i).days
            if delta > window_days:
                break
            if lot_j in members_set:
                continue
            members.append({"lottery": lot_j, **s_j, "date_offset": delta})
            members_set.add(lot_j)
        if len(members_set) < 2:
            continue
        key = (d_i.isoformat()[:10], tuple(sorted(members_set)))
        if key in seen:
            continue
        seen.add(key)
        clusters.append({
            "anchor_date": d_i.strftime("%Y-%m-%d"),
            "window_days": window_days,
            "n_lotteries": len(members_set),
            "members": members,
            "max_z": max(m["composite_anomaly_score"] for m in members),
        })
    clusters.sort(key=lambda x: (-x["n_lotteries"], -x["max_z"]))
    return clusters


def run(cfg: Stage56Config) -> dict[str, Any]:
    t0 = time.time()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    per_lottery: dict[str, dict[str, Any]] = {}
    per_lottery_series: dict[str, list[dict[str, Any]]] = {}

    for lottery in cfg.lotteries:
        log.info("loading %s ...", lottery)
        recs = load_records(cfg.data_dir, lottery)
        log.info("  %s: %d periods, date %s → %s",
                 lottery, len(recs), recs[0]["date"], recs[-1]["date"])
        series = compute_anomaly_series(recs)
        per_lottery_series[lottery] = series
        sorted_top = sorted(series, key=lambda s: -s["composite_anomaly_score"])[:PER_LOTTERY_TOP_N]
        per_lottery[lottery] = {
            "n_periods": len(recs),
            "date_range": [recs[0]["date"], recs[-1]["date"]],
            "top_anomalies": sorted_top,
            "n_above_threshold": sum(1 for s in series if s["composite_anomaly_score"] >= CLUSTER_Z_THRESHOLD),
        }

    clusters = find_clusters(per_lottery_series, CLUSTER_Z_THRESHOLD)
    log.info("found %d cluster_days (>=2 lotteries z>=%.0f sigma)", len(clusters), CLUSTER_Z_THRESHOLD)
    window_clusters = find_window_clusters(per_lottery_series, CLUSTER_Z_THRESHOLD, window_days=3)
    log.info("found %d 3-day window clusters", len(window_clusters))

    report = {
        "schema_version": "1.0",
        "stage": "stage56_cross_lottery_anomaly_cluster",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "config": {
            "trailing_window": TRAILING_WINDOW,
            "cluster_z_threshold": CLUSTER_Z_THRESHOLD,
            "lotteries": list(cfg.lotteries),
            "features": ["log_sales", "log_pool", "log_top_winners"],
        },
        "per_lottery_summary": per_lottery,
        "cluster_days": clusters,
        "window_clusters_3day": window_clusters[:50],
        "cluster_summary": {
            "n_cluster_days": len(clusters),
            "n_3plus_lottery_days": sum(1 for c in clusters if c["n_lotteries"] >= 3),
            "n_all_4_lottery_days": sum(1 for c in clusters if c["n_lotteries"] == 4),
            "n_window_clusters_3day": len(window_clusters),
            "n_window_3plus_lottery": sum(1 for c in window_clusters if c["n_lotteries"] >= 3),
        },
        "purpose_note": (
            "Stage54 已证号码层无 cross-RNG correlation。本 stage 测销量/中奖注数层"
            "同日 cluster anomaly。cluster 不证明阴谋，可能是节假日 / 系统升级 / 滚存效应。"
            "用作风控参考：同日多彩种异常时建议本期观望。"
        ),
    }
    out = cfg.output_dir / "stage56_cluster_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("wrote %s", out)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage56 cross-lottery anomaly cluster")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw" / "cross_lottery"))
    parser.add_argument("--output-dir",
                        default=str(ROOT / "reports" / "experiments" / "v90_stage56_cross_lottery_anomaly_cluster"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = Stage56Config(data_dir=Path(args.data_dir), output_dir=Path(args.output_dir))
    report = run(cfg)
    summary = report["cluster_summary"]
    print(f"[stage56] same_day_cluster={summary['n_cluster_days']} "
          f"3day_window_cluster={summary['n_window_clusters_3day']} "
          f"3plus_lottery={summary['n_window_3plus_lottery']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
