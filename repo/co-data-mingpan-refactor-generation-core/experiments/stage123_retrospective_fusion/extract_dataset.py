#!/usr/bin/env python3
"""Stage123 回头望月 — 数据提取.

把用户实际运行的 ~18 期归档 (reconciliation 已对账) 里所有预测来源的号码
统一成一个 dataset.json, 供组合规则搜索使用。

来源 (每期):
  - stage52_main: 主要推荐 5 票 (每票 5 号) -> 票列表 + 并集
  - stage52_expl: exploration 票
  - mingpan / data / fusion: 三线 pick5 + pool12
  - residual: 残差线 pick5 + pool12 (2026141 起)
  - stage109_primary / stage109_optional: 实战买法票 (2026144 起)
  - actual: 开奖 20 号

只做数据搬运, 不做任何统计。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "reports" / "archive"
OUT = Path(__file__).resolve().parent / "dataset.json"


def _tickets_union(tickets: list[list[int]]) -> list[int]:
    return sorted({n for t in tickets for n in t})


def extract_period(pdir: Path) -> dict | None:
    rec_path = pdir / "reconciliation.json"
    if not rec_path.exists():
        return None
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    row: dict = {"period": pdir.name, "actual": sorted(rec["actual_numbers"])}

    # stage52 主推/探索票 (reconciliation 里已带 target_period 与票面)
    s52 = rec.get("stage52", {})
    if s52.get("available"):
        row["stage52_target"] = s52.get("target_period")
        row["stage52_main_tickets"] = [r["ticket"] for r in s52.get("main", [])]
        row["stage52_expl_tickets"] = [r["ticket"] for r in s52.get("exploration", [])]
        row["stage52_main_union"] = _tickets_union(row["stage52_main_tickets"])

    # 四线 (命盘/数据/融合/残差) pick5 + pool12
    fl = rec.get("fusion_lines", {})
    if fl.get("available"):
        for line in fl.get("lines", []):
            key = line["line"]
            row[f"line_{key}_pick5"] = line.get("pick5") or []
            row[f"line_{key}_pool12"] = line.get("pool12") or []
            row[f"line_{key}_target"] = line.get("target_period")

    # stage109 实战票: archive 报告的 current 块即本期 forward 票面
    s109_path = pdir / "stage109_purchase_strategy_synthesis_report.json"
    if s109_path.exists():
        s109 = json.loads(s109_path.read_text(encoding="utf-8"))
        cur = s109.get("current") or {}
        prim = cur.get("primary_tickets") or []
        opt = cur.get("optional_tickets") or []
        row["stage109_target"] = cur.get("period")
        if prim:
            row["stage109_primary_tickets"] = prim
            row["stage109_primary_union"] = _tickets_union(prim)
        if opt:
            row["stage109_optional_tickets"] = opt
            row["stage109_optional_union"] = _tickets_union(opt)

    return row


def main() -> int:
    rows = []
    for pdir in sorted(ARCHIVE.iterdir(), key=lambda p: p.name):
        if not (pdir.is_dir() and pdir.name.isdigit()):
            continue
        row = extract_period(pdir)
        if row is not None:
            rows.append(row)

    # 对齐审计: 来源的 target_period 必须等于本期, 否则标记 stale (不静默)
    for row in rows:
        stale = []
        for key in list(row):
            if key.endswith("_target") and row[key] and str(row[key]) != row["period"]:
                stale.append(f"{key}={row[key]}")
        row["stale_sources"] = stale

    OUT.write_text(json.dumps({"periods": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    n_res = sum(1 for r in rows if "line_residual_pick5" in r)
    n_109 = sum(1 for r in rows if "stage109_primary_tickets" in r)
    n_stale = sum(1 for r in rows if r["stale_sources"])
    print(f"[OK] {len(rows)} periods -> {OUT}")
    print(f"  residual coverage: {n_res}, stage109 coverage: {n_109}, stale-flagged: {n_stale}")
    for r in rows:
        if r["stale_sources"]:
            print(f"  STALE {r['period']}: {r['stale_sources']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
