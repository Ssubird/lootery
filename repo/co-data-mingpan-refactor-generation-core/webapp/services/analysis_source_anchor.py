"""Source-anchor pipeline view model."""
from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from webapp.config import ROOT

REPORT_DIR = ROOT / "reports" / "source_anchor_pipeline"
REPORT_PATH = REPORT_DIR / "source_anchor_pipeline.json"
MD_PATH = REPORT_DIR / "source_anchor_pipeline.md"
SCRIPT_PATH = ROOT / "scripts" / "run_source_anchor_pipeline.py"
LEGACY_REPORT_PATH = (
    ROOT / "reports" / "stage191_root_anchor_backbone_lab" / "stage191_root_anchor_backbone_lab.json"
)
DISPLAY_VARIANTS = (
    "anchor_source",
    "upstream_anchor_rows",
    "root_anchor_cold50",
    "root_anchor_neighbor",
)
VARIANT_LABELS = {
    "anchor_source": "只改验证器锚点",
    "upstream_anchor_rows": "上游策略行锚点",
    "root_anchor_cold50": "源头 cold50",
    "root_anchor_neighbor": "源头邻号",
}


def build() -> dict[str, Any]:
    report_path, historical = _report_source()
    if report_path is None:
        return {"exists": False, "path": _relative(REPORT_PATH), "script": _relative(SCRIPT_PATH)}
    payload = json.loads(report_path.read_text(encoding="utf-8-sig"))
    return view_model(payload, report_path=report_path, historical=historical)


def view_model(
    payload: dict[str, Any],
    *,
    report_path: Path = REPORT_PATH,
    historical: bool = False,
) -> dict[str, Any]:
    summary = payload.get("summary") or {}
    current = payload.get("current") or {}
    winner = str(summary.get("winner") or "")
    return {
        "exists": True,
        "generated_at": payload.get("generated_at") or "",
        "updated_at": _mtime(report_path),
        "runtime_seconds": payload.get("runtime_seconds"),
        "path": _relative(report_path),
        "md_path": _relative(MD_PATH),
        "script": _relative(SCRIPT_PATH),
        "historical": historical,
        "scope": payload.get("data_scope") or {},
        "winner": winner,
        "winner_label": VARIANT_LABELS.get(winner, winner),
        "cards": variant_cards(summary),
        "window_summary": window_summary(payload.get("rows") or []),
        "current": current_view(current, winner),
        "metric_definitions": metric_definitions(),
        "profile_weights": (payload.get("architecture") or {}).get("profile_weights") or {},
    }


def _report_source() -> tuple[Path | None, bool]:
    if REPORT_PATH.is_file():
        return REPORT_PATH, False
    if LEGACY_REPORT_PATH.is_file():
        return LEGACY_REPORT_PATH, True
    return None, False


def variant_cards(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    winner = str(summary.get("winner") or "")
    for variant in DISPLAY_VARIANTS:
        metric = summary.get(variant) or {}
        rows.append({
            "variant": variant,
            "label": VARIANT_LABELS.get(variant, variant),
            "winner": variant == winner,
            "n": int(metric.get("n") or 0),
            "main1_anchor_avg": _float(metric.get("main1_anchor_avg")),
            "best_anchor_avg": _float(metric.get("best_anchor_avg")),
            "avg_anchor_ticket_avg": _float(metric.get("avg_anchor_ticket_avg")),
            "main1_direct_avg": _float(metric.get("main1_direct_avg")),
            "last6_best_anchor": metric.get("last6_best_anchor") or [],
        })
    return rows


def window_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    targets = sorted({str(row.get("target") or "") for row in rows if row.get("target")}, key=int)
    output = []
    for window in (8, 12, 20, 37):
        if len(targets) < window:
            continue
        target_set = set(targets[-window:])
        cards = [window_variant(row_list(rows, target_set, variant), variant) for variant in DISPLAY_VARIANTS]
        winner = max(cards, key=lambda row: row["best_anchor_avg"]) if cards else {}
        output.append({"window": window, "targets": [targets[-window], targets[-1]], "winner": winner, "cards": cards})
    return output


def row_list(rows: list[dict[str, Any]], target_set: set[str], variant: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("target") or "") in target_set and row.get("variant") == variant]


def window_variant(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    return {
        "variant": variant,
        "label": VARIANT_LABELS.get(variant, variant),
        "main1_anchor_avg": _avg(rows, "main1_anchor_hits"),
        "best_anchor_avg": _avg(rows, "best_anchor_hits"),
        "avg_anchor_ticket_avg": _avg(rows, "avg_anchor_hits"),
        "main1_direct_avg": _avg(rows, "main1_direct_hits"),
    }


def current_view(current: dict[str, Any], winner: str) -> dict[str, Any]:
    rows = []
    for variant in DISPLAY_VARIANTS:
        item = current.get(variant) or {}
        rows.append({
            "variant": variant,
            "label": VARIANT_LABELS.get(variant, variant),
            "winner": variant == winner,
            "main1_copy": item.get("main1_copy") or "",
            "main1_band_copy": item.get("main1_band_copy") or "",
            "main_tickets_copy": item.get("main_tickets_copy") or [],
        })
    return {
        "target": current.get("target") or "",
        "base_stamp": current.get("base_stamp") or "",
        "base_cutoff": current.get("base_cutoff") or "",
        "rows": rows,
    }


def metric_definitions() -> list[dict[str, str]]:
    return [
        {"key": "main1 anchor", "text": "只看第1张主推，号码按 n-1/n/n+1 扩成锚点带后的平均命中。"},
        {"key": "best anchor", "text": "每期5张主推里事后锚点命中最高的一张；这是选号前可用作上限参考的主指标。"},
        {"key": "avg anchor", "text": "5张主推的平均锚点命中，越高说明整组票不是只靠单张偶然爆发。"},
        {"key": "main1 direct", "text": "第1张主推直接命中的平均值，不含邻号；用来防止锚点规则只会擦边不进球。"},
    ]


def _float(value: Any) -> float:
    return float(value or 0.0)


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 6) if rows else 0.0


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
