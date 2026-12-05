"""Prediction history (claude_方案 v7 §3.5)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from webapp.config import ROOT, TEMPLATES_DIR
from webapp.services import i18n, prediction_log

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)

DAILY_REPORT = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"


def _current_three_lines_for(period: str) -> list[dict] | None:
    """Return current daily three_lines pool12/pick5 only if the requested
    period matches the daily report's target period; otherwise None.
    Historical periods don't have a captured three_lines snapshot."""
    if not DAILY_REPORT.exists():
        return None
    try:
        daily = json.loads(DAILY_REPORT.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    target_period = str((daily.get("target") or {}).get("period") or "")
    if not target_period or target_period != str(period):
        return None
    lines = []
    for line in daily.get("three_lines") or []:
        lines.append({
            "key": line.get("key"),
            "label": line.get("label") or line.get("key"),
            "pool12": list(line.get("pool12") or []),
            "pick5": list(line.get("pick5") or []),
        })
    return lines or None


@router.get("/predictions", response_class=HTMLResponse)
def predictions_index(
    request: Request,
    window: int = Query(120, ge=1, le=1000),
    sort: str = Query("period_desc"),
) -> HTMLResponse:
    prediction_log.update_outcomes()
    rows = prediction_log.list_filtered(window=window, sort=sort)
    settled = [r for r in rows if r.get("actual_numbers")]
    hits = [int(r.get("main_hits") or 0) for r in settled]
    summary = {
        "rows_total": len(rows),
        "settled": len(settled),
        "hit4_plus": sum(1 for h in hits if h >= 4),
        "hit5": sum(1 for h in hits if h == 5),
        "total_net": sum(float(r.get("portfolio_net_profit") or 0) for r in settled),
    }
    return templates.TemplateResponse(
        request,
        "predictions.html",
        {
            "rows": rows,
            "summary": summary,
            "window": window,
            "sort": sort,
        },
    )


@router.get("/predictions/{period}", response_class=HTMLResponse)
def prediction_detail(request: Request, period: str) -> HTMLResponse:
    row = prediction_log.get(period)
    if row is None:
        raise HTTPException(status_code=404, detail=f"prediction not found: {period}")
    three_lines = _current_three_lines_for(period)
    return templates.TemplateResponse(
        request,
        "prediction_detail.html",
        {"row": row, "three_lines": three_lines},
    )
