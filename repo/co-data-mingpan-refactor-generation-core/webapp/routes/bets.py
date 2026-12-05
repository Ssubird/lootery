"""User bets page (claude_方案 v7 §3.4).

Per user 2026-05-20 requirement:
- 30 期 join window
- 必填字段：购买金额（stake）、购买时间（purchase_time）
- 状态：accepted / rejected_by_platform / not_bought（pro §11）
"""
from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from webapp.config import BET_OUTCOME_JOIN_PERIODS, TEMPLATES_DIR
from webapp.services import bets_log, i18n

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/bets", response_class=HTMLResponse)
def bets_index(request: Request) -> HTMLResponse:
    enriched = bets_log.list_enriched(window=BET_OUTCOME_JOIN_PERIODS)
    agg = bets_log.aggregate(window=BET_OUTCOME_JOIN_PERIODS)
    return templates.TemplateResponse(
        request,
        "bets.html",
        {
            "bets": enriched,
            "agg": agg,
            "window": BET_OUTCOME_JOIN_PERIODS,
            "statuses": bets_log.VALID_PURCHASE_STATUSES,
        },
    )


@router.post("/bets")
def bets_submit(
    period: str = Form(...),
    tickets: str = Form(...),
    stake_per_ticket: float = Form(2.0),
    purchase_time: str = Form(""),
    purchase_status: str = Form("accepted"),
    note: str = Form(""),
) -> RedirectResponse:
    try:
        parsed = bets_log.parse_tickets(tickets)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"tickets parse error: {exc}")
    if stake_per_ticket <= 0:
        raise HTTPException(status_code=400, detail="stake_per_ticket must be > 0")
    try:
        bets_log.append(
            period=period.strip(),
            tickets=parsed,
            purchase_time=purchase_time.strip() or None,
            purchase_status=purchase_status,
            stake_per_ticket=stake_per_ticket,
            note=note.strip(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return RedirectResponse(url="/bets", status_code=303)
