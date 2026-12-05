"""Reconciliation history page — show cross-period draw vs prediction outcomes."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import i18n, reconciliation_overview

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/reconciliation", response_class=HTMLResponse)
def reconciliation_page(request: Request) -> HTMLResponse:
    latest = reconciliation_overview.latest_reconciliation()
    history = reconciliation_overview.history_log(limit=60)
    return templates.TemplateResponse(
        request,
        "reconciliation.html",
        {
            "latest": latest,
            "history": history,
        },
    )
