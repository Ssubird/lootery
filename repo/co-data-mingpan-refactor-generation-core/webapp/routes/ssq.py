"""双色球 anti-popularity page route."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import i18n, ssq_overview

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/ssq", response_class=HTMLResponse)
def ssq_page(request: Request) -> HTMLResponse:
    response = templates.TemplateResponse(
        request,
        "ssq.html",
        {"overview": ssq_overview.build()},
    )
    response.headers["Cache-Control"] = "no-store"
    return response
