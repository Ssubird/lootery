"""Analysis dashboard route."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import analysis_overview, i18n, worker_status

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/analysis", response_class=HTMLResponse)
def analysis(request: Request) -> HTMLResponse:
    response = templates.TemplateResponse(
        request,
        "analysis.html",
        {
            "overview": analysis_overview.build(),
            "worker_status": worker_status.build_status(),
            "page_kinds": [
                "analysis_one_click_refresh",
                "analysis_refresh_with_model",
                "analysis_research_refresh",
                "forward_rule_refresh",
                "full_refresh",
                "refresh_mainline_derivatives",
            ],
        },
    )
    response.headers["Cache-Control"] = "no-store"
    return response
