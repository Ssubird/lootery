"""Stage140 forward rule pipeline page."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import (
    forward_rule_pipeline_overview,
    hot_pool_rule_distillation_overview,
    i18n,
    repeat_offset_rule_overview,
    rolling_overfit_rule_overview,
    task_queue,
    worker_status,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/forward_rule_pipeline", response_class=HTMLResponse)
def forward_rule_pipeline(request: Request, updated: bool = False, rolling_updated: bool = False) -> HTMLResponse:
    overview = forward_rule_pipeline_overview.build()
    rolling = rolling_overfit_rule_overview.build()
    hot_rule = hot_pool_rule_distillation_overview.build()
    repeat_offset = repeat_offset_rule_overview.build()
    return templates.TemplateResponse(
        request,
        "forward_rule_pipeline.html",
        {
            "overview": overview,
            "rolling": rolling,
            "hot_rule": hot_rule,
            "repeat_offset": repeat_offset,
            "updated": updated,
            "rolling_updated": rolling_updated,
            "update_error": "",
            "rolling_update_error": "",
            "worker_status": worker_status.build_status(),
            "page_kinds": ["forward_rule_refresh"],
        },
    )


@router.post("/forward_rule_pipeline/update", response_class=HTMLResponse)
def update_forward_rule_pipeline(request: Request) -> Response:
    try:
        forward_rule_pipeline_overview.run_update()
    except Exception as exc:
        overview = forward_rule_pipeline_overview.build()
        rolling = rolling_overfit_rule_overview.build()
        hot_rule = hot_pool_rule_distillation_overview.build()
        repeat_offset = repeat_offset_rule_overview.build()
        return templates.TemplateResponse(
            request,
            "forward_rule_pipeline.html",
            {
                "overview": overview,
                "rolling": rolling,
                "hot_rule": hot_rule,
                "repeat_offset": repeat_offset,
                "updated": False,
                "rolling_updated": False,
                "update_error": str(exc),
                "rolling_update_error": "",
                "worker_status": worker_status.build_status(),
                "page_kinds": ["forward_rule_refresh"],
            },
            status_code=500,
        )
    return RedirectResponse(url="/forward_rule_pipeline?updated=1", status_code=303)


@router.post("/forward_rule_pipeline/rolling_update", response_class=HTMLResponse)
def update_rolling_overfit_rule() -> Response:
    try:
        task = task_queue.enqueue("forward_rule_refresh", dedupe=True)
    except task_queue.DuplicateTaskError as dup:
        task = dup.existing
    return RedirectResponse(url=f"/tasks/{task.task_id}/view", status_code=303)
