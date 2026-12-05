"""Model lifecycle page (claude_方案 v7 §4)."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from co_data_mingpan import registry

from webapp.config import TEMPLATES_DIR
from webapp.services import i18n, model_state, task_queue, worker_status

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/model", response_class=HTMLResponse)
def model_index(request: Request) -> HTMLResponse:
    state = model_state.view()
    artifacts = registry.list_all()
    promoted_ids = registry.load().get("promoted_by_channel", {})
    by_channel: dict[str, list] = {}
    for a in artifacts:
        by_channel.setdefault(a.channel, []).append(a)
    tasks = task_queue.list_tasks(limit=20)
    shadows = registry.list_shadow_candidates()
    shadow_gates: list[dict] = []
    for c in shadows:
        try:
            gate = registry.check_promotion_gate(c["candidate_id"])
        except KeyError:
            continue
        shadow_gates.append({"candidate": c, "gate": gate})
    return templates.TemplateResponse(
        request,
        "model.html",
        {
            "model_state": state,
            "by_channel": by_channel,
            "promoted_ids": promoted_ids,
            "tasks": tasks,
            "shadow_gates": shadow_gates,
            "worker_status": worker_status.build_status(),
        },
    )
