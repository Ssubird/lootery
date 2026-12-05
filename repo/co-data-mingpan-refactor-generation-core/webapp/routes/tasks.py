"""Task queue endpoints (claude_方案 v7 §3.2)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import i18n, task_queue, worker_status

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.post("/tasks/enqueue")
def tasks_enqueue(kind: str = Form(...)) -> RedirectResponse:
    if kind not in task_queue.TASK_KINDS:
        raise HTTPException(status_code=400, detail=f"unknown kind: {kind!r}")
    # De-dup user-triggered enqueues: a single-worker queue runs one task at a
    # time, so a second click on the same action reuses the in-flight task rather
    # than piling up a duplicate the user then cannot cancel (改造计划 ① A).
    try:
        task = task_queue.enqueue(kind, dedupe=True)
    except task_queue.DuplicateTaskError as dup:
        return RedirectResponse(url=f"/tasks/{dup.existing.task_id}/view", status_code=303)
    return RedirectResponse(url=f"/tasks/{task.task_id}/view", status_code=303)


@router.post("/tasks/{task_id}/cancel")
def tasks_cancel(task_id: str) -> RedirectResponse:
    """Cancel a PENDING task (subprocess not yet started). Running tasks cannot be
    cancelled here — that needs process-group kill (改造计划 ① 选项 D, out of scope)."""
    try:
        task_queue.cancel_pending(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return RedirectResponse(url=f"/tasks/{task_id}/view", status_code=303)


@router.get("/tasks")
def tasks_list(state: str | None = None, limit: int = 50) -> JSONResponse:
    rows = task_queue.list_tasks(state=state, limit=limit)
    return JSONResponse([t.to_dict() for t in rows])


@router.get("/tasks/{task_id}")
def tasks_get(task_id: str) -> JSONResponse:
    task = task_queue.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"task not found: {task_id}")
    return JSONResponse(task.to_dict())


@router.get("/tasks/{task_id}/view", response_class=HTMLResponse)
def tasks_view(request: Request, task_id: str) -> HTMLResponse:
    task = task_queue.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"task not found: {task_id}")
    task_dict = task.to_dict()
    products = _list_output_products(task.output_dir)
    active = task.state in {"pending", "running"}
    progress = worker_status.read_task_progress(task.output_dir) if active else None
    refresh_audit = _read_refresh_audit(task)
    response = templates.TemplateResponse(
        request,
        "task_detail.html",
        {
            "task": task_dict,
            "products": products,
            "active": active,
            "progress": progress,
            "refresh_audit": refresh_audit,
        },
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def _read_refresh_audit(task: task_queue.Task) -> dict | None:
    if task.state != "success" or not task.output_dir:
        return None
    output_dir = Path(task.output_dir)
    candidates = (
        output_dir / "pipeline_summary.json",
        output_dir / "_full_refresh" / "pipeline_summary.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        audit = payload.get("refresh_audit") if isinstance(payload, dict) else None
        if isinstance(audit, dict):
            return audit
    return None


def _list_output_products(output_dir: str | None) -> list[dict[str, str]]:
    """Enumerate files under output_dir for quick links."""
    if not output_dir:
        return []
    path = Path(output_dir)
    if not path.exists():
        return []
    out: list[dict[str, str]] = []
    for p in sorted(path.glob("*")):
        if p.is_file():
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            out.append({"name": p.name, "size": str(size), "path": str(p)})
    return out
