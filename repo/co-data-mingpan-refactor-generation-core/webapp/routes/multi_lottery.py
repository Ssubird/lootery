"""Multi-lottery honest wheeling/fushi/dantuo page route.

读-only 诚实档案：双色球/3D/七乐彩/大乐透/排列三/排列五 在真实开奖上的确定性
投注结构回测（缩水/复式/胆拖）。不预测号码，整体期望为负——见页面顶部声明。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import i18n, multi_lottery_overview

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals.update(term=i18n.term, tcn=i18n.tcn, ttip=i18n.ttip)


@router.get("/multi_lottery", response_class=HTMLResponse)
def multi_lottery_page(request: Request) -> HTMLResponse:
    overview = multi_lottery_overview.build_multi_lottery_overview()
    return templates.TemplateResponse(
        request,
        "multi_lottery.html",
        {"overview": overview},
    )


@router.get("/multi_lottery/ssq", response_class=HTMLResponse)
def ssq_detail_page(request: Request) -> HTMLResponse:
    overview = multi_lottery_overview.build_lottery_detail("ssq")
    return templates.TemplateResponse(
        request,
        "lottery_detail.html",
        {"overview": overview},
    )


@router.get("/multi_lottery/3d", response_class=HTMLResponse)
def digit3_detail_page(request: Request) -> HTMLResponse:
    overview = multi_lottery_overview.build_lottery_detail("3d")
    return templates.TemplateResponse(
        request,
        "lottery_detail.html",
        {"overview": overview},
    )


@router.get("/multi_lottery/sh15x5", response_class=HTMLResponse)
def sh15x5_detail_page(request: Request) -> HTMLResponse:
    overview = multi_lottery_overview.build_lottery_detail("sh15x5")
    return templates.TemplateResponse(
        request,
        "lottery_detail.html",
        {"overview": overview},
    )
