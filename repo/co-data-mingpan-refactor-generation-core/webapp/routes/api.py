"""JSON API endpoints for the frontend (claude_方案 v7 §3.5)."""
from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import JSONResponse

from co_data_mingpan import registry

from webapp.services import (
    bets_log,
    leaderboard,
    model_state,
    prediction_loader,
    prediction_log,
    scheduler,
    worker_status,
)

router = APIRouter(prefix="/api")


@router.get("/decision")
def api_decision() -> JSONResponse:
    return JSONResponse(
        {
            "artifact": prediction_loader.latest_artifact_summary(),
            "decision": prediction_loader.load_latest_daily_decision(),
        }
    )


@router.get("/predictions")
def api_predictions(window: int = 120) -> JSONResponse:
    prediction_log.update_outcomes()
    return JSONResponse(prediction_log.list_filtered(window=window))


@router.get("/bets")
def api_bets() -> JSONResponse:
    return JSONResponse(
        {
            "rows": bets_log.list_enriched(),
            "agg": bets_log.aggregate(),
        }
    )


@router.get("/leaderboard")
def api_leaderboard(window: int = 60) -> JSONResponse:
    return JSONResponse(
        {
            "strategy": leaderboard.prediction_strategy_leaderboard(window=window),
            "policy": leaderboard.policy_aggregate(window=window),
            "users": leaderboard.user_bet_leaderboard(),
        }
    )


@router.get("/model_state")
def api_model_state() -> JSONResponse:
    return JSONResponse(
        {
            "state": model_state.view(),
            "registry_promoted": registry.load().get("promoted_by_channel", {}),
            "freshness": scheduler.check_freshness(),
        }
    )


@router.get("/freshness")
def api_freshness() -> JSONResponse:
    return JSONResponse(scheduler.check_freshness())


@router.get("/worker_status")
def api_worker_status() -> JSONResponse:
    """后台 worker 的实时状态条数据：在线/离线、当前运行任务 + 第 N/total 步进度。
    诚实暴露真实状态，无进度时只报 elapsed，不伪造百分比 (改造计划 A2)。"""
    return JSONResponse(worker_status.build_status())


@router.get("/shadow_candidates")
def api_shadow_candidates() -> JSONResponse:
    candidates = registry.list_shadow_candidates()
    out: list[dict] = []
    for c in candidates:
        try:
            gate = registry.check_promotion_gate(c["candidate_id"])
        except KeyError:
            gate = None
        out.append({"candidate": c, "gate": gate})
    return JSONResponse(out)


@router.get("/prefs")
def api_prefs() -> JSONResponse:
    return JSONResponse(scheduler.load_prefs())


@router.post("/prefs")
def api_prefs_set(
    auto_predict_on_visit: bool = Form(False),
    auto_update_on_visit: bool = Form(False),
    preferred_risk_mode: str = Form("conservative"),
) -> JSONResponse:
    if preferred_risk_mode not in ("aggressive", "conservative", "shadow"):
        raise HTTPException(status_code=400, detail="invalid preferred_risk_mode")
    prefs = {
        "auto_predict_on_visit": bool(auto_predict_on_visit),
        "auto_update_on_visit": bool(auto_update_on_visit),
        "preferred_risk_mode": preferred_risk_mode,
    }
    scheduler.save_prefs(prefs)
    return JSONResponse(prefs)
