"""Auto-trigger logic for predictions (claude_方案 v7 §3, Phase B).

MVP: read user prefs to decide whether predict/data_update should be auto-enqueued
when the user visits the dashboard. Avoid duplicate enqueueing within a window.

Also exposes ``check_freshness`` so the dashboard / API can report which tiers
are past their refresh cadence (T1 every visit, T2 hourly, T3 monthly).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from webapp.config import RUNTIME_DIR, USER_PREFS, ensure_runtime_dirs
from webapp.services import model_state

AUTO_PREDICT_KEY = "auto_predict_on_visit"
AUTO_UPDATE_KEY = "auto_update_on_visit"
LAST_TRIGGER_FILE = RUNTIME_DIR / "scheduler_state.json"
DEFAULT_MIN_INTERVAL_SEC = 600  # 10 minutes

# 用户 2026-05-31 决定：打开页面不再自动入队任何刷新任务（visit 自动追平已撤销）。
# 根因——auto_enqueue_on_visit 在每次访问首页时自动入队 data_update，worker 立刻
# 捡起转 running，而 running 任务无法取消（process-kill out of scope），于是表现为
# 『一启动就自动刷新、卡着、还取消不了』。数据刷新统一走『一键全更新』按钮
# （kind=full_refresh，其 pipeline 第 1 步即 data_update）。两个 pref 默认都关；
# 仅保留 prefs/freshness 机制供其它页面查询新鲜度，不再驱动任何自动入队。
_DEFAULT_PREFS = {
    AUTO_PREDICT_KEY: False,
    AUTO_UPDATE_KEY: False,
    "preferred_risk_mode": "conservative",
}

TIER_CADENCE_SEC = {
    "T1": 60 * 60,            # hourly inference / Stage40
    "T2": 24 * 60 * 60,       # daily verifier refit
    "T3": 30 * 24 * 60 * 60,  # monthly backbone health
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _now_ts() -> float:
    return datetime.now(timezone.utc).timestamp()


def load_prefs() -> dict[str, Any]:
    ensure_runtime_dirs()
    if not USER_PREFS.exists():
        return dict(_DEFAULT_PREFS)
    try:
        return json.loads(USER_PREFS.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_prefs(prefs: dict[str, Any]) -> None:
    ensure_runtime_dirs()
    USER_PREFS.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_trigger_state() -> dict[str, float]:
    if not LAST_TRIGGER_FILE.exists():
        return {}
    try:
        return json.loads(LAST_TRIGGER_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_trigger_state(state: dict[str, float]) -> None:
    LAST_TRIGGER_FILE.write_text(json.dumps(state), encoding="utf-8")


def should_trigger(kind: str, min_interval_sec: int = DEFAULT_MIN_INTERVAL_SEC) -> bool:
    """Return True if `kind` has not been triggered within last `min_interval_sec`."""
    state = _load_trigger_state()
    last = float(state.get(kind, 0))
    return (_now_ts() - last) >= min_interval_sec


def mark_triggered(kind: str) -> None:
    state = _load_trigger_state()
    state[kind] = _now_ts()
    _save_trigger_state(state)


def check_freshness() -> dict[str, dict[str, Any]]:
    """For each tier, compute whether last run is older than its cadence.

    Returns dict keyed by tier with shape::

        {"last_run_at": iso, "stale": bool, "stale_for_sec": float, "cadence_sec": int}
    """
    state = model_state.load()
    now_ts = _now_ts()
    out: dict[str, dict[str, Any]] = {}
    for tier, info in state["tiers"].items():
        cadence = TIER_CADENCE_SEC.get(tier, 0)
        last_iso = info.get("last_run_at")
        if not last_iso:
            out[tier] = {
                "last_run_at": None,
                "stale": True,
                "stale_for_sec": None,
                "cadence_sec": cadence,
            }
            continue
        try:
            last_dt = datetime.fromisoformat(last_iso)
        except ValueError:
            out[tier] = {
                "last_run_at": last_iso,
                "stale": True,
                "stale_for_sec": None,
                "cadence_sec": cadence,
            }
            continue
        last_ts = last_dt.timestamp()
        age = now_ts - last_ts
        out[tier] = {
            "last_run_at": last_iso,
            "stale": age >= cadence if cadence > 0 else False,
            "stale_for_sec": max(0.0, age - cadence) if cadence > 0 else 0.0,
            "cadence_sec": cadence,
        }
    return out
