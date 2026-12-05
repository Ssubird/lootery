"""双色球 page view: today's anti-popularity tickets plus the drift verdict.

The page deliberately leads with the validation state, not the tickets. A multiplier is
only meaningful while the crowding model still separates crowded from uncrowded
combinations, so if ``claim.status`` is not ``active`` the page must say so before it
shows any number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "reports" / "ssq" / "plan.json"
HISTORY_PATH = ROOT / "data" / "raw" / "ssq_history.json"
HOLD_PATH = ROOT / "reports" / "ssq" / "hold.json"
MODEL_PATH = ROOT / "models" / "ssq" / "crowding_model.json"


def build() -> dict[str, Any]:
    plan = _load_plan()
    if not plan:
        return {
            "available": False,
            "plan_path": str(PLAN_PATH),
            "history_path": str(HISTORY_PATH),
            "prompt": "运行 python scripts/run_ssq_update.py --download 生成双色球方案。",
        }
    validation = plan.get("validation") or {}
    claim = plan.get("claim") or {}
    return {
        "available": True,
        "period": plan.get("last_period"),
        "date": plan.get("last_date"),
        "tickets": _group_by_rank(plan.get("tickets") or []),
        "band": plan.get("band") or [],
        "claim": claim,
        "active": claim.get("status") == "active",
        "validation": {
            "points": validation.get("points"),
            "first_period": validation.get("first_period"),
            "last_period": validation.get("last_period"),
            "rho_all": _fmt(validation.get("rho_all")),
            "rho_recent": _fmt(validation.get("rho_recent")),
            "recent_window": validation.get("recent_window"),
            "threshold": validation.get("min_usable_correlation"),
        },
        "series": _series(plan.get("validation_series") or []),
        "blue_ratio": _blue_ratio(plan.get("model") or {}),
        "hold": _hold_view(plan),
        "model": {
            "trained_periods": (plan.get("model") or {}).get("trained_periods"),
            "features": (plan.get("model") or {}).get("features") or [],
        },
    }


def _hold_view(plan: dict[str, Any]) -> dict[str, Any]:
    """The 守号 card: what is held, how it has done, and whether to keep it.

    Evaluation happens at render time against the full settled history so the card can
    never lag the numbers beside it. Any failure degrades to ``available: False`` rather
    than taking the page down.
    """
    if not HOLD_PATH.exists():
        return {"available": False, "prompt": "运行 scripts/run_ssq_update.py 建立守号记录。"}
    try:
        from co_data_mingpan.multi_lottery import ssq_crowding, ssq_hold, ssq_history

        hold = ssq_hold.load(HOLD_PATH)
        rows = ssq_history.load(HISTORY_PATH)
        evaluation = ssq_hold.evaluate_hold(hold, rows)
        model = ssq_crowding.load(MODEL_PATH) if MODEL_PATH.exists() else None
        advice = ssq_hold.advise(hold, model, evaluation) if model is not None else None
        return {
            "available": True,
            "reds": list(hold.reds),
            "blue": hold.blue,
            "start_period": hold.start_period,
            "start_date": hold.start_date,
            "reason": hold.reason,
            "red_crowd": round(hold.red_crowd, 3),
            "blue_crowd": round(hold.blue_crowd, 3),
            "periods_held": evaluation["periods_held"],
            "stake": evaluation["stake"],
            "paid": evaluation["paid"],
            "net": evaluation["net"],
            "roi": evaluation["roi"],
            "win_periods": evaluation["win_periods"],
            "best_payout": evaluation["best_payout"],
            "hit_distribution": [
                {"hits": int(k), "periods": v}
                for k, v in sorted(
                    (evaluation["hit_distribution"] or {}).items(), key=lambda item: int(item[0])
                )
            ],
            "blue_hits": evaluation["blue_hits"],
            "blue_expected": evaluation["blue_expected"],
            "recent_wins": evaluation["recent_wins"],
            "jackpot_odds": f"{evaluation['jackpot_odds']:,}",
            "twenty_year_chance": evaluation["twenty_year_chance"],
            "advice": advice,
        }
    except Exception as exc:  # noqa: BLE001 - the page must not fail on a bad hold file
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _load_plan() -> dict[str, Any]:
    if not PLAN_PATH.exists():
        return {}
    try:
        return json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):+.4f}"
    except (TypeError, ValueError):
        return "—"


def _group_by_rank(tickets: list[dict]) -> list[dict[str, Any]]:
    """Collapse the per-blue rows back into one card per red combination."""
    grouped: dict[int, dict[str, Any]] = {}
    for ticket in tickets:
        rank = int(ticket.get("rank") or 0)
        entry = grouped.setdefault(
            rank,
            {
                "rank": rank,
                "reds": ticket.get("reds") or [],
                "red_crowd": ticket.get("red_crowd"),
                "variants": [],
            },
        )
        entry["variants"].append(
            {
                "blue": ticket.get("blue"),
                "blue_crowd": ticket.get("blue_crowd"),
                "tier1": (ticket.get("payout_multiplier") or {}).get("tier1"),
                "tier2": (ticket.get("payout_multiplier") or {}).get("tier2"),
            }
        )
    return [grouped[rank] for rank in sorted(grouped)]


def _series(points: list[dict]) -> list[dict[str, Any]]:
    """The recent predicted-vs-realised crowding points, plus a coarse trend."""
    out = []
    for point in points[-60:]:
        try:
            out.append(
                {
                    "period": point.get("period"),
                    "predicted": float(point.get("predicted")),
                    "realised": float(point.get("realised")),
                }
            )
        except (TypeError, ValueError):
            continue
    if not out:
        return []
    scaled = [row["predicted"] for row in out] + [row["realised"] for row in out]
    low, high = min(scaled), max(scaled)
    span = (high - low) or 1.0
    for row in out:
        row["predicted_pct"] = round((row["predicted"] - low) / span * 100, 2)
        row["realised_pct"] = round((row["realised"] - low) / span * 100, 2)
    return out


def _blue_ratio(model: dict[str, Any]) -> list[dict[str, Any]]:
    ratios = model.get("blue_ratio") or {}
    rows = []
    for key, value in ratios.items():
        try:
            rows.append({"blue": int(key), "ratio": float(value)})
        except (TypeError, ValueError):
            continue
    rows.sort(key=lambda row: row["ratio"])
    if not rows:
        return []
    lowest = rows[0]["ratio"]
    highest = rows[-1]["ratio"]
    for row in rows:
        row["bar_pct"] = round(row["ratio"] / highest * 100, 1)
        row["payout"] = round(1.0 / row["ratio"], 3) if row["ratio"] else None
    return rows


__all__ = ["build"]
