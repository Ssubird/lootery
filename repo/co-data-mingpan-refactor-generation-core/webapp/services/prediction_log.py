"""Append-only prediction log + outcome enrichment from history."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping

from webapp.config import HISTORY_PATH, PREDICTIONS_LOG, ensure_runtime_dirs


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_history() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))


def _history_by_period() -> dict[str, list[int]]:
    return {str(r["period"]): list(r.get("numbers", [])) for r in _read_history()}


def append(decision: Mapping[str, Any]) -> None:
    """Log one prediction (snapshot of daily_decision plus our metadata)."""
    ensure_runtime_dirs()
    entry = {
        "logged_at": _utc_now_iso(),
        "period": str(decision.get("period", "")),
        "decision_time": decision.get("decision_time"),
        "abstain": bool(decision.get("abstain", False)),
        "abstain_reason": decision.get("abstain_reason"),
        "main": decision.get("main"),
        "exploration": list(decision.get("exploration", [])),
        "diagnostics": decision.get("diagnostics", {}),
        "artifact_id": decision.get("__artifact_id"),
        "source_run_id": decision.get("__run_id"),
        # Outcome fields filled in by update_outcomes() once draw is known
        "actual_numbers": None,
        "main_hits": None,
        "main_net_profit": None,
        "exploration_hits": [],
        "exploration_net_profit": [],
        "portfolio_net_profit": None,
    }
    with PREDICTIONS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _all_rows() -> list[dict[str, Any]]:
    if not PREDICTIONS_LOG.exists() or PREDICTIONS_LOG.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    with PREDICTIONS_LOG.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _latest_rows_by_period() -> list[dict[str, Any]]:
    """Return the newest logged snapshot for each prediction period.

    Refreshing the same open period is allowed to append another immutable
    snapshot, but the predictions UI promises one row per period.  Iterating in
    file order and replacing the mapping value makes the newest refresh win.
    """
    latest: dict[str, dict[str, Any]] = {}
    for row in _all_rows():
        period = str(row.get("period") or "")
        if period:
            latest[period] = row
    return list(latest.values())


def _payout(hits: int, stake: float = 10.0) -> float:
    # xuan5 payout table on stake 10 (multiplier 5):
    # hits 5 -> 50000, hits 4 -> 500, hits 3 -> 25, else 0
    table = {5: 50000, 4: 500, 3: 25}
    return float(table.get(int(hits), 0))


def _stake_per_decision(multiplier: int = 5) -> float:
    return 2.0 * multiplier


def _compute_outcome(ticket: list[int], actual: list[int]) -> tuple[int, float, float]:
    """Return (hits, payout, net_profit) for one 5-ticket on given actual draw."""
    overlap = len(set(int(n) for n in ticket) & set(int(n) for n in actual))
    stake = _stake_per_decision()
    payout = _payout(overlap, stake=stake)
    return overlap, payout, payout - stake


def update_outcomes() -> int:
    """For any predictions whose period has been drawn, compute outcomes and
    rewrite the log. Returns number of rows updated."""
    rows = _all_rows()
    history = _history_by_period()
    updated = 0
    for r in rows:
        if r.get("actual_numbers"):
            continue
        period = str(r.get("period", ""))
        actual = history.get(period)
        if not actual:
            continue
        r["actual_numbers"] = list(actual)
        if r.get("main") and isinstance(r["main"].get("ticket"), list):
            hits, payout, net = _compute_outcome(r["main"]["ticket"], actual)
            r["main_hits"] = hits
            r["main_net_profit"] = net
        else:
            r["main_hits"] = None
            r["main_net_profit"] = None
        exp_hits = []
        exp_nets = []
        for e in r.get("exploration", []) or []:
            t = e.get("ticket") if isinstance(e, dict) else None
            if t:
                hits, _, net = _compute_outcome(t, actual)
                exp_hits.append(hits)
                exp_nets.append(net)
        r["exploration_hits"] = exp_hits
        r["exploration_net_profit"] = exp_nets
        nets = [r.get("main_net_profit") or 0.0] + exp_nets
        r["portfolio_net_profit"] = sum(nets)
        updated += 1
    if updated:
        with PREDICTIONS_LOG.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return updated


def recent(limit: int = 20) -> list[dict[str, Any]]:
    """Most recent N unique prediction periods (newest snapshot wins)."""
    rows = _latest_rows_by_period()
    rows.sort(key=lambda r: int(r.get("period") or 0), reverse=True)
    return rows[: int(limit)]


def list_filtered(window: int = 120, sort: str = "period_desc") -> list[dict[str, Any]]:
    rows = _latest_rows_by_period()
    rows.sort(key=lambda r: int(r.get("period") or 0), reverse=(sort == "period_desc"))
    if window > 0:
        rows = rows[: int(window)] if sort == "period_desc" else rows[-int(window):]
    return rows


def get(period: str) -> dict[str, Any] | None:
    wanted = str(period)
    for row in reversed(_all_rows()):
        if str(row.get("period")) == wanted:
            return row
    return None
