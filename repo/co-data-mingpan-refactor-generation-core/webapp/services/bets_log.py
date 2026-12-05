"""User bet log + outcome enrichment (claude_方案 v7 §3.4, pro §11).

Schema (per user 2026-05-20 requirement):
  bet_id, period, tickets, stake_per_ticket, total_stake,
  purchase_time (user input), purchase_status (accepted | rejected_by_platform | not_bought),
  note, submitted_at

Join with last 30 periods of draws (BET_OUTCOME_JOIN_PERIODS) to compute
hits / payout / net_profit and aggregate user spending.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from webapp.config import (
    BET_OUTCOME_JOIN_PERIODS,
    HISTORY_PATH,
    USER_BETS_LOG,
    ensure_runtime_dirs,
)

XUAN5_PAYOUT = {5: 50000, 4: 500, 3: 25}
DEFAULT_STAKE_PER_TICKET = 2.0
VALID_PURCHASE_STATUSES = ("accepted", "rejected_by_platform", "not_bought")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Bet:
    bet_id: str
    period: str
    tickets: tuple[tuple[int, ...], ...]
    stake_per_ticket: float
    total_stake: float
    purchase_time: str
    purchase_status: str
    note: str
    submitted_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bet_id": self.bet_id,
            "period": self.period,
            "tickets": [list(t) for t in self.tickets],
            "stake_per_ticket": self.stake_per_ticket,
            "total_stake": self.total_stake,
            "purchase_time": self.purchase_time,
            "purchase_status": self.purchase_status,
            "note": self.note,
            "submitted_at": self.submitted_at,
        }


def parse_tickets(raw: str) -> tuple[tuple[int, ...], ...]:
    """Parse `01 02 03 04 05; 06 07 08 09 10` or one-line space-separated.

    Each ticket must have exactly 5 distinct integers in [1,80].
    """
    if not raw or not raw.strip():
        raise ValueError("empty tickets")
    tickets: list[tuple[int, ...]] = []
    for chunk in re.split(r"[;\n]+", raw):
        chunk = chunk.strip()
        if not chunk:
            continue
        nums = [int(x) for x in re.findall(r"\d+", chunk)]
        if len(nums) != 5:
            raise ValueError(f"ticket must have 5 numbers, got {len(nums)}: {chunk!r}")
        if len(set(nums)) != 5:
            raise ValueError(f"ticket has duplicates: {chunk!r}")
        for n in nums:
            if not (1 <= n <= 80):
                raise ValueError(f"number {n} out of range [1,80]")
        tickets.append(tuple(sorted(nums)))
    if not tickets:
        raise ValueError("no valid tickets parsed")
    return tuple(tickets)


def append(
    period: str,
    tickets: tuple[tuple[int, ...], ...],
    *,
    purchase_time: str | None = None,
    purchase_status: str = "accepted",
    stake_per_ticket: float = DEFAULT_STAKE_PER_TICKET,
    note: str = "",
) -> Bet:
    ensure_runtime_dirs()
    if purchase_status not in VALID_PURCHASE_STATUSES:
        raise ValueError(
            f"purchase_status must be in {VALID_PURCHASE_STATUSES}, got {purchase_status!r}"
        )
    bet = Bet(
        bet_id=uuid.uuid4().hex[:8],
        period=str(period),
        tickets=tuple(tuple(int(n) for n in t) for t in tickets),
        stake_per_ticket=float(stake_per_ticket),
        total_stake=float(stake_per_ticket) * len(tickets),
        purchase_time=purchase_time or _utc_now_iso(),
        purchase_status=purchase_status,
        note=note,
        submitted_at=_utc_now_iso(),
    )
    with USER_BETS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bet.to_dict(), ensure_ascii=False) + "\n")
    return bet


def _all_bets() -> list[dict[str, Any]]:
    if not USER_BETS_LOG.exists() or USER_BETS_LOG.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    with USER_BETS_LOG.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_history() -> dict[str, list[int]]:
    if not HISTORY_PATH.exists():
        return {}
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return {str(r["period"]): list(r.get("numbers", [])) for r in rows}


def _ticket_outcome(ticket: list[int], actual: list[int], stake: float) -> dict[str, Any]:
    overlap = len(set(int(n) for n in ticket) & set(int(n) for n in actual))
    payout = float(XUAN5_PAYOUT.get(overlap, 0))
    return {
        "ticket": list(ticket),
        "hits": overlap,
        "payout": payout,
        "net_profit": payout - stake,
    }


def _enrich_one(bet: dict[str, Any], actual: list[int] | None) -> dict[str, Any]:
    if not actual:
        return {**bet, "actual_numbers": None, "tickets_outcome": [], "net_profit": None}
    stake = float(bet.get("stake_per_ticket", DEFAULT_STAKE_PER_TICKET))
    outcomes = [_ticket_outcome(t, actual, stake) for t in bet.get("tickets", [])]
    total_payout = sum(o["payout"] for o in outcomes)
    net_profit = total_payout - float(bet.get("total_stake", 0))
    return {
        **bet,
        "actual_numbers": list(actual),
        "tickets_outcome": outcomes,
        "total_payout": total_payout,
        "net_profit": net_profit,
        "hit5_count": sum(1 for o in outcomes if o["hits"] == 5),
        "hit4_count": sum(1 for o in outcomes if o["hits"] == 4),
        "hit3_count": sum(1 for o in outcomes if o["hits"] == 3),
    }


def list_enriched(window: int = BET_OUTCOME_JOIN_PERIODS) -> list[dict[str, Any]]:
    """Return all bets, enriched if their period has been drawn within `window`
    most recent draws (default 30, per user spec)."""
    bets = _all_bets()
    bets.sort(key=lambda b: (str(b.get("period") or ""), b.get("submitted_at") or ""), reverse=True)
    history = _read_history()
    recent_periods = set(
        sorted(history.keys(), key=lambda p: int(p), reverse=True)[: int(window)]
    )
    enriched: list[dict[str, Any]] = []
    for b in bets:
        actual = history.get(str(b.get("period"))) if str(b.get("period")) in recent_periods else None
        enriched.append(_enrich_one(b, actual))
    return enriched


def aggregate(window: int = BET_OUTCOME_JOIN_PERIODS) -> dict[str, Any]:
    """Compute user spending aggregate stats over last `window` periods (default 30).

    Only counts bets where purchase_status == 'accepted'."""
    enriched = list_enriched(window=window)
    accepted = [b for b in enriched if b.get("purchase_status") == "accepted"]
    total_stake = sum(float(b.get("total_stake") or 0) for b in accepted)
    settled = [b for b in accepted if b.get("actual_numbers")]
    total_payout = sum(float(b.get("total_payout") or 0) for b in settled)
    settled_stake = sum(float(b.get("total_stake") or 0) for b in settled)
    net_profit = total_payout - settled_stake
    roi = (net_profit / settled_stake) if settled_stake > 0 else None
    hit5 = sum(int(b.get("hit5_count") or 0) for b in settled)
    hit4 = sum(int(b.get("hit4_count") or 0) for b in settled)
    hit3 = sum(int(b.get("hit3_count") or 0) for b in settled)
    return {
        "window_periods": int(window),
        "bets_total": len(accepted),
        "bets_settled": len(settled),
        "total_stake": total_stake,
        "settled_stake": settled_stake,
        "total_payout": total_payout,
        "net_profit": net_profit,
        "roi": roi,
        "hit5_count": hit5,
        "hit4_count": hit4,
        "hit3_count": hit3,
    }


def get(bet_id: str) -> dict[str, Any] | None:
    for b in _all_bets():
        if str(b.get("bet_id")) == str(bet_id):
            return b
    return None
