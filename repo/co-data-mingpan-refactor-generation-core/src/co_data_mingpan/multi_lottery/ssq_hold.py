"""双色球 守号 tracking: hold one ticket, and only ever change it for one reason.

守号 is the operator's habit, and the research (``analysis/ssq/s10``) settles what it can
and cannot do:

* **It cannot change the odds.** Holding one ticket for N periods gives
  ``1 - (1-p)^N``; buying N distinct tickets in one period gives ``N*p``. For N = 20 000
  the two differ by 6e-7 in absolute probability. 守号 is not a way to win more often.
* **It cannot make a number "due".** Measured hazard over 3 519 draws: a number absent
  for 30+ draws appears at 0.1870 per draw versus 0.1825 for one absent 0-4 draws --
  indistinguishable from the 6/33 = 0.1818 baseline. The gambler's fallacy has no
  support in the data.
* **It DOES lock in a share.** The combination's crowding multiplier is a property of
  the combination, so holding a cold one collects that multiplier on every pari-mutuel
  win, forever. Holding a birthday-shaped one pays the penalty forever.

Therefore this module tracks a hold and gives exactly one recommendation: keep it, or
switch -- and the only admissible reason to switch is that the model now scores the held
combination as crowded. "It hasn't come out yet" is never a reason, because the draw does
not remember.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Sequence

from . import ssq_crowding

RED_COMBOS = math.comb(33, 6)
TOTAL_OUTCOMES = RED_COMBOS * 16
TIER3, TIER4, TIER5, TIER6 = 3000.0, 200.0, 10.0, 5.0
TICKET_COST = 2.0
# If the model's crowding multiplier for the held combination exceeds this, the ticket
# has lost the property it was chosen for and switching is justified.
CROWD_ABANDON_THRESHOLD = 1.0


def payout_for(reds: Sequence[int], blue: int, row: dict) -> float:
    """The actual prize this ticket receives in this draw, pari-mutuel included."""
    hits = len(set(int(r) for r in reds) & set(row["reds"]))
    blue_hit = int(blue) == row["blue"]
    if hits == 6:
        return float(row["tiers"][0]["prize"] if blue_hit else row["tiers"][1]["prize"])
    if hits == 5 and blue_hit:
        return TIER3
    if hits == 5 or (hits == 4 and blue_hit):
        return TIER4
    if hits == 4 or (hits == 3 and blue_hit):
        return TIER5
    if blue_hit:
        return TIER6
    return 0.0


@dataclass
class HoldTicket:
    """A ticket the operator intends to hold, plus the reason it was chosen."""

    reds: tuple[int, ...]
    blue: int
    start_period: str
    start_date: str
    red_crowd: float
    blue_crowd: float
    reason: str = ""
    history: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "reds": list(self.reds),
            "blue": self.blue,
            "start_period": self.start_period,
            "start_date": self.start_date,
            "red_crowd": round(self.red_crowd, 6),
            "blue_crowd": round(self.blue_crowd, 6),
            "reason": self.reason,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "HoldTicket":
        reds = tuple(int(v) for v in payload["reds"])
        return cls(
            reds=reds,
            blue=int(payload["blue"]),
            start_period=str(payload["start_period"]),
            start_date=str(payload.get("start_date") or ""),
            red_crowd=float(payload.get("red_crowd") or 1.0),
            blue_crowd=float(payload.get("blue_crowd") or 1.0),
            reason=str(payload.get("reason") or ""),
            history=list(payload.get("history") or []),
        )


def create_hold(
    rows: Sequence[dict],
    model: ssq_crowding.CrowdingModel,
    *,
    reason: str = "",
) -> HoldTicket:
    """Pick the cold ticket to start holding, anchored to the latest settled period."""
    ordered = sorted(rows, key=lambda row: int(row["period"]))
    if not ordered:
        raise ValueError("cannot create a hold without history")
    last = ordered[-1]
    try:
        picks = ssq_crowding.least_crowded_ticket(model, candidate_count=1, blue_candidates=1)
    except ValueError:
        picks = ssq_crowding.least_crowded_ticket(
            model, candidate_count=1, blue_candidates=1, crowd_band=None
        )
    pick = picks[0]
    return HoldTicket(
        reds=tuple(int(v) for v in pick["reds"]),
        blue=int(pick["blue"]),
        start_period=str(last["period"]),
        start_date=str(last.get("date") or ""),
        red_crowd=float(pick["red_crowd"]),
        blue_crowd=float(pick["blue_crowd"]),
        reason=reason
        or (
            f"红球拥挤 {pick['red_crowd']:.3f}x、蓝球拥挤 {pick['blue_crowd']:.3f}x，"
            "均取自已验证区间；守号锁住的正是这个份额。"
        ),
    )


def evaluate_hold(hold: HoldTicket, rows: Sequence[dict]) -> dict[str, object]:
    """Score the hold against every settled period since it started."""
    ordered = sorted(rows, key=lambda row: int(row["period"]))
    settled = [row for row in ordered if int(row["period"]) > int(hold.start_period)]
    paid = 0.0
    stake = 0.0
    wins: list[dict] = []
    hit_counts = {hits: 0 for hits in range(7)}
    blue_hits = 0
    for row in settled:
        payout = payout_for(hold.reds, hold.blue, row)
        stake += TICKET_COST
        paid += payout
        hits = len(set(hold.reds) & set(row["reds"]))
        hit_counts[hits] = hit_counts.get(hits, 0) + 1
        if hold.blue == row["blue"]:
            blue_hits += 1
        if payout > 0:
            wins.append({"period": row["period"], "hits": hits, "payout": round(payout, 2)})
    periods = len(settled)
    expected_blue = periods / 16.0
    return {
        "periods_held": periods,
        "stake": round(stake, 2),
        "paid": round(paid, 2),
        "net": round(paid - stake, 2),
        "roi": round(paid / stake - 1, 6) if stake else None,
        "win_periods": len(wins),
        "best_payout": max((w["payout"] for w in wins), default=0.0),
        "recent_wins": wins[-8:],
        "hit_distribution": {str(k): v for k, v in sorted(hit_counts.items())},
        "blue_hits": blue_hits,
        "blue_expected": round(expected_blue, 2),
        "jackpot_odds": TOTAL_OUTCOMES,
        # The honest framing of "how much longer": the probability is memoryless, so the
        # remaining chance depends only on how many more periods you intend to play.
        "per_period_odds": f"1/{TOTAL_OUTCOMES:,}",
        "twenty_year_chance": 1 - (1 - 1 / TOTAL_OUTCOMES) ** 3000,
    }


def advise(
    hold: HoldTicket,
    model: ssq_crowding.CrowdingModel,
    evaluation: dict[str, object],
) -> dict[str, object]:
    """Keep or switch -- decided only by whether the combination is still cold.

    The elaboration deliberately refuses to use waiting time as evidence. A held ticket
    that has not hit in 900 periods is in exactly the same position as one that has not
    hit in 9, which is the whole point of the hazard measurement.
    """
    current_red = model.crowd_multiplier(hold.reds)
    current_blue = model.blue_multiplier(hold.blue)
    still_cold = current_red <= CROWD_ABANDON_THRESHOLD
    if still_cold:
        return {
            "action": "keep",
            "status": "cold",
            "current_red_crowd": round(current_red, 6),
            "current_blue_crowd": round(current_blue, 6),
            "text": (
                f"继续守。当前拥挤度 红 {current_red:.3f}x / 蓝 {current_blue:.3f}x，"
                f"仍在平均以下，份额优势未失效。已守 {evaluation['periods_held']} 期，"
                "中与不中与已守多久无关。"
            ),
        }
    return {
        "action": "switch",
        "status": "crowded",
        "current_red_crowd": round(current_red, 6),
        "current_blue_crowd": round(current_blue, 6),
        "text": (
            f"建议换号。当前拥挤度 红 {current_red:.3f}x 已高于平均 {CROWD_ABANDON_THRESHOLD:.2f}，"
            "这注原有的份额优势消失——这是换号的唯一正当理由，与「一直没中」无关。"
        ),
    }


def switch_hold(
    hold: HoldTicket,
    rows: Sequence[dict],
    model: ssq_crowding.CrowdingModel,
    *,
    reason: str,
) -> HoldTicket:
    """Replace the held ticket, archiving the old one and why it was dropped.

    Switching is legitimate and expected -- 守号 is not a vow. What the archive records is
    the *reason*, because only one reason is admissible: the old combination stopped being
    cold. "It has not come out yet" is not a reason and must never appear here, which is
    why the reason is required rather than defaulted.
    """
    if not reason or not reason.strip():
        raise ValueError("a switch must record why the previous ticket was dropped")
    evaluation = evaluate_hold(hold, rows)
    archived = {
        "reds": list(hold.reds),
        "blue": hold.blue,
        "start_period": hold.start_period,
        "end_period": str(rows[-1]["period"]) if rows else hold.start_period,
        "periods_held": evaluation["periods_held"],
        "stake": evaluation["stake"],
        "paid": evaluation["paid"],
        "roi": evaluation["roi"],
        "win_periods": evaluation["win_periods"],
        "reason": reason.strip(),
    }
    replacement = create_hold(rows, model, reason=f"换号自 {hold.start_period}：{reason.strip()}")
    replacement.history = [*hold.history, archived]
    return replacement


def auto_switch(
    hold: HoldTicket,
    rows: Sequence[dict],
    model: ssq_crowding.CrowdingModel,
) -> tuple[HoldTicket, dict[str, object], bool]:
    """Apply the drift rule. Returns ``(hold, advice, switched)``.

    This is the only automatic switch: the model must now score the held combination as
    crowded. A ticket that merely has not hit stays exactly where it is, because the draw
    is memoryless and dropping it would be superstition dressed as strategy.
    """
    evaluation = evaluate_hold(hold, rows)
    advice = advise(hold, model, evaluation)
    if advice["action"] != "switch":
        return hold, advice, False
    reason = (
        f"拥挤度升至 {advice['current_red_crowd']:.3f}x（阈值 {CROWD_ABANDON_THRESHOLD:.2f}），"
        "份额优势消失"
    )
    return switch_hold(hold, rows, model, reason=reason), advice, True


def save(hold: HoldTicket, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hold.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path) -> HoldTicket:
    return HoldTicket.from_dict(json.loads(path.read_text(encoding="utf-8")))


def ensure_hold(
    rows: Sequence[dict],
    model: ssq_crowding.CrowdingModel,
    path: Path,
) -> tuple[HoldTicket, bool]:
    """Load the existing hold, or create and persist one. Returns ``(hold, created)``."""
    if path.exists():
        return load(path), False
    hold = create_hold(rows, model)
    save(hold, path)
    return hold, True


__all__ = [
    "CROWD_ABANDON_THRESHOLD",
    "HoldTicket",
    "TICKET_COST",
    "TOTAL_OUTCOMES",
    "advise",
    "auto_switch",
    "create_hold",
    "ensure_hold",
    "evaluate_hold",
    "load",
    "payout_for",
    "save",
    "switch_hold",
]
