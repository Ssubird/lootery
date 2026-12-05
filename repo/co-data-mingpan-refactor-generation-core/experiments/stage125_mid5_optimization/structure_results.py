"""Stage125: exact hypergeometric prize-structure analysis for keno8 xuan5.

iid premise: each draw is 20-of-80 uniform. The only honest lever is play
structure. We enumerate every sub-ticket of each structure and compute, with
exact integer hypergeometric arithmetic (math.comb, no binomial approx, no
sampling):
  - p_mid5_hit  : P(at least one ticket scores a "mid5" = 5/5)
  - p_mid4plus_hit : P(at least one ticket scores >=4 correct)
  - ev          : expected gross return of the whole structure
  - roi         : (ev - cost) / cost
  - one_in_n_mid5 : 1 / p_mid5_hit
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from itertools import combinations
from math import comb
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES  # noqa: E402

POOL = 80          # numbers in the keno8 pool
DRAW = 20          # numbers drawn each period
TICKET_PRICE = 2.0  # yuan per single bet
XUAN5 = PAYOUT_TABLES["xuan5"]  # {3:3, 4:21, 5:1000}
PLAY_SIZE = 5       # xuan5 picks 5 numbers per ticket
MID5 = 5            # exact "mid5" hit count
MID4 = 4            # mid4 threshold


def hyper_pmf(m: int, k: int) -> float:
    """P(exactly k of my m covered numbers are among the 20 drawn)."""
    if k < 0 or k > m or k > DRAW or (m - k) > (POOL - DRAW):
        return 0.0
    return comb(DRAW, k) * comb(POOL - DRAW, m - k) / comb(POOL, m)


def cover_dist(m: int) -> list[float]:
    """Full hit distribution over h=0..min(m,DRAW) for m distinct numbers."""
    return [hyper_pmf(m, k) for k in range(m + 1)]


@dataclass(frozen=True)
class Structure:
    name: str
    play: str
    n_tickets: int
    cost: float
    p_mid5_hit: float
    p_mid4plus_hit: float
    ev: float
    roi: float
    one_in_n_mid5: float


def xuan5_payout(hits: int) -> float:
    return XUAN5.get(hits, 0.0)


def ev_of_tickets(tickets: list[tuple[int, ...]], m: int) -> float:
    """Exact EV by enumerating draws via per-ticket hit distribution.

    Linearity of expectation: total EV = sum over tickets of E[payout(ticket)].
    Each ticket is 5 numbers, payout depends on its own hit count ~ Hyper(5).
    """
    per_ticket_ev = sum(hyper_pmf(PLAY_SIZE, h) * xuan5_payout(h) for h in range(PLAY_SIZE + 1))
    return per_ticket_ev * len(tickets)


def p_at_least_one_ticket_with_hits(m: int, threshold: int, dan: tuple[int, ...]) -> float:
    """P(>=1 ticket reaches `threshold` hits) given m covered, |dan| bankers.

    Bankers must all hit. Conditioned on covered-hit count h:
      - all bankers among the h covered hits is required for ANY ticket to win;
      - then the remaining h-|dan| hits sit in the legs; a leg-ticket of size
        (5-|dan|) reaches threshold iff (chosen leg hits) + |dan| >= threshold,
        i.e. some 5-subset (with all bankers) attains >= threshold.

    For full-cover (dan empty) this reduces to P(h >= threshold).
    For dan-tuo: feasible iff every banker hits AND the best leg-ticket can
    collect enough leg-hits. Best ticket picks the most-hit legs, so the max
    achievable ticket-hits given h covered hits and all bankers hitting is
    min(5, |dan| + (h - |dan|)) = min(5, h). Hence a winning ticket exists iff
    all bankers hit AND h >= threshold.
    """
    n_dan = len(dan)
    n_legs = m - n_dan
    leg_size = PLAY_SIZE - n_dan
    if leg_size < 0 or n_legs < leg_size:
        return 0.0
    total = 0.0
    # Joint over (a = banker hits, b = leg hits). Need a == n_dan (all bankers).
    # P(a bankers hit, b legs hit) via multivariate hypergeometric: partition
    # the POOL into bankers(n_dan)/legs(n_legs)/rest(POOL-m); the DRAW of 20
    # falls a/b/(20-a-b) into those groups. denom = C(POOL, DRAW).
    denom = comb(POOL, DRAW)
    for b in range(n_legs + 1):
        a = n_dan  # all bankers must hit
        drawn_in_cover = a + b
        if drawn_in_cover > DRAW or (m - drawn_in_cover) > (POOL - DRAW):
            continue
        # ways: choose which of 20 drawn fall on bankers(a) / legs(b) / rest
        ways = (
            comb(n_dan, a)
            * comb(n_legs, b)
            * comb(POOL - m, DRAW - drawn_in_cover)
        )
        if ways <= 0:
            continue
        prob = ways / denom
        # best ticket hits = min(PLAY_SIZE, n_dan + b) when all bankers hit
        best_ticket_hits = min(PLAY_SIZE, n_dan + b)
        if best_ticket_hits >= threshold:
            total += prob
    return total


def build_full_cover(name: str, m: int, multiplier: int = 1) -> Structure:
    tickets = list(combinations(range(m), PLAY_SIZE))
    n_tickets = len(tickets) * multiplier
    cost = n_tickets * TICKET_PRICE
    dist = cover_dist(m)
    # at least one mid5 ticket <=> >=5 covered hit (multiplier doesn't change p)
    p_mid5 = sum(dist[k] for k in range(MID5, m + 1))
    p_mid4 = sum(dist[k] for k in range(MID4, m + 1))
    ev = ev_of_tickets(tickets, m) * multiplier
    roi = (ev - cost) / cost
    play = f"xuan5 fushi {m} codes" if multiplier == 1 else f"xuan5 {multiplier}x single (5 codes)"
    return Structure(
        name=name, play=play, n_tickets=n_tickets, cost=cost,
        p_mid5_hit=p_mid5, p_mid4plus_hit=p_mid4, ev=ev, roi=roi,
        one_in_n_mid5=(1.0 / p_mid5 if p_mid5 > 0 else float("inf")),
    )


def build_dan_tuo(name: str, n_dan: int, n_legs: int) -> Structure:
    m = n_dan + n_legs
    leg_size = PLAY_SIZE - n_dan
    n_tickets = comb(n_legs, leg_size)
    cost = n_tickets * TICKET_PRICE
    dan = tuple(range(n_dan))
    p_mid5 = p_at_least_one_ticket_with_hits(m, MID5, dan)
    p_mid4 = p_at_least_one_ticket_with_hits(m, MID4, dan)
    # EV: each ticket = bankers + (leg_size) legs; identical hit distribution
    # over its own 5 numbers as any 5-subset, but tickets share bankers so we
    # compute per-ticket EV exactly = E[payout over its 5 numbers] = same as a
    # standalone 5-pick. Linearity holds regardless of sharing.
    per_ticket_ev = sum(hyper_pmf(PLAY_SIZE, h) * xuan5_payout(h) for h in range(PLAY_SIZE + 1))
    ev = per_ticket_ev * n_tickets
    roi = (ev - cost) / cost
    play = f"xuan5 dan-tuo {n_dan} dan + {n_legs} tuo (C({n_legs},{leg_size}))"
    return Structure(
        name=name, play=play, n_tickets=n_tickets, cost=cost,
        p_mid5_hit=p_mid5, p_mid4plus_hit=p_mid4, ev=ev, roi=roi,
        one_in_n_mid5=(1.0 / p_mid5 if p_mid5 > 0 else float("inf")),
    )


def all_structures() -> list[Structure]:
    out: list[Structure] = []
    out.append(build_full_cover("5x_xuan5", 5, multiplier=5))
    out.append(build_full_cover("fushi_6", 6))
    out.append(build_full_cover("fushi_7", 7))
    out.append(build_full_cover("fushi_8", 8))
    # dan-tuo variants (xuan5): bankers must all hit
    out.append(build_dan_tuo("dantuo_2dan_6tuo", 2, 6))   # C(6,3)=20 tickets
    out.append(build_dan_tuo("dantuo_3dan_5tuo", 3, 5))   # C(5,2)=10 tickets
    out.append(build_dan_tuo("dantuo_1dan_7tuo", 1, 7))   # C(7,4)=35 tickets
    out.append(build_dan_tuo("dantuo_4dan_4tuo", 4, 4))   # C(4,1)=4 tickets
    return out


def to_record(s: Structure) -> dict:
    return {
        "name": s.name, "play": s.play, "n_tickets": s.n_tickets,
        "cost": round(s.cost, 4), "p_mid5_hit": s.p_mid5_hit,
        "p_mid4plus_hit": s.p_mid4plus_hit, "ev": round(s.ev, 6),
        "roi": round(s.roi, 6), "one_in_n_mid5": s.one_in_n_mid5,
    }


def main() -> None:
    structs = all_structures()
    records = [to_record(s) for s in structs]
    out_path = Path(__file__).resolve().parent / "structure_results.json"
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in records:
        print(
            f"{r['name']:24s} n={r['n_tickets']:>3d} cost={r['cost']:>6.0f} "
            f"p_mid5={r['p_mid5_hit']:.3e} (1/{r['one_in_n_mid5']:.0f}) "
            f"p_mid4+={r['p_mid4plus_hit']:.3e} roi={r['roi']:+.3f}"
        )
    five_x = next(r for r in records if r["name"] == "5x_xuan5")
    fushi6 = next(r for r in records if r["name"] == "fushi_6")
    ratio = fushi6["p_mid5_hit"] / five_x["p_mid5_hit"]
    print(f"\n6-code fushi p_mid5 / 5x-single p_mid5 = {ratio:.3f}x "
          f"(both ~10-12 yuan)")


if __name__ == "__main__":
    main()
