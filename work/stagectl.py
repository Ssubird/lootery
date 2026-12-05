"""Stage control for 快乐8: which bet to place each draw so that a STAGE (default 30 draws,
fixed budget) ends at or above a target with the highest possible probability.

Why this exists.  Per yuan staked every 快乐8 bet returns the same ~57% whatever numbers are
on it, so no selection model can make a stage profitable on average.  What a player CAN
choose is the SHAPE of a stage's result, and that choice is large: the same budget can end
a month in profit under 10% of the time or most of the time.  This module computes the best
choice exactly, by dynamic programming over (draws left, wallet).  It is the discrete,
multi-bet form of the goal problem of Dubins & Savage ("How to gamble if you must"); with
limited playing time see Yao (2007), J. Appl. Probab., doi:10.1017/s0021900200002813.

The price is given by the same computation: stages that miss the target lose most of the
stage budget.  Nothing here raises the return per yuan; the budget is the stop-loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from common import law_groups

# rules of 2025-12-30 (in force from draw 2025350); 选一..选七 carry no prize above 10,000 yuan,
# so nothing here is taxed
PRIZE = {1: {1: 4.5}, 2: {2: 19}, 3: {3: 52, 2: 3}, 4: {4: 93, 3: 5, 2: 3}, 5: {5: 1000, 4: 20, 3: 3},
         6: {6: 2880, 5: 30, 4: 10, 3: 3}, 7: {7: 8500, 6: 300, 5: 30, 4: 4, 0: 2}}
# top-prize overrides during a national 派奖; QUALIFY = minimum amount of one ticket
PROMOS = {
    "2026式奖上奖·封顶": ({(2, 2): 25, (5, 5): 1400, (6, 6): 5000}, 20.0),
    "2026式奖上奖·保底": ({(2, 2): 23, (5, 5): 1300, (6, 6): 4500}, 20.0),
    "2021式全玩法加奖": ({(1, 1): 5, (2, 2): 21, (3, 3): 60, (4, 4): 140, (5, 5): 1300, (6, 6): 4000}, 0.0),
    "2023式": ({(2, 2): 23, (3, 3): 70, (5, 5): 1400, (6, 6): 5000}, 0.0),
}
MULTS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120, 150)
FUSHI = {3: (4, 5), 4: (5, 6), 5: (6, 7)}        # 复式 sizes offered per play
FUSHI_MULTS = (1, 2, 3, 5, 8, 10, 15)
UNIT = 0.5                                       # wallet lattice in yuan (选一 pays 4.5)


@dataclass(frozen=True)
class Bet:
    label: str
    kind: str                                    # "lines" (disjoint single lines) or "fushi"
    play: int
    lines: int                                   # disjoint lines, or 1 for a 复式
    covered: int                                 # numbers used by the main part
    mult: int
    side: int                                    # play size of the forced 1x side line (0 = none)
    cost: int                                    # in UNITs
    pay: np.ndarray                              # possible payouts, in UNITs
    prob: np.ndarray

    @property
    def edge(self) -> float:
        """Expected loss of one placement, in yuan."""
        return float(self.cost - (self.pay * self.prob).sum()) * UNIT


def with_promo(base: dict, overrides: dict) -> dict:
    table = {k: dict(v) for k, v in base.items()}
    for (k, h), prize in overrides.items():
        if k in table:
            table[k][h] = prize
    return table


@lru_cache(maxsize=None)
def hit_law(groups: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], float], ...]:
    """Exact joint law of the hit counts of disjoint number groups."""
    return tuple(law_groups(list(groups), lambda hv: hv).items())


def fushi_pay(table: dict, play: int, covered: int, hits: int) -> float:
    return sum(comb(hits, j) * comb(covered - hits, play - j) * table[play].get(j, 0)
               for j in range(min(hits, play) + 1) if play - j <= covered - hits)


def make_bet(label: str, kind: str, play: int, lines: int, covered: int, mult: int, side: int, table: dict, base: dict) -> Bet:
    groups = ((covered,) if kind == "fushi" else (play,) * lines) + ((side,) if side else ())
    main = len(groups) - (1 if side else 0)
    law: dict[float, float] = {}
    for hv, p in hit_law(groups):
        if kind == "fushi":
            value = mult * fushi_pay(table, play, covered, hv[0])
        else:
            value = mult * sum(table[play].get(h, 0) for h in hv[:main])
        if side:
            value += base[side].get(hv[main], 0)
        law[value] = law.get(value, 0.0) + p
    n_lines = comb(covered, play) if kind == "fushi" else lines
    cost = 2 * mult * n_lines + (2 if side else 0)
    values = sorted(law)
    return Bet(label, kind, play, lines, covered, mult, side, int(round(cost / UNIT)),
               np.rint(np.array(values, dtype=float) / UNIT).astype(np.int64), np.array([law[v] for v in values]))


def menu(plays=(3, 4, 5), tickets=(1, 2, 3), mults=MULTS, fushi: bool = True, base: dict = PRIZE,
         promo: str | None = None, side: int = 0) -> list[Bet]:
    """All bets on offer.  With `promo`, bets whose amount reaches the promo's ticket minimum
    are paid from the promo table.  With `side`, every bet carries one extra 1x line of that play."""
    overrides, qualify = PROMOS[promo] if promo else ({}, 0.0)
    promo_table = with_promo(base, overrides)
    tail = f" + 选{side}单注" if side else ""
    bets = []
    if side:
        bets.append(make_bet(f"仅选{side}单注", "lines", side, 1, side, 1, 0, base, base))
    for k in plays:
        for t in tickets:
            for m in mults:
                table = promo_table if promo and 2 * m * t >= qualify else base
                name = f"选{k} " + ("单注" if t == 1 else f"{t}注不重号") + f" x{m}"
                bets.append(make_bet(name + tail, "lines", k, t, k * t, m, side, table, base))
        if fushi:
            for n in FUSHI.get(k, ()):
                for m in FUSHI_MULTS:
                    table = promo_table if promo and 2 * m * comb(n, k) >= qualify else base
                    bets.append(make_bet(f"选{k} {n}码复式 x{m}" + tail, "fushi", k, 1, n, m, side, table, base))
    return bets


def solve(bets: list[Bet], budget: float, draws: int, target: float, *, must_play: bool = False):
    """V[d, w] = best P(final wallet >= budget + target) with d draws left and wallet w (UNITs).

    policy[d, w] = index of the bet to place (-1 = no bet).  With must_play a bet is forced
    on every draw while one is affordable.  Returns (V, policy, top); wallets above `top`
    behave like `top`.
    """
    goal = int(round((budget + target) / UNIT))
    cheapest = min(b.cost for b in bets)
    top = goal + (cheapest * draws if must_play else 0)
    wallet = np.arange(top + 1)
    V = np.zeros((draws + 1, top + 1))
    V[0] = wallet >= goal
    policy = np.full((draws + 1, top + 1), -1, dtype=np.int16)
    for d in range(1, draws + 1):
        prev = V[d - 1]
        best = prev.copy()                                   # no bet: wallet unchanged
        if must_play:
            best[wallet >= cheapest] = -1.0
        choice = policy[d]
        for i, b in enumerate(bets):
            if b.cost > top:
                continue
            src = wallet[b.cost:]
            value = prev[np.minimum(src[:, None] - b.cost + b.pay[None, :], top)] @ b.prob
            better = value > best[b.cost:] + 1e-12
            best[b.cost:][better] = value[better]
            choice[b.cost:][better] = i
        V[d] = best
    return V, policy, top


def forward(bets: list[Bet], policy: np.ndarray, budget: float, draws: int):
    """Exact law of the final wallet under a policy (not clipped at the goal), plus the
    expected amount staked and the expected loss."""
    top = policy.shape[1] - 1
    width = top + int(max(b.pay.max() for b in bets)) + 1
    mass = np.zeros(width)
    mass[int(round(budget / UNIT))] = 1.0
    staked = loss = 0.0
    for d in range(draws, 0, -1):
        new = np.zeros(width)
        live = np.flatnonzero(mass > 0)
        chosen = policy[d][np.minimum(live, top)]
        for i in np.unique(chosen):
            src = live[chosen == i]
            if i < 0:
                new[src] += mass[src]
                continue
            b = bets[i]
            staked += mass[src].sum() * b.cost * UNIT
            loss += mass[src].sum() * b.edge
            nxt = np.minimum(src[:, None] - b.cost + b.pay[None, :], width - 1)
            np.add.at(new, nxt, mass[src][:, None] * b.prob[None, :])
        mass = new
    return mass, staked, loss


def flat_policy(bet: Bet, draws: int, budget: float) -> np.ndarray:
    """The same single bet every draw while affordable (index 0 of the one-bet list)."""
    policy = np.full((draws + 1, int(round(4 * budget / UNIT)) + 1), -1, dtype=np.int16)
    policy[1:, bet.cost:] = 0
    return policy


def tickets_for(bet: Bet, picks) -> list[tuple[str, list[int]]]:
    """The physical lines of a bet, given numbers ordered best first (any iterable of ints)."""
    picks = [int(v) for v in picks]
    out = []
    if bet.kind == "fushi":
        out.append((f"选{bet.play} {bet.covered}码复式 x{bet.mult}", sorted(picks[:bet.covered])))
    else:
        for q in range(bet.lines):
            out.append((f"选{bet.play} 单式 x{bet.mult}", sorted(picks[q * bet.play:(q + 1) * bet.play])))
    if bet.side:
        out.append((f"选{bet.side} 单式 x1", sorted(picks[bet.covered:bet.covered + bet.side])))
    return out


def payout(bet: Bet, picks: np.ndarray, drawn: np.ndarray, table: dict = PRIZE) -> float:
    """What a bet pays on one real draw.  picks: 0-based numbers, best first; drawn: 0/1 of 80."""
    if bet.kind == "fushi":
        pay = bet.mult * fushi_pay(table, bet.play, bet.covered, int(drawn[picks[:bet.covered]].sum()))
    else:
        pay = bet.mult * sum(table[bet.play].get(int(drawn[picks[q * bet.play:(q + 1) * bet.play]].sum()), 0) for q in range(bet.lines))
    if bet.side:
        pay += table[bet.side].get(int(drawn[picks[bet.covered:bet.covered + bet.side]].sum()), 0)
    return pay


def replay(bets: list[Bet], policy: np.ndarray, budget: float, draws: int, picks: np.ndarray, actual: np.ndarray, start: int):
    """Follow a policy on real draws start..start+draws-1.  Returns (net yuan, staked yuan)."""
    top = policy.shape[1] - 1
    wallet = int(round(budget / UNIT))
    staked = 0.0
    for j in range(draws):
        i = policy[draws - j][min(wallet, top)]
        if i < 0:
            continue
        b = bets[i]
        wallet += int(round(payout(b, picks[start + j], actual[start + j]) / UNIT)) - b.cost
        staked += b.cost * UNIT
    return wallet * UNIT - budget, staked


def chain(mass: np.ndarray, budget: float, stages: int) -> tuple[np.ndarray, float]:
    """Law of the summed net result of `stages` independent stages.

    Returns (probabilities, offset): index i means a total of i*UNIT + offset yuan.
    """
    from scipy.signal import fftconvolve
    out, base, e = np.array([1.0]), mass, stages
    while e:
        if e & 1:
            out = np.clip(fftconvolve(out, base), 0, None)
        e >>= 1
        if e:
            base = np.clip(fftconvolve(base, base), 0, None)
    return out / out.sum(), -budget * stages
