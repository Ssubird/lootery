"""Audit 15: real-money validation of purchase structures on the most recent periods.

The structures are not interchangeable at a fixed budget, because each needs a
different number of distinct numbers:

    6 tickets x 选五 = 30 numbers      6 tickets x 选九 = 54 numbers
    6号码选五复式    =  6 numbers      6 tickets x 选十 = 60 numbers

So the comparison is over whole products, not one swap. Every product is priced at the
same 12 yuan and scored on the *actual* draws of the recent periods: stake, payout,
net, how often the period paid more than it cost, and the single best period.

The 6-number selection is the operator's rule (fusion 3 + cold 2 + residual 1). For the
wide products the numbers come from the same fusion ranking, taken in chunks so the
tickets are disjoint.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.evaluation.keno8_math import prize_for_hits  # noqa: E402
from co_data_mingpan.evaluation import bet_structures  # noqa: E402
from co_data_mingpan.prediction.user_rule import cold_ranking, select_user_rule  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
TICKETS = 6
STAKE = 12.0
PLAY_TYPES = (5, 6, 9, 10)
RECENT = (120, 60, 30)


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def independent_payout(ranking: tuple[int, ...], play: int, actual: set[int]) -> tuple[float, int]:
    """Payout of ``TICKETS`` disjoint ``play``-number tickets cut from ``ranking``."""
    needed = TICKETS * play
    if len(ranking) < needed:
        return 0.0, 0
    total = 0.0
    best = 0
    for index in range(TICKETS):
        ticket = ranking[index * play : (index + 1) * play]
        hits = len(set(ticket) & actual)
        best = max(best, hits)
        total += prize_for_hits(play, hits)
    return total, best


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    n = len(sample)

    products = ["fushi6_xuan5"] + [f"indep6_xuan{play}" for play in PLAY_TYPES if TICKETS * play <= 80]
    payouts: dict[str, list[float]] = {name: [] for name in products}
    hits: dict[str, list[int]] = {name: [] for name in products}
    periods: list[str] = []

    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        actual = settled[period]
        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        fusion = native.combine_scores(mingpan, data, 0.5, 1.5) if data else mingpan
        residual = native.residual_attention_scores(fusion)
        fusion_ranking = native.ranked_numbers(fusion)
        residual_ranking = native.ranked_numbers(residual)
        draws = [tuple(sorted(int(v) for v in r["numbers"])) for r in prior]

        six = select_user_rule(
            fusion_ranking=fusion_ranking,
            residual_ranking=residual_ranking,
            history=draws,
            total=6,
            split={"fusion": 3, "cold": 2, "residual": 1},
        )
        six_hits = len(set(six) & actual)
        payouts["fushi6_xuan5"].append(bet_structures.fushi_payout(6, 5, six_hits))
        hits["fushi6_xuan5"].append(six_hits)

        for play in PLAY_TYPES:
            name = f"indep6_xuan{play}"
            if name not in payouts:
                continue
            payout, best = independent_payout(fusion_ranking, play, actual)
            payouts[name].append(payout)
            hits[name].append(best)
        periods.append(period)

    print(f"replayed {n} periods; stake {STAKE:.0f} yuan per period per product")
    print()
    for window in RECENT:
        window = min(window, n)
        print("=" * 100)
        print(f"Most recent {window} periods ({periods[-window]} .. {periods[-1]})")
        print("=" * 100)
        print(f"  {'product':<18}{'stake':>9}{'payout':>10}{'net':>10}{'ROI':>9}"
              f"{'win periods':>13}{'best payout':>13}{'best hits':>10}")
        for name in products:
            arr = np.asarray(payouts[name][-window:], dtype=np.float64)
            stake = STAKE * window
            wins = int((arr > STAKE).sum())
            print(f"  {name:<18}{stake:>9,.0f}{arr.sum():>10,.0f}{arr.sum() - stake:>10,.0f}"
                  f"{arr.sum() / stake - 1:>9.1%}{wins:>8}/{window:<4}"
                  f"{arr.max():>13,.0f}{max(hits[name][-window:]):>10}")
        print()

    print("=" * 100)
    print("Full-history context (same walks, all periods)")
    print("=" * 100)
    print(f"  {'product':<18}{'ROI':>9}{'exact RTP':>12}{'win rate':>11}")
    for name in products:
        arr = np.asarray(payouts[name], dtype=np.float64)
        stake = STAKE * n
        if name == "fushi6_xuan5":
            rtp = bet_structures.fushi_stats(6, 5).rtp
        else:
            play = int(name.rsplit("xuan", 1)[1])
            rtp = bet_structures.prize_for_hits(play, play) if False else None
            rtp = bet_structures.rtp_of_play(play) if hasattr(bet_structures, "rtp_of_play") else _rtp(play)
        print(f"  {name:<18}{arr.sum() / stake - 1:>9.1%}{rtp:>12.3%}"
              f"{float((arr > STAKE).mean()):>11.1%}")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "product_validation.json").write_text(
        json.dumps(
            {
                "periods": n,
                "stake_per_period": STAKE,
                "recent_windows": {
                    str(window): {
                        name: {
                            "payout": float(np.sum(payouts[name][-window:])),
                            "roi": float(np.sum(payouts[name][-window:]) / (STAKE * min(window, n)) - 1),
                            "win_periods": int(np.sum(np.asarray(payouts[name][-window:]) > STAKE)),
                            "best_payout": float(np.max(payouts[name][-window:])),
                        }
                        for name in products
                    }
                    for window in RECENT
                },
                "full": {
                    name: {
                        "roi": float(np.sum(payouts[name]) / (STAKE * n) - 1),
                        "win_rate": float(np.mean(np.asarray(payouts[name]) > STAKE)),
                        "payout": float(np.sum(payouts[name])),
                    }
                    for name in products
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'product_validation.json'}")


def _rtp(play: int) -> float:
    from co_data_mingpan.evaluation.keno8_math import return_to_player

    return return_to_player(play)


if __name__ == "__main__":
    main()
