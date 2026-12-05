"""Fit and persist the SSQ anti-popularity line, then print today's ticket."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.multi_lottery import ssq_crowding  # noqa: E402

HIST = ROOT / "data" / "raw" / "ssq_history.json"
MODEL = ROOT / "models" / "ssq" / "crowding_model.json"


def main() -> None:
    rows = json.loads(HIST.read_text(encoding="utf-8"))
    print(f"{len(rows)} periods loaded")

    model = ssq_crowding.fit(rows)
    ssq_crowding.save(model, MODEL)
    print(f"fitted on {model.trained_periods} periods -> {MODEL}")
    print()
    print("blue popularity (1.0 = average crowd):")
    for blue, ratio in sorted(model.blue_ratio.items()):
        bar = "#" * max(1, int(ratio * 20))
        print(f"  蓝{blue:>2}  {ratio:>6.3f}x  {bar}")

    print()
    print("=" * 92)
    print("Today's anti-popularity line: least-crowded legal tickets")
    print("=" * 92)
    tickets = ssq_crowding.least_crowded_ticket(model, candidate_count=3, blue_candidates=2)
    print(f"  crowding band (validated): {ssq_crowding.VALIDATED_CROWD_BAND}")
    for ticket in tickets:
        reds = " ".join(f"{v:02d}" for v in ticket["reds"])
        pay = ticket["payout_multiplier"]
        print(f"  #{ticket['rank']}  红 {reds}  蓝 {ticket['blue']:02d}")
        print(f"      红拥挤 {ticket['red_crowd']:.3f}x  蓝拥挤 {ticket['blue_crowd']:.3f}x  "
              f"-> 一等奖 x{pay['tier1']:.2f}  二等奖 x{pay['tier2']:.2f}")

    avg = ssq_crowding.CrowdingModel(
        intercept=0.0,
        coefficients=(0.0,) * len(ssq_crowding.FEATURES),
        feature_mean=(0.0,) * len(ssq_crowding.FEATURES),
        feature_sd=(1.0,) * len(ssq_crowding.FEATURES),
        blue_ratio={},
    )
    print()
    print("  cross-check against an all-zero model (average combination):")
    for reds in ([1, 2, 3, 4, 5, 6], [5, 12, 19, 23, 29, 31], [3, 11, 18, 26, 32, 33]):
        print(f"    红 {reds} -> crowd {model.crowd_multiplier(reds):.3f}x "
              f"(average would be {avg.crowd_multiplier(reds):.3f}x)")


if __name__ == "__main__":
    main()
