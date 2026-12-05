"""Build formatted play plans such as Xuan5 singles and DanTuo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.evaluation.roi import (
    BASE_STAKE,
    dantuo_cost,
    expand_dantuo,
    pseudo_expected_value,
    random_expected_value,
)
from co_data_mingpan.models.reward_model import TicketRewardConfig
from co_data_mingpan.sampler.constraints import TicketConstraints
from co_data_mingpan.sampler.ticket_sampler import generate_ticket_portfolio


@dataclass(frozen=True)
class PlayPlanConfig:
    play: str = "xuan5"
    multiplier: int = 5
    single_count: int = 10
    candidate_count: int = 3000
    dantuo_dan_count: int = 2
    dantuo_tuo_count: int = 8
    seed: int = 20260513


def ranking_from_probabilities(probabilities: Sequence[float]) -> tuple[int, ...]:
    probs = np.asarray(probabilities, dtype=np.float64)
    return tuple(int(index + KENO8_MIN_NUMBER) for index in np.argsort(-probs))


def _pick_constraints(size: int = 5) -> TicketConstraints:
    if size == 5:
        return TicketConstraints(
            size=5,
            min_odd=1,
            max_odd=4,
            max_per_zone=2,
            max_same_tail=2,
            max_consecutive_run=2,
            max_overlap_with_existing=3,
        )
    return TicketConstraints(size=size)


def build_xuan5_singles(
    probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    *,
    config: PlayPlanConfig | None = None,
) -> dict[str, Any]:
    cfg = config or PlayPlanConfig()
    constraints = _pick_constraints(5)
    reward_cfg = TicketRewardConfig(roi_weight=0.18, roi_play="xuan5", roi_multiplier=cfg.multiplier)
    candidates = generate_ticket_portfolio(
        probabilities=probabilities,
        draws=draws,
        ticket_count=cfg.single_count,
        candidate_count=cfg.candidate_count,
        constraints=constraints,
        reward_config=reward_cfg,
        seed=cfg.seed,
        top_pool=36,
    )
    rows = []
    for index, candidate in enumerate(candidates, start=1):
        ev = pseudo_expected_value(candidate.ticket, probabilities, play="xuan5", multiplier=cfg.multiplier)
        rows.append(
            {
                "index": index,
                "play": "xuan5_single",
                "numbers": list(candidate.ticket),
                "multiplier": cfg.multiplier,
                "stake": round(BASE_STAKE * cfg.multiplier, 4),
                "reward": round(float(candidate.reward), 6),
                "pseudo_ev": ev,
            }
        )
    total_stake = round(sum(float(row["stake"]) for row in rows), 4)
    return {
        "play": "xuan5_single",
        "single_count": len(rows),
        "multiplier": cfg.multiplier,
        "total_stake": total_stake,
        "random_single_ev": random_expected_value("xuan5", cfg.multiplier),
        "tickets": rows,
    }


def build_xuan5_dantuo(
    probabilities: Sequence[float],
    *,
    config: PlayPlanConfig | None = None,
) -> dict[str, Any]:
    cfg = config or PlayPlanConfig()
    ranking = ranking_from_probabilities(probabilities)
    dan = tuple(sorted(ranking[: cfg.dantuo_dan_count]))
    tuo = tuple(sorted(ranking[cfg.dantuo_dan_count : cfg.dantuo_dan_count + cfg.dantuo_tuo_count]))
    expanded = expand_dantuo(dan, tuo, play="xuan5")
    # Use the average pseudo EV across expanded singles as an inspectable guide.
    ev_rows = [pseudo_expected_value(ticket, probabilities, play="xuan5", multiplier=cfg.multiplier) for ticket in expanded]
    total_expected_prize = round(float(sum(row["expected_prize"] for row in ev_rows)), 6)
    stake = round(dantuo_cost(dan, tuo, play="xuan5", multiplier=cfg.multiplier), 4)
    return {
        "play": "xuan5_dantuo",
        "dan": list(dan),
        "tuo": list(tuo),
        "expanded_bet_count": len(expanded),
        "multiplier": cfg.multiplier,
        "total_stake": stake,
        "pseudo_expected_prize": total_expected_prize,
        "pseudo_expected_net": round(total_expected_prize - stake, 6),
        "pseudo_expected_roi": round((total_expected_prize - stake) / stake, 6) if stake else 0.0,
        "break_even_hint": "选5单注5倍成本10元；单注中3得15元可覆盖单注。胆拖是多注组合，需按总成本判断，不是任意一注中3都能回本。",
        "expanded_preview": [list(ticket) for ticket in expanded[: min(12, len(expanded))]],
        "random_single_ev": random_expected_value("xuan5", cfg.multiplier),
    }


def build_default_play_plan(
    probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    *,
    config: PlayPlanConfig | None = None,
) -> dict[str, Any]:
    cfg = config or PlayPlanConfig()
    singles = build_xuan5_singles(probabilities, draws, config=cfg)
    dantuo = build_xuan5_dantuo(probabilities, config=cfg)
    return {
        "model_output_format": {
            "probabilities": "80-dimensional probability/score vector keyed by 1..80",
            "ranking": "numbers sorted by descending model score",
            "tickets": "structured play suggestions with stake, multiplier and pseudo EV",
        },
        "config": cfg.__dict__,
        "singles": singles,
        "dantuo": dantuo,
    }
