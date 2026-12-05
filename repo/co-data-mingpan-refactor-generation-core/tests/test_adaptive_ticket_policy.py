from __future__ import annotations

import pytest

from co_data_mingpan.evaluation.adaptive_ticket_policy import (
    AdaptiveTicketPolicyConfig,
    adaptive_summary,
    build_adaptive_rows,
    choose_current_policy,
)


POLICIES = ("raw_top5", "poisson_ev", "top3_fill2", "top4_fill1", "front8_top5")


def row(period: int, policy: str, net: float, hits: int = 3) -> dict[str, object]:
    return {
        "period": str(period),
        "policy": policy,
        "ticket": (1, 2, 3, 4, 5),
        "stake": 10.0,
        "gross_prize": net + 10.0,
        "net_profit": net,
        "hit5_gross": 0.0,
        "hits": hits,
    }


def full_rows() -> tuple[dict[str, object], ...]:
    rows = []
    for period in range(1, 8):
        for policy in POLICIES:
            net = 5.0 if policy == "top3_fill2" else -1.0
            rows.append(row(period, policy, net, hits=4 if policy == "top3_fill2" else 3))
    return tuple(rows)


def custom_rows() -> tuple[dict[str, object], ...]:
    rows = []
    for period in range(1, 8):
        rows.append(row(period, "raw_top5", -1.0, hits=3))
        rows.append(row(period, "hit4_stable", 6.0, hits=4))
    return tuple(rows)


def test_adaptive_uses_default_before_min_history() -> None:
    config = AdaptiveTicketPolicyConfig(calibration_window=3, min_history=3)

    rows = build_adaptive_rows(full_rows(), config=config)

    assert rows[0]["selected_policy"] == "raw_top5"
    assert rows[3]["selected_policy"] == "top3_fill2"


def test_choose_current_policy_uses_recent_best() -> None:
    config = AdaptiveTicketPolicyConfig(calibration_window=4, min_history=3)

    assert choose_current_policy(full_rows(), config=config) == "top3_fill2"


def test_adaptive_summary_counts_selected_policy() -> None:
    config = AdaptiveTicketPolicyConfig(calibration_window=3, min_history=3)
    rows = build_adaptive_rows(full_rows(), config=config)

    summary = adaptive_summary(rows)

    assert summary["selection_counts"]["raw_top5"] == 3
    assert summary["selection_counts"]["top3_fill2"] == 4


def test_custom_candidate_set_controls_required_policies() -> None:
    config = AdaptiveTicketPolicyConfig(
        candidate_policies=("raw_top5", "hit4_stable"),
        calibration_window=3,
        min_history=3,
    )

    assert choose_current_policy(custom_rows(), config=config) == "hit4_stable"


def test_default_policy_must_be_in_candidate_set() -> None:
    config = AdaptiveTicketPolicyConfig(
        candidate_policies=("top3_fill2",),
        calibration_window=3,
        min_history=3,
    )

    with pytest.raises(ValueError, match="default_policy"):
        choose_current_policy(full_rows(), config=config)
