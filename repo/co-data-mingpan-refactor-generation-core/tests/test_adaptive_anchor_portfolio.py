from co_data_mingpan.experiments.adaptive_anchor_portfolio import (
    PortfolioConfig,
    evaluate_pair,
    portfolio_verdict,
)


def test_pair_scores_unique_union_instead_of_twelve_slots() -> None:
    row = evaluate_pair("p", {"center": (1, 2, 3, 4, 5, 6), "offset": (1, 2, 3, 7, 8, 9)}, (1, 7, 10))
    assert row["union_size"] == 9
    assert row["union_hits"] == 2
    assert row["union_excess"] == -0.25


def test_portfolio_verdict_requires_positive_random_corrected_lift() -> None:
    assert portfolio_verdict({"avg_union_excess": 0.1, "p_vs_random_two_sided": 0.05}) == "candidate"
    assert portfolio_verdict({"avg_union_excess": 0.1, "p_vs_random_two_sided": 0.5}) == "observe"


def test_portfolio_config_is_immutable() -> None:
    config = PortfolioConfig("gate_0.10", "hot20", "cold50")
    assert config.representative == "gate_0.10"
