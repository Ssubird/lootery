"""The SSQ anti-popularity line: feature extraction, model round-trip, and selection."""

from __future__ import annotations

import math

import pytest

from co_data_mingpan.multi_lottery import ssq_crowding as sc


def _model(**overrides) -> sc.CrowdingModel:
    payload = dict(
        intercept=0.0,
        coefficients=(0.0,) * len(sc.FEATURES),
        feature_mean=(0.0,) * len(sc.FEATURES),
        feature_sd=(1.0,) * len(sc.FEATURES),
        blue_ratio={1: 0.8, 9: 1.6},
        trained_periods=0,
    )
    payload.update(overrides)
    return sc.CrowdingModel(**payload)


def _synthetic_rows(n: int = 400) -> list[dict]:
    rows = []
    for index in range(n):
        reds = [1, 2, 3, 4, 5, 6] if index % 2 == 0 else [28, 29, 30, 31, 32, 33]
        crowd = 1.4 if index % 2 == 0 else 0.7
        sales = 300_000_000
        expected = (sales / 2.0) * (1.0 / sc.RED_COMBOS) * ((sc.BLUE_MAX - 1) / sc.BLUE_MAX)
        rows.append(
            {
                "period": str(2020000 + index),
                "reds": reds,
                "blue": 1 if index % 6 else 9,
                "sales": sales,
                "tiers": [
                    {"count": max(1, int(round(expected / 15 * (1.0 if index % 6 else 2.0)))), "prize": 5_000_000},
                    {"count": max(1, int(round(expected * crowd))), "prize": 200_000},
                ],
            }
        )
    return rows


def test_red_features_shape_and_birthday_flag() -> None:
    birthday = sc.red_features([1, 2, 3, 4, 5, 6])
    high = sc.red_features([28, 29, 30, 31, 32, 33])
    assert len(birthday) == len(sc.FEATURES) == 6
    assert birthday[0] == 1.0
    assert high[0] == 0.0  # 32 and 33 are outside the birthday range
    assert sum(birthday) != sum(high)


def test_red_features_validates_input() -> None:
    with pytest.raises(ValueError):
        sc.red_features([1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        sc.red_features([1, 2, 3, 4, 5, 34])


def test_all_reds_covers_every_combination() -> None:
    reds = sc.all_reds()
    assert reds.shape == (sc.RED_COMBOS, sc.RED_PICK)
    assert sc.RED_COMBOS == 1_107_568
    assert reds[0].tolist() == [1, 2, 3, 4, 5, 6]
    assert reds[-1].tolist() == [28, 29, 30, 31, 32, 33]


def test_zero_coefficient_model_is_flat() -> None:
    model = _model()
    assert model.crowd_multiplier([1, 2, 3, 4, 5, 6]) == pytest.approx(1.0)
    assert model.crowd_multiplier([28, 29, 30, 31, 32, 33]) == pytest.approx(1.0)


def test_payout_multiplier_uses_reciprocal_of_crowding() -> None:
    """A combination with half the co-winners pays twice as much."""
    model = _model(intercept=math.log(0.5))
    multipliers = model.payout_multiplier([5, 12, 19, 23, 29, 31], blue=1)
    assert multipliers["tier2"] == pytest.approx(2.0)
    assert multipliers["tier1"] == pytest.approx(2.0 / 0.8)
    assert multipliers["fixed"] == 1.0


def test_model_round_trips_through_json() -> None:
    model = _model(intercept=0.13, blue_ratio={1: 0.75, 9: 1.5}, trained_periods=3430)
    restored = sc.CrowdingModel.from_dict(model.as_dict())
    assert restored.intercept == pytest.approx(model.intercept)
    assert restored.blue_ratio == model.blue_ratio
    assert restored.trained_periods == 3430


def test_fit_separates_a_planted_crowding_effect() -> None:
    model = sc.fit(_synthetic_rows())
    crowded = model.crowd_multiplier([1, 2, 3, 4, 5, 6])
    clean = model.crowd_multiplier([28, 29, 30, 31, 32, 33])
    assert crowded > clean
    assert model.trained_periods > 100


def test_fit_rejects_thin_data() -> None:
    with pytest.raises(ValueError):
        sc.fit(_synthetic_rows(10))


def test_scored_matrix_agrees_with_per_row_scoring() -> None:
    model = _model(intercept=0.05, coefficients=(0.02, 0.01, 0.01, 0.0, 0.0, 0.0))
    reds = sc.all_reds()[:200]
    vector = sc.score_reds_matrix(model, reds)
    for index in range(0, 200, 37):
        assert vector[index] == pytest.approx(model.log_crowding(reds[index].tolist()), abs=1e-9)


def _varying_model() -> sc.CrowdingModel:
    """Bounded model: birthday-shaped combos are 1.42x as crowded as the rest.

    A fitted model on degenerate synthetic data extrapolates to enormous values, so the
    band tests use a hand-built model whose predictions stay in a known small range.
    """
    return _model(intercept=0.0, coefficients=(0.35, 0.0, 0.0, 0.0, 0.0, 0.0))


def test_birthday_shaped_tickets_score_as_crowded() -> None:
    """The tail must not invert: all-birthday is more crowded than average.

    A quadratic sum term used to make this combination score 0.40x -- "uncrowded" -- which
    is both wrong against the measured 0.886x and dangerous, because ticket selection
    happens at that tail.
    """
    birthday = _model(intercept=0.0, coefficients=(0.30, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert birthday.crowd_multiplier([1, 2, 3, 4, 5, 6]) > 1.0
    assert birthday.crowd_multiplier([28, 29, 30, 31, 32, 33]) == pytest.approx(1.0)


def test_ticket_selection_stays_inside_the_requested_band() -> None:
    """A band must be honoured whenever it actually contains combinations."""
    model = _varying_model()
    band = (1.30, 1.50)
    tickets = sc.least_crowded_ticket(
        model, candidate_count=2, blue_candidates=2, crowd_band=band, min_spread=0
    )
    assert tickets
    for ticket in tickets:
        assert band[0] - 0.05 <= ticket["red_crowd"] <= band[1] + 0.05


def test_ticket_selection_prefers_the_least_popular_blue() -> None:
    tickets = sc.least_crowded_ticket(_model(), candidate_count=1, blue_candidates=1, crowd_band=None)
    assert tickets[0]["blue"] == 1


def test_ticket_candidates_are_distinct() -> None:
    tickets = sc.least_crowded_ticket(_model(), candidate_count=3, blue_candidates=1, crowd_band=None)
    combos = {tuple(ticket["reds"]) for ticket in tickets}
    assert len(combos) == 3


def test_band_trades_payout_for_staying_inside_the_evidence() -> None:
    """Unbanded reaches the global minimum; banded stays in the requested region."""
    model = _varying_model()
    banded = sc.least_crowded_ticket(
        model, candidate_count=1, crowd_band=(1.30, 1.50), blue_candidates=1, min_spread=0
    )
    unbanded = sc.least_crowded_ticket(
        model, candidate_count=1, crowd_band=None, blue_candidates=1, min_spread=0
    )
    assert banded[0]["red_crowd"] > unbanded[0]["red_crowd"]
    assert unbanded[0]["payout_multiplier"]["tier2"] > banded[0]["payout_multiplier"]["tier2"]


def test_impossible_band_raises() -> None:
    with pytest.raises(ValueError):
        sc.least_crowded_ticket(_model(), candidate_count=1, crowd_band=(50.0, 60.0))


def test_invalid_arguments_raise() -> None:
    model = _model()
    with pytest.raises(ValueError):
        sc.least_crowded_ticket(model, candidate_count=0)
    with pytest.raises(ValueError):
        sc.least_crowded_ticket(model, candidate_count=1, crowd_band=(1.0, 0.5))


def test_saved_model_loads_back(tmp_path) -> None:
    model = sc.fit(_synthetic_rows())
    target = tmp_path / "model.json"
    sc.save(model, target)
    restored = sc.load(target)
    assert restored.crowd_multiplier([1, 2, 3, 4, 5, 6]) == pytest.approx(
        model.crowd_multiplier([1, 2, 3, 4, 5, 6])
    )
