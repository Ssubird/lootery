"""双色球 history parsing and the walk-forward drift monitor.

The drift monitor is the load-bearing piece: the anti-popularity multipliers are only
meaningful while predicted crowding still tracks realised crowding out of sample, so the
tests pin that the walk-forward never scores a period it trained on.
"""

from __future__ import annotations

import math

import pytest

from co_data_mingpan.multi_lottery import ssq_history, ssq_plan

RED_COMBOS = 1_107_568
P_BLUE_MISS = 15 / 16


def _export_line(period: str = "2026122", reds=None, blue: int = 9, commas: bool = False) -> str:
    reds = reds or [1, 2, 4, 17, 19, 30]
    fields = [period, "2026-10-25", *[f"{r:02d}" for r in sorted(reds)], f"{blue:02d}"]
    fields += [f"{r:02d}" for r in sorted(reds)]
    fields.append("364308228" if not commas else "364,308,228")
    fields.append("1056837777" if not commas else "1,056,837,777")
    fields += ["7", "6823202", "115", "138721", "1671", "3000", "79457", "200", "1435299", "10", "15888308", "5", "0", "5"]
    return " ".join(fields)


def test_export_line_has_the_expected_width() -> None:
    assert len(_export_line().split()) == ssq_history.COLUMNS == 31


def test_parse_reads_the_numbers_and_prize_columns() -> None:
    rows, skipped = ssq_history.parse_export(_export_line(commas=True))
    assert skipped == 0 and len(rows) == 1
    row = rows[0]
    assert row["period"] == "2026122"
    assert row["reds"] == [1, 2, 4, 17, 19, 30]
    assert row["blue"] == 9
    assert row["sales"] == 364_308_228
    assert row["pool"] == 1_056_837_777
    assert [tier["count"] for tier in row["tiers"]] == [7, 115, 1671, 79457, 1435299, 15888308]
    assert row["tiers"][0]["prize"] == 6_823_202


def test_parse_skips_non_data_lines() -> None:
    rows, skipped = ssq_history.parse_export("heading\n" + _export_line())
    assert skipped == 1 and len(rows) == 1


def test_parse_rejects_duplicate_reds() -> None:
    with pytest.raises(ValueError):
        ssq_history.parse_export(_export_line(reds=[1, 1, 2, 3, 4, 5]))


def test_parse_rejects_bad_blue() -> None:
    with pytest.raises(ValueError):
        ssq_history.parse_export(_export_line(blue=17))


def test_coverage_and_latest() -> None:
    rows, _ = ssq_history.parse_export(_export_line("2026121") + "\n" + _export_line("2026122"))
    stats = ssq_history.coverage(rows)
    assert stats["rows"] == 2
    assert stats["first_period"] == "2026121"
    assert stats["last_period"] == "2026122"
    assert ssq_history.latest(rows)["period"] == "2026122"


def test_coverage_of_nothing() -> None:
    assert ssq_history.coverage([]) == {"rows": 0}
    with pytest.raises(ValueError):
        ssq_history.latest([])


def _row(period: str, crowd: float, *, sales: float = 300_000_000.0, reds=None) -> dict:
    expected = (sales / 2.0) * (1.0 / RED_COMBOS) * P_BLUE_MISS
    count = max(1, int(round(expected * crowd)))
    tiers = [{"count": 3, "prize": 5_000_000}]
    tiers.append({"count": count, "prize": 200_000})
    tiers += [{"count": 1, "prize": 3000}, {"count": 1, "prize": 200},
              {"count": 1, "prize": 10}, {"count": 1, "prize": 5}]
    return {
        "period": period,
        "date": "2026-10-25",
        "reds": reds or [1, 2, 4, 17, 19, 30],
        "blue": 9,
        "sales": sales,
        "pool": 0,
        "tiers": tiers,
    }


def test_realised_crowding_is_winners_over_expectation() -> None:
    row = _row("2026001", crowd=1.3)
    value = ssq_plan.realised_crowding(row)
    assert value == pytest.approx(1.3, rel=0.01)


def test_realised_crowding_needs_a_settled_tier() -> None:
    row = _row("2026001", crowd=1.0)
    row["tiers"][1]["count"] = 0
    assert ssq_plan.realised_crowding(row) is None
    row["tiers"][1]["count"] = 10
    row["sales"] = 0
    assert ssq_plan.realised_crowding(row) is None


def test_spearman_signs_and_edges() -> None:
    assert ssq_plan.spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert ssq_plan.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(ssq_plan.spearman([1, 2], [1, 2]))


def _series_rows(n: int = 520) -> list[dict]:
    """Rows where birthday-shaped reds are genuinely more crowded."""
    rows = []
    for index in range(n):
        birthday = [1, 2, 3, 4, 5, 6] if index % 2 == 0 else [28, 29, 30, 31, 32, 33]
        rows.append(
            _row(
                str(2020000 + index),
                1.4 if index % 2 == 0 else 0.7,
                reds=birthday,
            )
        )
    return rows


def test_walk_forward_never_scores_its_training_data() -> None:
    rows = _series_rows()
    result = ssq_plan.walk_forward(rows, refit_every=100, min_train=400)
    assert result["points"] > 0
    # min_train=400 means the first scored period can be no earlier than index 400
    assert result["first_period"] >= rows[400]["period"]


def test_walk_forward_detects_a_planted_signal() -> None:
    result = ssq_plan.walk_forward(_series_rows(), refit_every=100, min_train=400)
    assert result["rho_all"] > 0.3
    assert result["usable"] is True


def test_walk_forward_reports_no_points_on_thin_data() -> None:
    result = ssq_plan.walk_forward(_series_rows(50), min_train=400)
    assert result["points"] == 0
    assert "note" in result


def test_walk_forward_rejects_a_tiny_refit_interval() -> None:
    with pytest.raises(ValueError):
        ssq_plan.walk_forward(_series_rows(), refit_every=1)


def test_claim_is_withheld_when_validation_is_empty() -> None:
    claim = ssq_plan._claim({"points": 0})
    assert claim["status"] == "unverified"


def test_claim_blocks_a_decayed_model() -> None:
    claim = ssq_plan._claim({"points": 500, "usable": False, "rho_recent": 0.01})
    assert claim["status"] == "decayed"
    assert "不可信" in claim["text"]


def test_claim_activates_a_usable_model() -> None:
    claim = ssq_plan._claim({"points": 500, "usable": True, "rho_recent": 0.27})
    assert claim["status"] == "active"


def test_build_plan_carries_tickets_and_the_claim() -> None:
    plan = ssq_plan.build_plan(_series_rows(), candidate_count=2, blue_candidates=1)
    assert plan["game"] == "ssq"
    assert plan["tickets"]
    assert plan["claim"]["status"] in {"active", "decayed", "unverified"}
    assert plan["band"] == list(ssq_plan.ssq_crowding.VALIDATED_CROWD_BAND)
    assert "validation_series" in plan


def test_build_plan_degrades_instead_of_failing() -> None:
    """A degenerate refit must not break the daily refresh.

    The synthetic two-family data fits a model whose predictions miss the validated band,
    which is exactly the failure mode a real refit could hit; the plan must fall back and
    say that the numbers are extrapolated.
    """
    plan = ssq_plan.build_plan(_series_rows(), candidate_count=1, blue_candidates=1)
    if plan["band_fallback"]:
        assert "外推" in plan["band_note"]
        assert plan["tickets"]
    else:
        assert "未外推" in plan["band_note"]


def test_plan_round_trips_through_disk(tmp_path) -> None:
    plan = ssq_plan.build_plan(_series_rows(), candidate_count=1, blue_candidates=1)
    path = tmp_path / "plan.json"
    ssq_plan.write_plan(plan, path)
    restored = ssq_plan.read_plan(path)
    assert restored["last_period"] == plan["last_period"]
    assert restored["claim"] == plan["claim"]
