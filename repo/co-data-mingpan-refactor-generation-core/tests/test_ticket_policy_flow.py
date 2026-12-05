from co_data_mingpan.anchor_pipeline.ticket_policy_flow import build_user_flow, summary
from pathlib import Path

import pytest

from co_data_mingpan.sources import negative_pool
from co_data_mingpan.sources.negative_pool import _live_history_index, _normalize_live_forecast


def current_row() -> dict:
    return {
        "period": "2026181",
        "anchors": [54, 12],
        "primary_ticket": [12, 16, 39, 54, 73],
        "fusion_pick5": [12, 27, 54, 2, 77],
        "fusion_pool12": [12, 27, 54, 2, 77, 39, 16, 53, 21, 11, 73, 30],
        "mingpan_pool12": [12, 2, 53, 54, 27, 11, 50, 52, 41, 21, 9, 63],
        "data_pool12": [33, 39, 27, 61, 54, 12, 77, 19, 73, 16, 2, 30],
        "residual_pick5": [61, 33, 28, 11, 73],
        "residual_pool12": [61, 33, 28, 11, 73, 2, 29, 16, 62, 19, 54, 13],
    }


def test_builds_seed_and_user_shaped_transform() -> None:
    row = current_row()
    row["actual"] = [13, 35, 49, 54]

    flow = build_user_flow(row, [57, 56, 55, 58, 59, 60], [67, 34, 68, 52, 25])

    assert flow["seed_ticket"] == [12, 16, 34, 39, 54, 73]
    assert flow["seed_supplement"] == 34
    assert flow["retained_seed"] == 54
    assert flow["shifts"] == [
        {"from": 12, "to": 13, "offset": 1},
        {"from": 16, "to": 15, "offset": -1},
        {"from": 34, "to": 35, "offset": 1},
        {"from": 39, "to": 38, "offset": -1},
    ]
    assert flow["dropped_seed"] == 73
    assert flow["kill_supplement"] == 49
    assert flow["transformed_ticket"] == [13, 15, 35, 38, 49, 54]
    assert flow["transformed_hits"] == 4


def test_drops_an_unshiftable_seed_instead_of_failing_the_flow() -> None:
    row = current_row()
    row.update({"anchors": [2, 27], "primary_ticket": [1, 2, 11, 27, 80]})

    flow = build_user_flow(row, [57, 56, 55, 58, 59, 60], [36, 51, 52, 68, 46])

    assert flow["seed_ticket"] == [1, 2, 11, 27, 36, 80]
    assert flow["retained_seed"] == 2
    assert flow["dropped_seed"] == 1
    assert [item["from"] for item in flow["shifts"]] == [11, 27, 36, 80]
    assert len(flow["transformed_ticket"]) == 6


def test_reassigns_an_earlier_shift_when_later_seed_needs_its_neighbor() -> None:
    row = current_row()
    row.update({"anchors": [2, 27], "primary_ticket": [1, 2, 11, 78, 80]})

    flow = build_user_flow(row, [57, 56, 55, 58, 59, 60], [36, 51, 52, 68, 46])

    assert [item["to"] for item in flow["shifts"]] == [12, 35, 77, 79]
    assert flow["dropped_seed"] == 1


def test_summary_keeps_dev_and_held_out_separate() -> None:
    hits = [3, 4, 2, 1, 3, 4, 2, 3, 4, 2, 1, 3]
    rows = [
        {"user_flow": {"seed_hits": 2, "transformed_hits": value}}
        for value in hits
    ]

    result = summary(rows)

    assert result["n"] == 12
    assert result["avg_seed_hits"] == 2.0
    assert result["avg_transformed_hits"] == 2.666667
    assert result["dev"]["n"] == 7
    assert result["held_out"]["n"] == 5
    assert result["ge4_transformed"] == 3


def test_historical_negative_pool_uses_period_index() -> None:
    class Cache:
        period_to_index = {"2026200": 7}

        @staticmethod
        def history_index(period: str) -> int:
            return Cache.period_to_index[period]

    assert _live_history_index("2026200", Cache(), 100) == 7
    assert _live_history_index("2026201", Cache(), 100) == 100


def test_live_negative_pool_normalizes_current_target_period() -> None:
    normalized = _normalize_live_forecast(
        {"target_period": "2026213", "top_k": []},
        Path("live_forecast.json"),
    )

    assert normalized["period"] == "2026213"


def test_live_negative_pool_rejects_missing_period() -> None:
    with pytest.raises(ValueError, match="no numeric period"):
        _normalize_live_forecast({"top_k": []}, Path("live_forecast.json"))


def test_negative_pool_context_reloads_after_history_changes(tmp_path: Path, monkeypatch) -> None:
    from co_data_mingpan.negative_pool_core import organic_features, records

    history = tmp_path / "history.json"
    gate = tmp_path / "gate.json"
    history.write_text("[]", encoding="utf-8")
    gate.write_text("{}", encoding="utf-8")
    load_calls: list[str] = []

    monkeypatch.setattr(
        records,
        "_load_history_rows",
        lambda path: load_calls.append(path.read_text(encoding="utf-8")) or [],
    )
    monkeypatch.setattr(records, "_load_records", lambda _path, _rows: [])
    monkeypatch.setattr(organic_features, "OrganicCache", lambda _rows, _index: object())
    negative_pool._CONTEXT_CACHE.clear()

    negative_pool._ensure_context(history, gate)
    negative_pool._ensure_context(history, gate)
    history.write_text('[{"period":"2026001"}]', encoding="utf-8")
    negative_pool._ensure_context(history, gate)

    assert load_calls == ["[]", '[{"period":"2026001"}]']
    negative_pool._CONTEXT_CACHE.clear()
