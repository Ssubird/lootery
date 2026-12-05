"""Tests for webapp.services.bets_log — user bets schema (30 期 + 金额 + 时间)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect all webapp.config runtime paths to tmp_path."""
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    history = tmp_path / "keno8_history.json"
    history.write_text(
        json.dumps([
            {"period": "2026100", "numbers": [1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35]},
            {"period": "2026101", "numbers": [1, 2, 3, 4, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75]},
        ]),
        encoding="utf-8",
    )

    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "MODEL_STATE", runtime / "model_state.json")
    monkeypatch.setattr(cfg, "USER_PREFS", runtime / "user_prefs.json")
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")
    monkeypatch.setattr(cfg, "HISTORY_PATH", history)
    monkeypatch.setattr(cfg, "BET_OUTCOME_JOIN_PERIODS", 30)

    import webapp.services.bets_log as bets_log
    importlib.reload(bets_log)
    return bets_log


def test_parse_tickets_single(isolated_runtime) -> None:
    bets_log = isolated_runtime
    tickets = bets_log.parse_tickets("01 02 03 04 05")
    assert tickets == ((1, 2, 3, 4, 5),)


def test_parse_tickets_multiple(isolated_runtime) -> None:
    bets_log = isolated_runtime
    tickets = bets_log.parse_tickets("01 02 03 04 05; 06 07 08 09 10")
    assert len(tickets) == 2
    assert tickets[1] == (6, 7, 8, 9, 10)


def test_parse_tickets_rejects_duplicates(isolated_runtime) -> None:
    bets_log = isolated_runtime
    with pytest.raises(ValueError, match="duplicates"):
        bets_log.parse_tickets("01 02 03 03 05")


def test_parse_tickets_rejects_out_of_range(isolated_runtime) -> None:
    bets_log = isolated_runtime
    with pytest.raises(ValueError, match="out of range"):
        bets_log.parse_tickets("01 02 03 04 99")


def test_parse_tickets_rejects_wrong_count(isolated_runtime) -> None:
    bets_log = isolated_runtime
    with pytest.raises(ValueError, match="must have 5 numbers"):
        bets_log.parse_tickets("01 02 03")


def test_append_creates_log(isolated_runtime) -> None:
    bets_log = isolated_runtime
    bet = bets_log.append(
        period="2026128",
        tickets=((1, 2, 3, 4, 5),),
        purchase_time="2026-05-20T09:00:00+00:00",
        purchase_status="accepted",
        stake_per_ticket=2.0,
        note="test",
    )
    assert bet.total_stake == 2.0
    assert bet.purchase_status == "accepted"
    assert bet.bet_id

    import webapp.config as cfg
    rows = [json.loads(line) for line in cfg.USER_BETS_LOG.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["period"] == "2026128"
    assert rows[0]["total_stake"] == 2.0
    assert rows[0]["purchase_time"] == "2026-05-20T09:00:00+00:00"


def test_append_rejects_invalid_status(isolated_runtime) -> None:
    bets_log = isolated_runtime
    with pytest.raises(ValueError, match="purchase_status"):
        bets_log.append(
            period="2026128",
            tickets=((1, 2, 3, 4, 5),),
            purchase_status="bogus",
        )


def test_list_enriched_with_settled_bet(isolated_runtime) -> None:
    bets_log = isolated_runtime
    # Ticket [1,2,3,4,5] vs draw [1,2,3,4,5,...] → 5 hits → 50000 payout
    bets_log.append(
        period="2026100",
        tickets=((1, 2, 3, 4, 5),),
        purchase_status="accepted",
        stake_per_ticket=2.0,
    )
    enriched = bets_log.list_enriched(window=30)
    assert len(enriched) == 1
    row = enriched[0]
    assert row["actual_numbers"][0] == 1
    assert row["hit5_count"] == 1
    assert row["total_payout"] == 50000
    assert row["net_profit"] == 50000 - 2.0


def test_list_enriched_unsettled(isolated_runtime) -> None:
    bets_log = isolated_runtime
    bets_log.append(
        period="2026999",  # never drawn
        tickets=((1, 2, 3, 4, 5),),
        purchase_status="accepted",
        stake_per_ticket=2.0,
    )
    enriched = bets_log.list_enriched(window=30)
    assert enriched[0]["actual_numbers"] is None
    assert enriched[0]["net_profit"] is None


def test_aggregate_excludes_non_accepted(isolated_runtime) -> None:
    bets_log = isolated_runtime
    bets_log.append(period="2026100", tickets=((1, 2, 3, 4, 5),),
                    purchase_status="accepted", stake_per_ticket=2.0)
    bets_log.append(period="2026101", tickets=((1, 2, 3, 4, 5),),
                    purchase_status="rejected_by_platform", stake_per_ticket=2.0)
    bets_log.append(period="2026101", tickets=((1, 2, 3, 4, 5),),
                    purchase_status="not_bought", stake_per_ticket=2.0)
    agg = bets_log.aggregate(window=30)
    assert agg["bets_total"] == 1
    assert agg["total_stake"] == 2.0
    assert agg["net_profit"] == 50000 - 2.0
