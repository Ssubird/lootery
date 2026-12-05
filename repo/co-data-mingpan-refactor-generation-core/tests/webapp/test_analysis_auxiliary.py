from webapp.services.analysis_overview import _auxiliary_view, _research_status


def test_auxiliary_ticket_uses_current_main_and_live_cold_supplement() -> None:
    main = {
        "target_period": "2026226",
        "stale": False,
        "numbers": [{"value": value} for value in ("03", "08", "13", "14", "21")],
    }
    cold = {
        "exists": True,
        "period_range": ["2026176", "2026225"],
        "items": [{"value": value} for value in ("08", "52", "63")],
    }
    kill = {"exists": True, "target_period": "2026226"}

    result = _auxiliary_view(main, cold, kill, "2026226")

    assert result["ready"] is True
    assert [cell["value"] for cell in result["numbers"]] == ["03", "08", "13", "14", "21", "52"]
    assert result["cold_supplement"] == "52"


def test_auxiliary_ticket_exposes_period_mismatch() -> None:
    main = {
        "target_period": "2026226",
        "stale": False,
        "numbers": [{"value": value} for value in ("03", "08", "13", "14", "21")],
    }
    cold = {
        "exists": True,
        "period_range": ["2026176", "2026225"],
        "items": [{"value": "52"}],
    }
    kill = {"exists": True, "target_period": "2026225"}

    result = _auxiliary_view(main, cold, kill, "2026226")

    assert result["ready"] is False
    assert result["kill_period"] == "2026225"


def test_research_status_distinguishes_fixed_evidence_from_current_audit() -> None:
    result = _research_status(
        "2026229",
        source_anchor={"exists": True, "current": {"target": "2026207"}},
        focused_anchor={"exists": True, "scope": {"current_target_period": "2026207"}},
        shadow_evidence={"exists": True, "scope": {"current_target_period": "2026207"}},
        randomness={"exists": True, "target_period": "2026229"},
        contamination={"exists": True},
    )

    assert result["complete"] is True
    assert result["ready_count"] == 5
    assert result["items"][0]["detail"] == "固定证据 · 报告期 2026207"


def test_research_status_still_marks_current_audit_stale() -> None:
    result = _research_status(
        "2026229",
        source_anchor={"exists": True, "current": {"target": "2026207"}},
        focused_anchor={"exists": True, "scope": {"current_target_period": "2026207"}},
        shadow_evidence={"exists": True, "scope": {"current_target_period": "2026207"}},
        randomness={"exists": True, "target_period": "2026228"},
        contamination={"exists": True},
    )

    assert result["complete"] is False
    assert result["items"][3]["state"] == "stale"
