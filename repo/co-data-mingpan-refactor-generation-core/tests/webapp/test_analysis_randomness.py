from webapp.services.analysis_randomness import audit_view


def test_audit_view_preserves_zero_q_value() -> None:
    view = audit_view({
        "window": 600,
        "sources": [{"name": "equal_blend", "avg_hits": 3.2, "mean_excess": 0.2, "q_fdr": 0.0}],
        "reality_check": {"p_data_snooping": 0.0},
    })
    assert view["q"] == 0.0
    assert view["reality_p"] == 0.0
