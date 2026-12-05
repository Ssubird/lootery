"""run_guard unit tests."""

from __future__ import annotations

import pytest

from co_data_mingpan.evaluation.run_guard import (
    FalsifiedSignalError,
    assert_not_falsified,
    check_signals,
    list_falsified,
    lookup,
)


def test_lookup_known_alias_returns_record() -> None:
    record = lookup("gap_cold")
    assert record is not None
    assert record.family == "short_term_trailing_hit_rate"
    assert "stage44" in record.stage


def test_lookup_case_insensitive() -> None:
    assert lookup("MOTIF8_W120") is not None
    assert lookup("Hot_Ticket") is not None


def test_lookup_unknown_returns_none() -> None:
    assert lookup("brand_new_signal_xyz") is None


def test_assert_raises_on_falsified() -> None:
    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("trailing_K50_hit4plus_rate", context="stage46_router")
    msg = str(excinfo.value)
    assert "stage44" in msg
    assert "stage46_router" in msg
    assert "LOTTERYGPT_RUN_GUARD=off" in msg


def test_assert_warn_does_not_raise(capsys: pytest.CaptureFixture[str]) -> None:
    assert_not_falsified("freq120", context="stage45_audit", mode="warn")
    captured = capsys.readouterr()
    assert "run_guard" in captured.err
    assert "freq120" in captured.err


def test_assert_disabled_by_env(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("LOTTERYGPT_RUN_GUARD", "off")
    assert_not_falsified("motif_lookahead")
    assert "motif_lookahead" in capsys.readouterr().err


def test_assert_clean_signal_does_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    assert_not_falsified("portfolio_dpp_v1")
    assert capsys.readouterr().err == ""


def test_check_signals_returns_only_hits() -> None:
    report = check_signals(["portfolio_dpp_v1", "gap_cold", "bocpd_runlength", "motif8_w120"])
    assert report.has_hits is True
    hit_names = {name for name, _ in report.hits}
    assert hit_names == {"gap_cold", "motif8_w120"}


def test_check_signals_no_hits() -> None:
    report = check_signals(["bocpd_runlength", "dpp_kernel"])
    assert report.has_hits is False
    assert "OK" in report.format()


def test_list_falsified_covers_all_8_families() -> None:
    families = {record.family for record in list_falsified()}
    expected = {
        "hot_historical_ticket",
        "pair_lift_hub_score",
        "set_level_hgbt",
        "short_term_trailing_hit_rate",
        "short_term_ewma_reversion",
        "mingpan_iztro_solo_or_fusion",
        "uniform_count_distribution",
        "residual_top3_fill2_augmentation",
        "motif_lookahead_training_injection",
    }
    assert expected.issubset(families)


def test_dynamic_source_weighting_is_permanently_blocked() -> None:
    for alias in (
        "dynamic_source_weighting",
        "randomness_aware_weighting",
        "adaptive_source_weighting",
        "rolling_source_weights",
        "shrinkage_source_weights",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "dynamic_source_weighting"

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("dynamic_source_weighting", context="production_fusion")
    message = str(excinfo.value)
    assert "lambda=0.97" in message
    assert "observation-only" in message


def test_stage53_mingpan_delta_t_falsified() -> None:
    """Stage53 phase1 (2026-05-24) 把 'Δt 偏移命盘超参' 加入 falsified 清单。"""
    for alias in (
        "mingpan_delta_t",
        "mingpan_birthday_offset",
        "stage53_mingpan_delta_t",
        "mingpan_pillar_offset_search",
        "mingpan_param_search_delta_t",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "mingpan_param_search_delta_t"
        assert "stage53" in record.stage

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("mingpan_delta_t", context="stage54_audit")
    assert "stage53" in str(excinfo.value)
    assert "60 distinct mingpan configs" in str(excinfo.value)


def test_stage54_cross_lottery_falsified() -> None:
    """Stage54 phase1 (2026-05-24) 把 '跨彩种 RNG 相关性' 加入 falsified 清单。"""
    for alias in (
        "cross_lottery_corr",
        "lottery_cross_correlation",
        "shared_rng_lottery",
        "cross_lottery_hash_xor",
        "stage54_cross_lottery",
        "cross_lottery_rng_correlation",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "cross_lottery_rng_correlation"
        assert "stage54" in record.stage

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("cross_lottery_corr", context="stage55_audit")
    msg = str(excinfo.value)
    assert "stage54" in msg
    assert "kl8" in msg


def test_stage78_swap_budget_falsified() -> None:
    """Stage78 (2026-05-28) 把 Stage75 192 swap_budget 配置加入 falsified 清单。"""
    for alias in (
        "swap_budget",
        "swap_budget_rerank",
        "conservative_insert",
        "consensus_insert",
        "pair_insert",
        "pairwise_insert",
        "blend_insert",
        "organic_insert",
        "kill_main",
        "stage75_swap_budget",
        "stage73_rerank_plan",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "swap_budget_rerank"
        assert "stage78" in record.stage

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("swap_budget", context="stage79_audit")
    msg = str(excinfo.value)
    assert "stage78" in msg
    assert "Bonferroni" in msg
    assert "0.9972" in msg


def test_stage80a_single_source_falsified() -> None:
    """Stage80a (2026-05-28) 把 6 个 stand-alone source 加入 falsified 清单。"""
    for alias in (
        "pair_lift_w240",
        "organic_purchase",
        "organic_balanced",
        "blend_pair_organic",
        "pairwise_model",
        "dbscan_hot_kill",
        "stage80a_single_source",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "single_source_standalone_rerank"
        assert "stage80a" in record.stage

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("pair_lift_w240", context="stage80b_audit")
    msg = str(excinfo.value)
    assert "stage80a" in msg
    assert "0 过 Bonferroni" in msg


def test_path1_multiplier_doubling_falsified() -> None:
    """Path1 (2026-05-28) stage22b --multiplier 5→10 概念性失败：
    multiplier 只控 stake，不扩 candidate ticket pool。"""
    for alias in (
        "stage22b_multiplier",
        "multiplier_doubling",
        "multiplier_10",
        "stage22b_ticket_pool_expand_via_multiplier",
        "path1_multiplier10",
        "stage22b_multiplier_doubling",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "stage22b_multiplier_doubling"

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("multiplier_doubling", context="future_stage_audit")
    msg = str(excinfo.value)
    assert "2400/2400" in msg
    assert "candidate ticket pool 完全不变" in msg


def test_path4_candidate_pool_expansion_falsified() -> None:
    """Path4 (2026-05-28) stage39 CandidatePoolConfig target_size 100→200 实测无 edge：
    ml_verifier hit≥4 rate 反而 6.25%→5.83%，paired bootstrap p=0.389。"""
    for alias in (
        "candidate_pool_target_200",
        "pool_target_size_double",
        "stage39_pool_expand",
        "path4_pool200",
        "candidate_pool_expansion_simple",
        "candidate_pool_simple_expansion",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "candidate_pool_simple_expansion"

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("candidate_pool_target_200", context="future_stage_audit")
    msg = str(excinfo.value)
    assert "94.57" in msg
    assert "稀释" in msg


def test_path2_candidate_mode_switch_falsified() -> None:
    """Path2 (2026-05-28) stage22b --candidate-mode stage14_full 与默认 fast_gpt_sources
    产生 2400/2400 完全相同 ticket，candidate_mode 在 stage22b 层 no-op。"""
    for alias in (
        "candidate_mode_stage14_full",
        "stage14_full_mode",
        "stage22b_stage14_full",
        "path2_stage14_full",
        "stage22b_candidate_mode_switch",
    ):
        record = lookup(alias)
        assert record is not None, f"alias {alias} not registered"
        assert record.family == "stage22b_candidate_mode_switch"

    with pytest.raises(FalsifiedSignalError) as excinfo:
        assert_not_falsified("stage14_full_mode", context="future_stage_audit")
    msg = str(excinfo.value)
    assert "2400 ticket 100% 相同" in msg
    assert "no-op" in msg
