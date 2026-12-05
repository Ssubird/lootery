"""Tests for the multi-lottery honest wheeling package.

Covers the honest invariants that must never silently break:
  - prize tables match the cross-verified anchors
  - random EV is always negative (house edge)
  - parsing validates zone ranges
  - cover-pattern cache == direct greedy cover (no shortcut corruption)
  - floating top prizes recorded as 0 (ROI lower bound)
"""

from __future__ import annotations

from math import comb, perm

import pytest

from co_data_mingpan.multi_lottery import evaluation as ev
from co_data_mingpan.multi_lottery import builders, history, plays
from co_data_mingpan.multi_lottery.specs import (
    THREED_PRIZES,
    get_spec,
    sevenlc_prize,
    ssq_prize,
)


# --- prize table anchors (cross-verified 2026-05-31) ------------------

def test_ssq_fixed_prize_anchors():
    assert ssq_prize(5, True) == 3000.0   # 三等
    assert ssq_prize(5, False) == 200.0   # 四等
    assert ssq_prize(4, True) == 200.0    # 四等
    assert ssq_prize(4, False) == 10.0    # 五等
    assert ssq_prize(3, True) == 10.0     # 五等
    assert ssq_prize(0, True) == 5.0      # 六等（中蓝即中）
    assert ssq_prize(2, False) == 0.0     # 不中


def test_ssq_floating_top_recorded_zero():
    assert ssq_prize(6, True) == 0.0      # 一等浮动 → 下界
    assert ssq_prize(6, False) == 0.0     # 二等浮动 → 下界


def test_sevenlc_fixed_prize_anchors():
    assert sevenlc_prize(5, True) == 200.0   # 四等
    assert sevenlc_prize(5, False) == 50.0   # 五等
    assert sevenlc_prize(4, True) == 10.0    # 六等
    assert sevenlc_prize(4, False) == 5.0    # 七等
    assert sevenlc_prize(3, True) == 0.0     # 不中


def test_sevenlc_floating_top_recorded_zero():
    assert sevenlc_prize(7, False) == 0.0    # 一等
    assert sevenlc_prize(6, True) == 0.0     # 二等
    assert sevenlc_prize(6, False) == 0.0    # 三等


def test_threed_prize_anchors():
    assert THREED_PRIZES["zhixuan"] == 1040.0
    assert THREED_PRIZES["zu3"] == 346.0
    assert THREED_PRIZES["zu6"] == 173.0


# --- house edge: random EV always negative ----------------------------

@pytest.mark.parametrize("key", ["ssq", "7lc"])
def test_random_ev_negative_single_zone(key):
    payload = ev.random_expected_roi(key)
    assert payload["expected_roi"] < 0, f"{key} EV must be negative"


def test_threed_random_ev_matches_return_rate():
    payload = ev.random_expected_roi("3d")
    # 固定奖、无浮动 → EV 应精确反映约 -48% 庄家边
    for mode in ("zhixuan", "zu3", "zu6"):
        assert -0.49 < payload[mode]["expected_roi"] < -0.47


# --- parsing validation ----------------------------------------------

def test_parse_line_validates_zone_range():
    spec = get_spec("ssq")
    # red 34 out of [1,33] must raise
    bad = "2026001 2026-01-01 34 10 11 12 13 14 7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    with pytest.raises(ValueError):
        history.parse_line(spec, bad)


def test_parse_line_ssq_ok():
    spec = get_spec("ssq")
    line = "2026001 2026-01-01 01 10 22 24 28 30 07 " + " ".join(["0"] * 22)
    rec = history.parse_line(spec, line)
    assert rec["main"] == [1, 10, 22, 24, 28, 30]
    assert rec["special"] == 7


def test_parse_3d_allows_duplicate_digits():
    spec = get_spec("3d")
    line = "2026001 2026-01-01 0 8 0 " + " ".join(["0"] * 12)
    rec = history.parse_line(spec, line)
    assert rec["main"] == [0, 8, 0]   # positional → duplicates allowed
    assert rec["special"] is None


def test_parse_set_lottery_rejects_duplicate():
    spec = get_spec("7lc")
    line = "2026001 2026-01-01 05 05 14 15 18 22 27 11 " + " ".join(["0"] * 16)
    with pytest.raises(ValueError):
        history.parse_line(spec, line)


# --- cover-pattern cache correctness ----------------------------------

def test_cover_pattern_matches_direct_greedy():
    from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
    pool = [11, 22, 33, 44, 55, 66, 77]
    direct = greedy_cover_tickets(pool, k=3, t=2)
    cached = plays.cover_tickets_on_pool(pool, k=3, t=2)
    assert set(direct) == set(cached)


# --- ticket-count invariants per play ---------------------------------

def test_ssq_fushi_ticket_count():
    cfg = next(c for c in plays.plays_for("ssq") if c.play == "红复式 9+1")
    pool = list(range(1, 15))
    tickets = builders._build_main_tickets(cfg, pool, k=6)
    assert len(tickets) == comb(9, 6)


def test_threed_zhixuan_fushi_uses_permutations():
    cfg = next(c for c in plays.plays_for("3d") if c.play == "直选复式(5码)")
    res = builders.evaluate_config(
        cfg, red_pool=[1, 2, 3, 4, 5], blue_pool=[],
        draw_main=[1, 2, 3], draw_special=None,
    )
    assert res.bet_count == perm(5, 3)   # 60 ordered tickets


def test_threed_positional_user_scenario():
    """用户场景：百{1,3,5,7,8,9} 十{4,5,6,7,8,9} 个{1,2,3,4,5,6} → 6×6×6=216 注，
    各位分别命中即中直选 1040。"""
    pos = [[1, 3, 5, 7, 8, 9], [4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6]]
    hit = plays.evaluate_positional_3d(pos, [5, 6, 3])   # 各位都在候选内
    assert hit.bet_count == 216
    assert hit.gross_prize == 1040.0
    miss = plays.evaluate_positional_3d(pos, [0, 6, 3])  # 百位 0 不在候选
    assert miss.gross_prize == 0.0
    assert miss.bet_count == 216


def test_threed_positional_allows_cross_position_repeat():
    """同一数字可在不同位出现（3D 位置型），笛卡尔积不去重。"""
    pos = [[5], [5], [5]]
    res = plays.evaluate_positional_3d(pos, [5, 5, 5])  # 豹子 555
    assert res.bet_count == 1
    assert res.gross_prize == 1040.0  # 直选不受豹子影响


def test_threed_positional_in_catalog_backtest():
    """位置复式进了 3d 玩法目录且能跑回测（recency per-position 池）。"""
    from pathlib import Path
    from co_data_mingpan.multi_lottery import backtest
    p = Path("data/raw/multi_lottery/3d_history.json")
    if not p.exists():
        pytest.skip("3d history not materialized")
    recs = history.load_existing(p)
    if not recs:
        pytest.skip("3d history not materialized")
    cfg = next(c for c in plays.plays_for("3d") if c.mode == "zhixuan_pos" and c.params["pos_widths"] == [6, 6, 6])
    summary = backtest.backtest_config(cfg, recs, window=60, multiplier=1)
    assert summary is not None
    assert summary["ticket_count_per_period"] == 216
    assert summary["roi"] < 0  # 庄家边 → 必负


def test_evaluate_two_zone_hits_third_prize():
    spec = get_spec("ssq")
    # ticket reds {1..6}, draw 5 of them + matching blue → 三等 3000
    res = ev.evaluate_two_zone(
        spec, [(1, 2, 3, 4, 5, 6)], [7],
        draw_main=[1, 2, 3, 4, 5, 30], draw_special=7,
    )
    assert res.gross_prize == 3000.0
    assert res.bet_count == 1


# --- 体彩 dlt / pl3 / pl5 ---------------------------------------------

def test_dlt_prize_anchors():
    from co_data_mingpan.multi_lottery.specs import dlt_prize
    assert dlt_prize(5, 2) == 0.0       # 一等浮动 → 下界
    assert dlt_prize(5, 1) == 0.0       # 二等浮动
    assert dlt_prize(5, 0) == 10000.0   # 三等
    assert dlt_prize(4, 2) == 3000.0    # 四等
    assert dlt_prize(4, 1) == 300.0     # 五等
    assert dlt_prize(3, 2) == 200.0     # 六等
    assert dlt_prize(4, 0) == 100.0     # 七等
    assert dlt_prize(3, 1) == 15.0      # 八等
    assert dlt_prize(2, 2) == 15.0      # 八等
    assert dlt_prize(0, 2) == 5.0       # 九等
    assert dlt_prize(2, 0) == 0.0       # 不中


def test_dlt_dual_zone_evaluation():
    # front {1..5} all hit + back {10,11} both hit → would be 一等(浮动记0)
    res = ev.evaluate_dlt([(1, 2, 3, 4, 5)], [(10, 11)], [1, 2, 3, 4, 5], [10, 11])
    assert res.bet_count == 1
    assert res.gross_prize == 0.0  # 一等浮动
    # 4 front + 0 back → 七等 100
    res2 = ev.evaluate_dlt([(1, 2, 3, 4, 9)], [(10, 11)], [1, 2, 3, 4, 5], [7, 8])
    assert res2.gross_prize == 100.0


def test_dlt_backtest_runs_negative():
    from pathlib import Path
    from co_data_mingpan.multi_lottery import backtest
    p = Path("data/raw/multi_lottery/dlt_history.json")
    if not p.exists():
        pytest.skip("dlt history not materialized")
    recs = history.load_existing(p)
    if not recs:
        pytest.skip("dlt history not materialized")
    summary = backtest.backtest_config(
        next(c for c in plays.plays_for("dlt") if c.play == "单式 5+2"),
        recs, window=60, multiplier=1,
    )
    assert summary is not None and summary["roi"] < 0


def test_pl5_zhixuan_exact_match_only():
    res = ev.evaluate_pl5_zhixuan([(4, 2, 1, 7, 8)], [4, 2, 1, 7, 8])
    assert res.gross_prize == 100000.0
    res2 = ev.evaluate_pl5_zhixuan([(4, 2, 1, 7, 8)], [4, 2, 1, 8, 7])  # 顺序不同
    assert res2.gross_prize == 0.0


def test_pl3_reuses_3d_prizes_and_is_negative():
    """排列三与3D同构：直选1040；随机EV与3d一致(-48%)。"""
    pl3 = ev.random_expected_roi("pl3")
    assert -0.49 < pl3["zhixuan"]["expected_roi"] < -0.47
    # 直选位置命中
    res = ev.evaluate_3d_zhixuan([(4, 2, 1)], [4, 2, 1], multiplier=1)
    assert res.gross_prize == 1040.0


def test_all_six_lotteries_have_catalog_and_negative_ev():
    from co_data_mingpan.multi_lottery.specs import SPECS
    assert set(SPECS) == {"ssq", "3d", "7lc", "dlt", "pl3", "pl5"}
    for key in SPECS:
        plays_list = plays.plays_for(key)
        assert len(plays_list) >= 3
        evp = ev.random_expected_roi(key)
        rois = ([evp["expected_roi"]] if "expected_roi" in evp
                else [v["expected_roi"] for v in evp.values()])
        assert all(r < 0 for r in rois), f"{key} EV must be negative"


# --- 7lc special号自覆盖语义（修复 blocker：恒命中 bug） ----------------

def test_sevenlc_special_hit_only_when_in_ticket():
    spec = get_spec("7lc")
    ticket = (1, 2, 3, 4, 5, 6, 7)  # 选了 7 个基本号
    # 开奖 5 个命中 + 特别号 11 不在票内 → 应为五等 50（不是四等 200）
    res = ev.evaluate_two_zone(
        spec, [ticket], [], draw_main=[1, 2, 3, 4, 5, 20, 21], draw_special=11,
    )
    assert res.gross_prize == 50.0
    assert res.bet_count == 1  # 7lc 无 blue 维度，每张主票 1 注


def test_sevenlc_special_hit_when_special_in_ticket():
    spec = get_spec("7lc")
    ticket = (1, 2, 3, 4, 5, 6, 11)  # 特别号 11 在票内
    # 命中 5 基本(1-5) + 特别号 11 在票内 → 四等 200
    res = ev.evaluate_two_zone(
        spec, [ticket], [], draw_main=[1, 2, 3, 4, 5, 20, 21], draw_special=11,
    )
    assert res.gross_prize == 200.0


def test_sevenlc_backtest_roi_near_ev_anchor():
    """修复后 7lc 回测 ROI 不应远超随机 EV 锚点（曾因恒命中虚高 2.45×）。"""
    from pathlib import Path
    from co_data_mingpan.multi_lottery import backtest
    p = Path("data/raw/multi_lottery/7lc_history.json")
    if not p.exists():
        pytest.skip("7lc history not materialized")
    recs = history.load_existing(p)
    if not recs:
        pytest.skip("7lc history not materialized")
    rep = backtest.run_lottery("7lc", recs, window=80, multiplier=1, null_top_n=2)
    anchor = rep["random_ticket_ev"]["expected_roi"]  # ≈ -0.83
    best = max(c["roi"] for c in rep["configs"])
    # best 不应离 EV 锚点太远（修复前 best≈-0.43 远高于 -0.83；修复后应回落）
    assert best < anchor + 0.35, f"7lc best ROI {best} 离 EV 锚点 {anchor} 过远，特别号判定可能又错"


# --- 退化输入显式拒绝（修复 silent-fake-summary） ---------------------

def test_empty_history_rejected_not_silent():
    from co_data_mingpan.multi_lottery import backtest
    rep = backtest.run_lottery("ssq", [], window=100, null_top_n=2)
    assert rep["config_count"] == 0  # 不产出 0 期假摘要
    assert rep["profitable_count"] == 0


def test_single_record_history_rejected():
    from co_data_mingpan.multi_lottery import backtest
    one = [{"period": "2026001", "main": [1, 2, 3, 4, 5, 6], "special": 7}]
    cfg = next(c for c in plays.plays_for("ssq") if c.mode == "single")
    assert backtest.backtest_config(cfg, one, window=100) is None
