"""v2 购买策略决策器(src 层四维)单元测试。

覆盖四维:窗口择时 / 反流行 / 预算 / 大奖结构,外加统一 decider 编排。
关键不变量断言:
- 快乐8 选四 RTP 全场最高(仓库超几何精算复算)。
- crowding_score 复算 Stage121 committed 5 注扎堆分到 3 位小数。
- 单期 P(头奖)=K/17,721,088,与排布完全无关(头奖不变量)。
- 四维 EV 全程 < 0(无正 EV 窗口)。
"""
from __future__ import annotations

import json

import pytest

from co_data_mingpan.strategy import antipopularity as ap
from co_data_mingpan.strategy import budget as bud
from co_data_mingpan.strategy import decider
from co_data_mingpan.strategy import jackpot_structure as js
from co_data_mingpan.strategy import timing


# --- 维度1 窗口择时 -------------------------------------------------------
def test_keno8_xuan4_is_highest_rtp_and_negative_ev() -> None:
    ranking = decider.keno8_play_ranking()
    assert ranking[0]["play"] == "xuan4"
    assert ranking[0]["rtp"] == pytest.approx(0.5802, abs=1e-3)
    # 选九/选十(浮动顶奖记 0)是最差两档
    assert {ranking[-1]["play"], ranking[-2]["play"]} == {"xuan9", "xuan10"}
    # 所有玩法 EV/2元 严格为负 —— 无正 EV 窗口
    assert all(r["ev_per_2yuan"] < 0 for r in ranking)


def test_keno8_window_action_buy_and_not_news_anchor() -> None:
    w = timing.keno8_window("xuan4")
    assert w.action == timing.OUT_BUY
    assert w.rtp_is_news_anchor is False  # 仓库精算,非新闻锚点
    assert w.rtp_estimate < 1.0


def test_jackpot_window_pool_bonus_capped_and_news_anchor() -> None:
    # 双色球派奖 0.725 + 福运奖 0.124 = 0.849,被 RTP_CAP=0.80 截断
    w = timing.jackpot_window("ssq", pool_yi=16.0, is_paijiang=True, budget=1200.0, planned_periods=6)
    assert w.rtp_estimate == pytest.approx(timing.RTP_CAP, abs=1e-9)
    assert w.rtp_is_news_anchor is True
    assert w.action == timing.OUT_BUY


def test_jackpot_window_daily_no_pool_is_watch() -> None:
    # 非派奖且奖池未触发 -> 日常 0.50 < WATCH 阈值 -> 观望
    w = timing.jackpot_window("ssq", pool_yi=0.0, is_paijiang=False, budget=1200.0, planned_periods=6)
    assert w.rtp_estimate == pytest.approx(timing.SSQ_DAILY_RTP, abs=1e-9)
    assert w.action == timing.OUT_WATCH


def test_jackpot_window_rejects_unknown_lottery() -> None:
    with pytest.raises(ValueError):
        timing.jackpot_window("keno8", pool_yi=0.0, is_paijiang=False, budget=100.0, planned_periods=1)


# --- 维度2 反流行 ---------------------------------------------------------
def test_crowding_score_reproduces_committed_picks() -> None:
    """复算 Stage121 committed 5 注扎堆分,须与落盘值一致到 3 位小数。"""
    paths = decider.DeciderPaths()
    if not paths.model_fit.exists() or not paths.shoupai.exists():
        pytest.skip("Stage121 local experiment artifacts not materialized")
    model = ap.load_popularity_model(paths.model_fit)
    shoupai = json.loads(paths.shoupai.read_text(encoding="utf-8"))
    recs = shoupai["recommendations"]
    assert len(recs) == 5
    for rec in recs:
        cs = ap.crowding_score(rec["reds"], rec["blue"], model)
        assert cs.score == pytest.approx(rec["crowd_score"], abs=1e-3), (
            f"扎堆分复算偏差: reds={rec['reds']} blue={rec['blue']} "
            f"got={cs.score} expected={rec['crowd_score']}"
        )


def test_crowding_score_validates_input() -> None:
    paths = decider.DeciderPaths()
    if not paths.model_fit.exists():
        pytest.skip("Stage121 local model_fit.json not materialized")
    model = ap.load_popularity_model(paths.model_fit)
    with pytest.raises(ValueError):  # 红球重复 -> 不足 6 个
        ap.crowding_score([1, 1, 2, 3, 4, 5], 1, model)
    with pytest.raises(ValueError):  # 蓝球越界
        ap.crowding_score([1, 2, 3, 4, 5, 6], 17, model)


def test_antipopularity_keno8_ev_is_strictly_zero() -> None:
    paths = decider.DeciderPaths()
    if not paths.model_fit.exists():
        pytest.skip("Stage121 local model_fit.json not materialized")
    picks = decider.antipopularity_picks()
    assert picks["keno8_antipop_ev"] == 0.0  # 固定奖不分池 -> 反流行严格无效
    assert picks["oos_lift"] == pytest.approx(1.546, abs=1e-3)
    assert len(picks["picks"]) == 5


# --- 维度3 预算分配 -------------------------------------------------------
def test_turnaround_concentrate_dominates_diversify() -> None:
    adv = bud.turnaround_advantage()
    # 集中翻身率 > 分散,且砍约 113×(Stage120 锚点)
    assert adv["concentrate_prob"] > adv["diversify_prob"]
    assert adv["ratio_x"] == pytest.approx(112.9, abs=0.5)
    # 集中亏损更少
    assert adv["concentrate_loss_per_10k"] < adv["diversify_loss_per_10k"]


def test_budget_plan_final_value_and_loss() -> None:
    allocs = (
        bud.Allocation("a", 0.5, 0.725, True),
        bud.Allocation("b", 0.5, 0.5802, False),
    )
    plan = bud.build_budget_plan(1000.0, allocs)
    # E[终值] = 500*0.725 + 500*0.5802 = 362.5 + 290.1 = 652.6
    assert plan.expected_final_value == pytest.approx(652.6, abs=1e-2)
    assert plan.expected_loss == pytest.approx(347.4, abs=1e-2)
    assert plan.annual_loss_rate == pytest.approx(0.3474, abs=1e-4)


def test_budget_plan_rejects_overweight() -> None:
    over = (bud.Allocation("a", 0.7, 0.5, False), bud.Allocation("b", 0.5, 0.5, False))
    with pytest.raises(ValueError):
        bud.build_budget_plan(1000.0, over)


def test_budget_plan_buffer_preserved_at_par() -> None:
    # 仅投 50%,缓冲 50% 按原值保留:1000 -> 500*0.5 + 500*1.0 = 750
    plan = bud.build_budget_plan(1000.0, (bud.Allocation("a", 0.5, 0.5, False),))
    assert plan.expected_final_value == pytest.approx(750.0, abs=1e-6)


# --- 维度4 大奖结构 -------------------------------------------------------
def test_jackpot_denominator_is_invariant() -> None:
    assert js.jackpot_denominator() == 17_721_088
    # 单期 P(头奖) = K/分母,与排布无关
    assert js.single_period_jackpot_prob(1) == pytest.approx(1.0 / 17_721_088)
    assert js.single_period_jackpot_prob(5) == pytest.approx(5.0 / 17_721_088)
    # K 注的 P 严格是 1 注的 K 倍(线性,排布不进入)
    assert js.single_period_jackpot_prob(5) == pytest.approx(5 * js.single_period_jackpot_prob(1))


def test_jackpot_single_period_prob_rejects_zero() -> None:
    with pytest.raises(ValueError):
        js.single_period_jackpot_prob(0)


def test_jackpot_structure_grid_bundle_uplifts_million() -> None:
    paths = decider.DeciderPaths()
    if not paths.structure.exists():
        pytest.skip("Stage122 local structure_results.json not materialized")
    grid = decider.jackpot_structure_grid(years=50)
    assert grid["denominator"] == 17_721_088
    by_k = {r["k"]: r for r in grid["rows"]}
    # K=5 bundle 把 P(>=百万) 推过 distinct(uplift > 1)
    assert by_k[5]["structure"] == "bundle"
    assert by_k[5]["uplift_x"] > 1.0
    # P(头奖) 仍是 K/分母,bundle 不改命中概率
    assert by_k[5]["p_jackpot"] == pytest.approx(5.0 / 17_721_088)
    # 所有档 E[net] 深负 —— 结构优化一分不改期望
    assert all(r["e_net"] < 0 for r in grid["rows"])


# --- 统一 decider 编排 ----------------------------------------------------
def test_timing_decisions_covers_three_lotteries() -> None:
    d = decider.timing_decisions(
        ssq_pool_yi=16.0, dlt_pool_yi=8.0, is_paijiang=True, budget=1200.0, periods=6
    )
    assert set(d) == {"keno8", "ssq", "dlt"}
    assert d["keno8"].rtp_is_news_anchor is False
    assert d["ssq"].rtp_is_news_anchor is True
    assert d["dlt"].rtp_is_news_anchor is True
