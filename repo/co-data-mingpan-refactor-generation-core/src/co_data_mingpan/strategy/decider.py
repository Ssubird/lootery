"""统一购买策略决策器 —— 把四维(择时/反流行/预算/大奖结构)编排成一份决策。

v2 手册 ``reports/purchase_playbook/honest_purchase_playbook_v2.md`` 的代码化入口,
供 webapp ``/strategy_decider`` 页面与脚本复用。

四维 EV 全程恒负、零号码预测。本模块是"既然要花钱玩,怎么最不亏 / 走运分最多 /
此生百万+ 概率最高 / 何时出手"的决策支持,不是盈利策略。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from co_data_mingpan.strategy import antipopularity as ap
from co_data_mingpan.strategy import budget as bud
from co_data_mingpan.strategy import jackpot_structure as js
from co_data_mingpan.strategy import timing

# Stage121/122 源头产物 (项目根 experiments/)
_REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE121_MODEL_FIT = _REPO_ROOT / "experiments" / "stage121_ssq_antipopularity" / "model_fit.json"
STAGE121_SHOUPAI = _REPO_ROOT / "experiments" / "stage121_ssq_antipopularity" / "shoupai_recommendation.json"
STAGE122_STRUCTURE = _REPO_ROOT / "experiments" / "stage122_multi_ticket_structure" / "structure_results.json"

KENO8_PLAYS = ("xuan1", "xuan2", "xuan3", "xuan4", "xuan5", "xuan6", "xuan7", "xuan8", "xuan9", "xuan10")
JACKPOT_DEFAULT_YEARS = 50
JACKPOT_K_GRID = (1, 3, 5, 16)


@dataclass(frozen=True)
class DeciderPaths:
    """产物路径 (依赖注入,便于测试)。"""

    model_fit: Path = STAGE121_MODEL_FIT
    shoupai: Path = STAGE121_SHOUPAI
    structure: Path = STAGE122_STRUCTURE


def keno8_play_ranking() -> list[dict[str, object]]:
    """快乐8 各玩法 RTP 排名(选四最高,选九最差)。"""
    rows = [
        {
            "play": play,
            "rtp": timing.keno8_play_rtp(play),
            "ev_per_2yuan": round((timing.keno8_play_rtp(play) - 1.0) * 2.0, 4),
        }
        for play in KENO8_PLAYS
    ]
    return sorted(rows, key=lambda r: r["rtp"], reverse=True)


def timing_decisions(*, ssq_pool_yi: float, dlt_pool_yi: float, is_paijiang: bool, budget: float, periods: int) -> dict:
    """三彩种出手决策(快乐8 选四 + 双色球 + 大乐透)。"""
    return {
        "keno8": timing.keno8_window("xuan4"),
        "ssq": timing.jackpot_window("ssq", pool_yi=ssq_pool_yi, is_paijiang=is_paijiang, budget=budget, planned_periods=periods),
        "dlt": timing.jackpot_window("dlt", pool_yi=dlt_pool_yi, is_paijiang=is_paijiang, budget=budget, planned_periods=periods),
    }


def antipopularity_picks(paths: DeciderPaths | None = None) -> dict:
    """反流行守号:committed 5 注 + 复算分,快乐8 反流行价值 = 0 的诚实否定。"""
    paths = paths or DeciderPaths()
    model = ap.load_popularity_model(paths.model_fit)
    shoupai = json.loads(paths.shoupai.read_text(encoding="utf-8"))
    picks = []
    for rec in shoupai.get("recommendations", []):
        cs = ap.crowding_score(rec["reds"], rec["blue"], model)
        picks.append({"reds": cs.reds, "blue": cs.blue, "score": cs.score})
    return {
        "picks": picks,
        "cold_blue_pool": shoupai.get("cold_blue_pool", []),
        "oos_lift": shoupai.get("model_validation", {}).get("lift_hot_vs_cold_actual"),
        # 反流行对快乐8的影响上限实测为 0.34% of stake,可视为 0 -- 但理由不是"不分池"。
        # 官方规则第十六条把「选十中十」定为浮动奖,第二十条按注均分、单注封顶500万;
        # 2104 期实测该封顶在 97.6% 的中奖期生效,该档仅占 RTP 3.89%,最坏拥挤惩罚 8.84%。
        "keno8_antipop_ev": 0.0,
        "keno8_note": (
            "快乐8「选十中十」确实是浮动奖(规则第16/20条,按注均分,封顶500万),"
            "但封顶在 97.6% 的中奖期生效,该档仅占 RTP 3.89%,反流行影响上限 0.34% -> 视为 0。"
            "选一至选九与选十的其余档位为固定奖,中奖人数不改赔付。"
        ),
    }


def jackpot_structure_grid(*, years: int = JACKPOT_DEFAULT_YEARS, track: str = js.TRACK_CONSERVATIVE, paths: DeciderPaths | None = None) -> dict:
    """各预算档(K=1/3/5/16)的最优大奖结构 + 百万倍数。"""
    paths = paths or DeciderPaths()
    cells = js.load_structure_cells(paths.structure)
    rows = []
    for k in JACKPOT_K_GRID:
        best = js.best_structure_for_budget(cells, k=k, years=years, track=track)
        uplift = js.million_uplift(cells, k=k, years=years, track=track)
        if best is None:
            continue
        rows.append({
            "k": k,
            "spend_per_period": k * 2,
            "structure": best.structure,
            "g": best.g,
            "b": best.b,
            "p_jackpot": js.single_period_jackpot_prob(k),
            "p_ge_1m": best.p_ge_1m,
            "uplift_x": uplift["uplift_x"] if uplift else None,
            "e_net": best.e_net,
        })
    return {
        "years": years,
        "track": track,
        "denominator": js.jackpot_denominator(),
        "rows": rows,
    }


def annual_budget_plan(budget: float, allocations: Sequence[bud.Allocation]) -> bud.BudgetPlan:
    """年度预算计划(委托 budget 模块)。"""
    return bud.build_budget_plan(budget, allocations)
