# -*- coding: utf-8 -*-
"""Stage120: 从快乐8 现有回测产物抽取"可投注资产"逐期净收益序列。

资产选取规则 (防 cherry-pick):
  a) 生产链实际在用的玩法 (stage57 forward 推荐 / stage109 synthesis 主策略)
  b) stage57 全 153 配置 ROI 中位数配置 (代表"普通配置")
  c) stage57 top-1 配置 (必须标 max-of-N 警示, Stage75)
  d) 随机票基线 (同玩法随机选号, 真实开奖 + 已校核 PAYOUT_TABLES)

诚实红线: 双 EV 锚点 (实证回测 30 期小样本 vs 结构随机票解析下限);
任何数据缺口写入 log; 不静默吞错。
"""
from __future__ import annotations

import glob
import json
import random
import sys
from itertools import combinations
from math import comb
from pathlib import Path

ROOT = Path("F:/桌面/彩票预测/co-llm")
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES  # noqa: E402  已校核 2026-05-25

OUT_PATH = ROOT / "experiments/stage120_unified_allocation/assets/keno8_assets.json"
STAGE57_REPORT = ROOT / "reports/stage57_wheeling/stage57_report.json"
STAGE109_GLOB = str(
    ROOT / "reports/experiments/v149_stage109_purchase_strategy_synthesis_*"
    "/stage109_purchase_strategy_synthesis_report.json"
)
HISTORY = ROOT / "data/raw/keno8_history.json"

TICKET_PRICE = 2.0
DRAW_SIZE = 20
NUMBER_MAX = 80
RANDOM_SEED = 20260611  # 固定种子保证可复现
LOG: list[str] = []


def structural_ev_per_yuan(play: str) -> float:
    """结构随机票 EV (净, 每元投注), 超几何解析精确值。

    任意复式/胆拖/缩水组合的每张子票都是 k 号票, 在 iid 开奖下
    线性可加 → 组合玩法的每元结构 EV == 单票结构 EV (精确)。
    """
    k = int(play.replace("xuan", ""))
    total = comb(NUMBER_MAX, k)
    ev_gross = sum(
        prize * comb(DRAW_SIZE, h) * comb(NUMBER_MAX - DRAW_SIZE, k - h) / total
        for h, prize in PAYOUT_TABLES[play].items()
        if k - h <= NUMBER_MAX - DRAW_SIZE and h <= k
    )
    return ev_gross / TICKET_PRICE - 1.0


def monte_carlo_check(play: str, n_tickets: int = 200_000) -> float:
    """>=200k 随机票蒙特卡洛交叉验证解析值。"""
    rng = random.Random(RANDOM_SEED + hash(play) % 1000)
    k = int(play.replace("xuan", ""))
    table = PAYOUT_TABLES[play]
    pop = list(range(1, NUMBER_MAX + 1))
    gross = 0.0
    for _ in range(n_tickets):
        draw = set(rng.sample(pop, DRAW_SIZE))
        ticket = rng.sample(pop, k)
        gross += table.get(sum(1 for n in ticket if n in draw), 0.0)
    return gross / (n_tickets * TICKET_PRICE) - 1.0


def load_stage57_config(report: dict, play: str, mode: str, match: dict) -> dict:
    for c in report["configs"]:
        if c["play"] == play and c["mode"] == mode and all(
            c["config"].get(k) == v for k, v in match.items()
        ):
            return c
    raise KeyError(f"stage57 config not found: {play}/{mode}/{match}")


def stage57_asset(cfg: dict, asset_id: str, notes: str) -> dict:
    details = cfg["period_details"]
    stakes = {d["stake"] for d in details}
    if len(stakes) != 1:
        raise ValueError(f"{asset_id}: 每期 stake 不一致 {stakes}")
    periods = [{"period": d["period"], "net": d["net_profit"]} for d in details]
    total_stake = sum(d["stake"] for d in details)
    total_net = sum(d["net_profit"] for d in details)
    if abs(total_net - cfg["total_net"]) > 1e-6:
        raise ValueError(f"{asset_id}: period_details 与 total_net 不一致")
    return {
        "id": asset_id,
        "lottery": "keno8",
        "play": cfg["play"],
        "mode": cfg["mode"],
        "config": cfg["config"],
        "stake_per_period": stakes.pop(),
        "periods": periods,
        "ev_backtest_per_yuan": round(total_net / total_stake, 6),
        "ev_structural_per_yuan": round(structural_ev_per_yuan(cfg["play"]), 6),
        "notes": notes,
    }


def median_config(report: dict) -> dict:
    ranked = sorted(report["configs"], key=lambda c: c["roi"])
    return ranked[len(ranked) // 2]


def stage109_primary_asset() -> dict:
    """v149 stage109 多天快照 union: 主策略 data_line::two_swap5 (xuan5 single x5)。

    注意: Stage106 gate 在全部期内 action=skip → 实际执行序列全 0;
    此处取 hypothetical (未门控) 票面净收益, gate 状态写入 notes。
    """
    by_period: dict[str, float] = {}
    conflicts: list[str] = []
    for path in sorted(glob.glob(STAGE109_GLOB)):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for rec in data["recent_10"]:
            ev = rec.get("primary", {}).get("evaluation", {})
            if not rec.get("actual_available") or ev.get("net") is None:
                continue
            per, net = rec["period"], float(ev["net"])
            if per in by_period and abs(by_period[per] - net) > 1e-6:
                conflicts.append(f"{per}: {by_period[per]} vs {net}")
            by_period[per] = net
            if abs(float(ev["stake"]) - 10.0) > 1e-6:
                raise ValueError(f"stage109 {per}: stake != 10.0")
    if conflicts:
        raise ValueError(f"stage109 快照间净值冲突: {conflicts}")
    periods = [{"period": p, "net": by_period[p]} for p in sorted(by_period)]
    total_net = sum(p["net"] for p in periods)
    LOG.append(
        f"stage109 primary: union {len(periods)} 期已开奖 "
        f"({periods[0]['period']}-{periods[-1]['period']}); 未开奖 pending 期已剔除"
    )
    return {
        "id": "prod_stage109_two_swap5_xuan5",
        "lottery": "keno8",
        "play": "xuan5",
        "mode": "single_x5",
        "config": {"strategy": "data_line::two_swap5", "ticket_count": 5},
        "stake_per_period": 10.0,
        "periods": periods,
        "ev_backtest_per_yuan": round(total_net / (10.0 * len(periods)), 6),
        "ev_structural_per_yuan": round(structural_ev_per_yuan("xuan5"), 6),
        "notes": (
            "生产链 stage109 synthesis 主策略 (data_line::two_swap5, 5 张 xuan5 单式)。"
            "Stage106 gate 在该窗口内全部 skip (实际执行净收益恒 0), 本序列为未门控的票面"
            "hypothetical 净收益, 来自 v149 8 天快照 recent_10 union (2026134-2026150)。"
        ),
    }


def random_baseline(
    *, asset_id: str, play: str, periods_draws: list[tuple[str, set[int]]],
    tickets_fn, n_tickets: int, notes: str,
) -> dict:
    rng = random.Random(RANDOM_SEED)
    table = PAYOUT_TABLES[play]
    stake = n_tickets * TICKET_PRICE
    periods = []
    for per, draw in periods_draws:
        gross = sum(
            table.get(sum(1 for n in t if n in draw), 0.0) for t in tickets_fn(rng)
        )
        periods.append({"period": per, "net": round(gross - stake, 2)})
    total_net = sum(p["net"] for p in periods)
    return {
        "id": asset_id,
        "lottery": "keno8",
        "play": play,
        "mode": "random_baseline",
        "config": {"seed": RANDOM_SEED, "ticket_count": n_tickets},
        "stake_per_period": stake,
        "periods": periods,
        "ev_backtest_per_yuan": round(total_net / (stake * len(periods)), 6),
        "ev_structural_per_yuan": round(structural_ev_per_yuan(play), 6),
        "notes": notes,
    }


def main() -> None:
    report = json.loads(STAGE57_REPORT.read_text(encoding="utf-8"))
    if report["multiplier"] != 1:
        raise ValueError("stage57 multiplier != 1")

    # --- 真实开奖 (随机基线用), 对齐 stage57 同一 30 期窗口 ---
    history = {r["period"]: set(r["numbers"]) for r in
               json.loads(HISTORY.read_text(encoding="utf-8"))}
    win_lo, win_hi = report["source_info"]["period_range"]
    window = [p for p in sorted(history) if win_lo <= p <= win_hi]
    if len(window) != report["source_info"]["actual_periods_used"]:
        raise ValueError(f"history 窗口期数 {len(window)} != stage57 {report['source_info']}")
    # 交叉验证: history 开奖号 == stage57 period_details.actual_numbers
    probe = report["configs"][0]["period_details"]
    for d in probe:
        if set(d["actual_numbers"]) != history[d["period"]]:
            raise ValueError(f"开奖号不一致: {d['period']}")
    draws = [(p, history[p]) for p in window]

    cfg_dan_wheel = load_stage57_config(
        report, "xuan5", "dan_wheel",
        {"dan_count": 2, "tuo_pool_size": 6, "tuo_guarantee_t": 2})
    cfg_x7_fushi = load_stage57_config(report, "xuan7", "fushi", {"pool_size": 10})
    cfg_top1 = max(report["configs"], key=lambda c: c["roi"])
    cfg_median = median_config(report)

    prod_note = (
        "生产链 stage57 forward 实际推荐玩法; 30 期回测 ROI 为乐观锚点 — 该配置本身经由"
        "同一 30 期回测筛出, 受 Stage75 max-of-N 选择偏差影响, 不可解读为可持续盈利。"
    )
    assets = [
        stage57_asset(cfg_dan_wheel, "prod_xuan5_dan_wheel_2dan6bao2", prod_note),
        stage57_asset(cfg_x7_fushi, "prod_xuan7_fushi_pool10", prod_note),
        stage109_primary_asset(),
        stage57_asset(
            cfg_median, "median_stage57_rank77of153",
            "stage57 全 153 配置 ROI 中位数配置 (代表'普通配置', 防 cherry-pick 对照)。"),
        stage57_asset(
            cfg_top1, "top1_stage57_xuan5_fushi_pool6",
            "max-of-N cherry-picked 上界, Stage75 警示"),
        random_baseline(
            asset_id="random_xuan5_7tickets", play="xuan5", periods_draws=draws,
            tickets_fn=lambda rng: [rng.sample(range(1, 81), 5) for _ in range(7)],
            n_tickets=7,
            notes="随机票基线: 每期 7 张随机 xuan5 单式 (与 dan_wheel 2胆6保2 同注数同 stake), "
                  "真实开奖 + 已校核 PAYOUT_TABLES, seed=20260611。"),
        random_baseline(
            asset_id="random_xuan7_fushi_pool10", play="xuan7", periods_draws=draws,
            tickets_fn=lambda rng: list(combinations(rng.sample(range(1, 81), 10), 7)),
            n_tickets=120,
            notes="随机票基线: 每期随机 10 号池打 xuan7 复式 120 注 (与 prod_xuan7_fushi_pool10 "
                  "同结构同 stake), 真实开奖 + 已校核 PAYOUT_TABLES, seed=20260611。"),
    ]

    # 蒙特卡洛交叉验证解析结构 EV (200k 票)
    mc = {p: monte_carlo_check(p) for p in ("xuan5", "xuan7")}
    for play, mc_ev in mc.items():
        ana = structural_ev_per_yuan(play)
        LOG.append(f"structural EV 交叉验证 {play}: 解析 {ana:.4f} vs MC(200k) {mc_ev:.4f}")

    out = {
        "stage": "stage120_unified_allocation",
        "generated_at": "2026-06-11",
        "sources": {
            "stage57_report": str(STAGE57_REPORT),
            "stage109_snapshots": STAGE109_GLOB,
            "history": str(HISTORY),
            "payout_tables": "src/co_data_mingpan/evaluation/roi.py (2026-05-25 校核版)",
        },
        "honesty_notes": [
            "ev_backtest_per_yuan = 乐观锚点 (30 期或 17 期小样本实证回测)",
            "ev_structural_per_yuan = 悲观下限 (超几何解析, 随机票结构 EV; iid 已被 27 tests 确认)",
            "stage57 窗口 2026099-2026128 为 v83 静态回测; 所有 stage57 配置 ROI 受 max-of-N 选择偏差影响 (Stage75)",
            "融合/分配无法把负 EV 组合成正 EV; 本数据集仅用于分配形态与方差权衡研究",
        ],
        "log": LOG,
        "assets": assets,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for a in assets:
        print(f"{a['id']}: n={len(a['periods'])} stake/期={a['stake_per_period']} "
              f"ev_bt={a['ev_backtest_per_yuan']} ev_struct={a['ev_structural_per_yuan']}")
    for line in LOG:
        print("LOG:", line)
    print("written:", OUT_PATH)


if __name__ == "__main__":
    main()
