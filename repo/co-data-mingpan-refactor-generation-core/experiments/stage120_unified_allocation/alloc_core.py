"""Stage120 统一融合分配器 — 核心数据加载 / bootstrap 采样 / 路径指标库。

诚实口径: 所有资产 ev_per_yuan < 0 (双锚点), 任何凸组合 EV 仍 < 0;
本库只服务于分配形态与方差权衡的量化, 不构成盈利策略。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BUDGET_PER_PERIOD = 100.0   # 元/期, 统一预算 B
HORIZON = 100               # 期
N_PATHS = 20000             # Monte Carlo 路径数 (>= 预注册下限 20000)
MASTER_SEED = 20260611
ZERO_VAR_EPS = 1e-12
KELLY_GRID_STEP = 0.001
KELLY_GRID = np.arange(0.0, 0.999, KELLY_GRID_STEP)
SANITY_REL_TOL = 0.10       # 锚点抽查相对偏差阈值, 超过必须查明原因


@dataclass(frozen=True)
class Asset:
    id: str
    group: str               # "keno8" | "multi"
    lottery: str
    stake_per_period: float
    r_emp: tuple[float, ...]  # 逐期每元净收益 net/stake
    ev_backtest: float
    ev_structural: float


@dataclass(frozen=True)
class SimConfig:
    budget: float = BUDGET_PER_PERIOD
    horizon: int = HORIZON
    n_paths: int = N_PATHS


def _to_assets(payload: dict, group: str) -> list[Asset]:
    assets = []
    for raw in payload["assets"]:
        stake = float(raw["stake_per_period"])
        returns = tuple(float(p["net"]) / stake for p in raw["periods"])
        assets.append(Asset(
            id=raw["id"], group=group, lottery=raw["lottery"],
            stake_per_period=stake, r_emp=returns,
            ev_backtest=float(raw["ev_backtest_per_yuan"]),
            ev_structural=float(raw["ev_structural_per_yuan"]),
        ))
    return assets


def load_assets(assets_dir: Path) -> tuple[list[Asset], dict | None, list[str]]:
    """读取 keno8/multi 资产与 anchors; 文件缺失时显式降级并写 log (不静默)。"""
    log: list[str] = []
    assets: list[Asset] = []
    for fname, group in (("keno8_assets.json", "keno8"), ("multi_assets.json", "multi")):
        fpath = assets_dir / fname
        if not fpath.exists():
            log.append(f"[degraded] {fname} 缺失, 跳过该组资产, 仅用剩余输入继续")
            continue
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        group_assets = _to_assets(payload, group)
        assets.extend(group_assets)
        log.append(f"loaded {fname}: {len(group_assets)} assets")
    anchors_path = assets_dir / "anchors.json"
    anchors = None
    if anchors_path.exists():
        anchors = json.loads(anchors_path.read_text(encoding="utf-8"))
        log.append("loaded anchors.json")
    else:
        log.append("[degraded] anchors.json 缺失, 解析锚点抽查无法执行")
    if not assets:
        raise RuntimeError("keno8_assets.json 与 multi_assets.json 均缺失, 实验无法进行")
    return assets, anchors, log


def track_returns(assets: list[Asset], track: str) -> dict[str, np.ndarray]:
    """track='backtest': 各资产实证逐期分布原样;
    track='structural': keno8 资产整体平移使均值=结构锚 EV (方差不变);
    multi 资产按预注册在两轨均保持实证分布。"""
    out: dict[str, np.ndarray] = {}
    for asset in assets:
        r = np.asarray(asset.r_emp, dtype=float)
        if track == "structural" and asset.group == "keno8":
            r = r + (asset.ev_structural - asset.ev_backtest)
        out[asset.id] = r
    return out


def kelly_fraction(r: np.ndarray) -> float:
    """单资产无约束 Kelly: argmax_{f>=0} E[log(1+f·R)], 经验分布上网格搜索。
    EV<0 时最优 f=0 (不下注)。独立资产联合 Kelly 用逐资产近似, 已在结果注明。"""
    growth = np.log1p(np.outer(KELLY_GRID, r)).mean(axis=1)
    return float(KELLY_GRID[int(np.argmax(growth))])


_NO_BET_METRICS = {
    "expected_final": 0.0, "p_profit": 0.0, "p5": 0.0, "p95": 0.0,
    "median_max_drawdown": 0.0, "mean_net_per_yuan_per_period": 0.0,
    "no_bet": True,
}


def simulate(weights: dict[str, float], returns: dict[str, np.ndarray],
             rng: np.random.Generator, cfg: SimConfig = SimConfig()) -> dict:
    """跨资产独立 bootstrap (物理依据 Stage54/56 跨彩种无相关), 模拟 100 期路径。

    每期净收益 = B * Σ_i w_i * R_i, R_i 从该资产逐期 net/stake 经验分布有放回抽样。
    回撤以累计净值曲线 (起点 0) 的峰值回落计。"""
    active = {k: w for k, w in weights.items() if w > 0}
    if not active:
        return dict(_NO_BET_METRICS)
    per_period = np.zeros((cfg.n_paths, cfg.horizon))
    for asset_id, weight in active.items():
        r = returns[asset_id]
        idx = rng.integers(0, len(r), size=(cfg.n_paths, cfg.horizon))
        per_period += cfg.budget * weight * r[idx]
    cum = np.cumsum(per_period, axis=1)
    final = cum[:, -1]
    peaks = np.maximum.accumulate(np.maximum(cum, 0.0), axis=1)
    max_drawdown = np.max(peaks - cum, axis=1)
    spent_per_period = cfg.budget * sum(active.values())
    return {
        "expected_final": float(final.mean()),
        "p_profit": float((final > 0).mean()),
        "p5": float(np.percentile(final, 5)),
        "p95": float(np.percentile(final, 95)),
        "median_max_drawdown": float(np.median(max_drawdown)),
        "mean_net_per_yuan_per_period": float(final.mean() / (spent_per_period * cfg.horizon)),
        "no_bet": False,
    }


def summarize_assets(assets: list[Asset]) -> list[dict]:
    rows = []
    for asset in assets:
        r = np.asarray(asset.r_emp)
        rows.append({
            "id": asset.id, "group": asset.group, "lottery": asset.lottery,
            "stake_per_period": asset.stake_per_period, "n_periods": len(asset.r_emp),
            "ev_backtest_per_yuan": asset.ev_backtest,
            "ev_structural_per_yuan": asset.ev_structural,
            "emp_mean_per_yuan": float(r.mean()),
            "emp_var_per_yuan2": float(r.var()),
            "zero_variance": bool(r.var() < ZERO_VAR_EPS),
        })
    return rows
