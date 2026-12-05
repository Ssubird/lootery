"""Stage120 统一融合分配器 — 预注册 6 规则 × 双 EV 轨道 Monte Carlo 组合仿真.

预注册规则 (不许跑后修改): all_in_best_ev / uniform_all / uniform_keno8_only /
min_variance / max_p_profit(11点frontier, 仅说明性) / kelly(无约束, 可不下注)。
双轨: backtest(经验分布原样) 与 structural(经验分布平移到结构 EV 锚点)。
跨彩种独立 (Stage54/56), 同彩种内按期对齐联合采样 (保留期内相关)。
"""
import json
import os

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "results.json")
BUDGET = 100.0       # 元/期
HORIZON = 100        # 期
N_PATHS = 100000     # MC 路径数 (肥尾资产 2 万路径均值噪声 ~2σ 超容差, 提至 10 万)
SEED = 120
GRID_POINTS = 11     # max_p_profit frontier 网格
KELLY_SAMPLE = 40000  # kelly 目标函数的期收益样本数


def load_assets() -> list[dict]:
    out = []
    for name in ("keno8_assets.json", "multi_assets.json"):
        blob = json.load(open(os.path.join(ASSETS_DIR, name), encoding="utf-8"))
        out.extend(blob["assets"])
    return out


class Universe:
    """资产宇宙: 每彩种一组, 组内按期对齐联合采样, 组间独立."""

    def __init__(self, assets: list[dict]):
        self.assets = assets
        self.ids = [a["id"] for a in assets]
        self.n = len(assets)
        # 每资产 per-yuan 净收益序列 {period: net/stake}
        self.series = [
            {p["period"]: p["net"] / a["stake_per_period"] for p in a["periods"]}
            for a in assets
        ]
        self.ev_bt = np.array([float(np.mean(list(s.values()))) for s in self.series])
        self.ev_st = np.array([a["ev_structural_per_yuan"] for a in assets])
        self.groups = self._build_groups()

    def _build_groups(self) -> list[dict]:
        by_lot: dict[str, list[int]] = {}
        for i, a in enumerate(self.assets):
            by_lot.setdefault(a["lottery"], []).append(i)
        groups = []
        for lot, idxs in by_lot.items():
            periods = sorted(set().union(*(self.series[i].keys() for i in idxs)))
            mat = np.full((len(periods), len(idxs)), np.nan)
            for c, i in enumerate(idxs):
                for r, p in enumerate(periods):
                    if p in self.series[i]:
                        mat[r, c] = self.series[i][p]
            pools = [np.array(list(self.series[i].values())) for i in idxs]
            groups.append({"lottery": lot, "idxs": idxs, "mat": mat, "pools": pools})
        return groups

    def sample_returns(self, track: str, rng, shape: tuple, idxs=None) -> dict[int, np.ndarray]:
        """返回 {asset_idx: per-yuan 收益数组(shape)}; structural 轨整体平移到锚点.

        idxs: 只生成这些资产 (None=全部); 10 万路径下全量生成峰值内存 >1.5GB, 按需采样."""
        want = set(range(self.n)) if idxs is None else set(int(i) for i in idxs)
        out = {}
        shift = self.ev_st - self.ev_bt if track == "structural" else np.zeros(self.n)
        for g in self.groups:
            if not want.intersection(g["idxs"]):
                continue
            rows = rng.integers(0, g["mat"].shape[0], size=shape)
            for c, i in enumerate(g["idxs"]):
                if i not in want:
                    continue
                r = g["mat"][rows, c]
                nan = np.isnan(r)
                if nan.any():  # 该资产缺这一期 → 自身边际独立采样 (已在报告注明)
                    r[nan] = rng.choice(g["pools"][c], size=int(nan.sum()))
                out[i] = r + shift[i]
        return out

    def cov(self) -> np.ndarray:
        """组内成对完整期估计协方差, 组间为 0 (物理独立)."""
        sigma = np.zeros((self.n, self.n))
        for g in self.groups:
            for a_, i in enumerate(g["idxs"]):
                for b_, j in enumerate(g["idxs"]):
                    xi, xj = g["mat"][:, a_], g["mat"][:, b_]
                    ok = ~np.isnan(xi) & ~np.isnan(xj)
                    if ok.sum() >= 5:
                        sigma[i, j] = np.cov(xi[ok], xj[ok])[0, 1] if i != j else np.var(xi[ok], ddof=1)
        return sigma


def simulate(uni: Universe, w: np.ndarray, track: str, seed_off: int) -> dict:
    rng = np.random.default_rng(SEED + seed_off)
    active = np.nonzero(w > 1e-9)[0]
    rp = np.zeros((N_PATHS, HORIZON))
    rets = uni.sample_returns(track, rng, (N_PATHS, HORIZON), idxs=active)
    for i in active:
        rp += w[i] * rets[i]
    pnl = BUDGET * rp.cumsum(axis=1)
    final = pnl[:, -1]
    dd = np.maximum.accumulate(np.maximum(pnl, 0), axis=1) - pnl
    return {
        "E_final": round(float(final.mean()), 1),
        "P_final_gt0": round(float((final > 0).mean()), 4),
        "p5": round(float(np.percentile(final, 5)), 1),
        "p95": round(float(np.percentile(final, 95)), 1),
        "median_max_drawdown": round(float(np.median(dd.max(axis=1))), 1),
    }


def min_variance_weights(sigma: np.ndarray) -> np.ndarray:
    n = sigma.shape[0]
    res = minimize(lambda w: w @ sigma @ w, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def kelly_weights(uni: Universe, track: str) -> np.ndarray:
    """max E[log(1+Σw r)], w≥0, Σw≤1 (余下为现金)."""
    rng = np.random.default_rng(SEED + 777)
    rets = uni.sample_returns(track, rng, (KELLY_SAMPLE,))
    R = np.column_stack([rets[i] for i in range(uni.n)])

    def neg_growth(w):
        x = 1.0 + R @ w
        return 1e6 if (x <= 1e-9).any() else -np.log(x).mean()

    res = minimize(neg_growth, np.full(uni.n, 0.01), method="SLSQP",
                   bounds=[(0, 1)] * uni.n,
                   constraints=[{"type": "ineq", "fun": lambda w: 1 - w.sum()}])
    return np.clip(res.x, 0, None)


def weights_dict(uni: Universe, w: np.ndarray) -> dict:
    return {uni.ids[i]: round(float(w[i]), 4) for i in np.nonzero(w > 1e-3)[0]}


def build_rules(uni: Universe, track: str) -> dict[str, np.ndarray]:
    ev = uni.ev_bt if track == "backtest" else uni.ev_st
    keno = np.array([a["lottery"] == "keno8" for a in uni.assets])
    rules = {}
    w = np.zeros(uni.n); w[int(np.argmax(ev))] = 1.0
    rules["all_in_best_ev"] = w
    rules["uniform_all"] = np.full(uni.n, 1 / uni.n)
    rules["uniform_keno8_only"] = keno / keno.sum()
    rules["min_variance"] = min_variance_weights(uni.cov())
    rules["kelly"] = kelly_weights(uni, track)
    return rules


def frontier(uni: Universe, track: str) -> list[dict]:
    """best-EV 资产 × 最高方差资产的 11 点混合 — 仅说明性, 非推广策略."""
    ev = uni.ev_bt if track == "backtest" else uni.ev_st
    var = np.diag(uni.cov())
    i_ev, i_var = int(np.argmax(ev)), int(np.argmax(var))
    rows = []
    for k in range(GRID_POINTS):
        alpha = k / (GRID_POINTS - 1)
        w = np.zeros(uni.n); w[i_ev] += 1 - alpha; w[i_var] += alpha
        m = simulate(uni, w, track, 9000 + k)
        rows.append({"alpha_to_max_var": round(alpha, 2), **m})
    return rows


def main():
    uni = Universe(load_assets())
    anchors = json.load(open(os.path.join(ASSETS_DIR, "anchors.json"), encoding="utf-8"))
    results = {"design": {"budget_per_period": BUDGET, "horizon": HORIZON, "n_paths": N_PATHS,
                          "seed": SEED, "preregistered": True},
               "assets_summary": [
                   {"id": a["id"], "lottery": a["lottery"], "stake": a["stake_per_period"],
                    "n_periods": len(a["periods"]), "ev_backtest": round(float(uni.ev_bt[i]), 4),
                    "ev_structural": round(float(uni.ev_st[i]), 4), "notes": a.get("notes", "")}
                   for i, a in enumerate(uni.assets)],
               "rules": {}, "frontier": {}, "sanity": {}, "conclusions": []}

    for track in ("backtest", "structural"):
        for name, w in build_rules(uni, track).items():
            entry = results["rules"].setdefault(name, {})
            seed_off = hash((name, track)) % 1000
            entry[track] = {"weights": weights_dict(uni, w),
                            "cash": round(float(1 - w.sum()), 4),
                            **simulate(uni, w, track, seed_off)}
        results["frontier"][track] = frontier(uni, track)

    # sanity: structural 轨 all-in random_xuan5 的 MC 均值 vs 解析锚点
    i = uni.ids.index("random_xuan5_7tickets")
    w = np.zeros(uni.n); w[i] = 1.0
    mc = simulate(uni, w, "structural", 555)
    expected = uni.ev_st[i] * BUDGET * HORIZON
    results["sanity"]["random_xuan5_structural"] = {
        "mc_E_final": mc["E_final"], "analytic": round(float(expected), 1),
        "rel_err": round(abs(mc["E_final"] - expected) / abs(expected), 4)}
    results["sanity"]["run_guard"] = anchors.get("run_guard", {})

    r = results["rules"]
    results["conclusions"] = [
        f"结构轨(诚实口径)下没有任何规则期望为正: 最优 all_in_best_ev E_final={r['all_in_best_ev']['structural']['E_final']}元/万元投入, 其余更差",
        f"backtest 轨 all_in_best_ev E_final={r['all_in_best_ev']['backtest']['E_final']} 完全依赖 30 期樱桃挑选 EV(Stage75 警示), 不可作为决策依据",
        f"min_variance 把钱放进'最稳=稳定全损'的资产 (P(final>0)={r['min_variance']['structural']['P_final_gt0']}), 分散降波动只是亏得更整齐",
        f"kelly 结构轨投注比例总和={round(1 - r['kelly']['structural']['cash'], 4)} (≈0 即数学最优=不买)",
        f"uniform_all vs uniform_keno8_only 结构轨 E_final: {r['uniform_all']['structural']['E_final']} vs {r['uniform_keno8_only']['structural']['E_final']} — 跨彩种分散无任何收益改善",
    ]
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: results[k] for k in ("rules", "sanity", "conclusions")},
                     ensure_ascii=False, indent=1))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
