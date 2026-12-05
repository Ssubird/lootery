"""Steel-man per-ticket probe: 把快乐8 *被验证过的* Stage39 pairwise 票层架构
忠实迁移到集合型彩种(ssq红/dlt前区/7lc/sh15x5), 回答上一轮留下的开放问题:

    "号码层 iid (per-number AUC≈0.50, 已实测) 并不数学蕴含票层 null ——
     快乐8 自己就是反例(号码层 27 项检验全 p>0.05, 票层 Stage74 z+9σ)。
     集合型彩种只做过 per-number 检验, 没做过忠实的 per-ticket 处理。"

忠实性(为什么这是 Stage39 而不是已证伪的 Stage42):
  - Stage42 set-ticket HGBT *分类器* 在快乐8 上已被 stage42b 否决(run_guard family
    set_level_hgbt) —— 本脚本不是它。
  - Stage39 (Stage74 验证 11/11 z+4.3~+9.2σ) 用的是 **pairwise 偏好学习**:
    特征差分 X[a]-X[b] → HGBT → 票分 = 对池内所有对手的平均胜率。本脚本逐字复刻
    该训练/打分协议(同款 HGBT 超参 max_iter=120/lr=0.05/depth=4, 同款扩展窗
    walk-forward + warmup + refit_every, 同款 pair margin: hits 差 ≥1 才成对)。
  - Stage39 的上游 rank 源(events/stage35/四线 consensus)是快乐8 专属, 此处不存在;
    特征用纯历史可得族替代: 滚动频率/gap/上期重叠/120期 pair-lift 共现/jaccard-to-
    recent/结构(和值/跨度/奇偶/区段/尾数/连号) —— 与 stage39 的 pattern/cadence/
    jaccard 特征族同源。诚实声明: 若结果为 null, 结论是"纯历史特征下 pairwise 票层
    不可排序", 不排除"有真实上游先验时可排序"——但 per-number AUC=0.50 已实测说明
    这种先验无法从历史学出。

铁律(全局 No-Silent-Fallback): 不伪造、不 mock、不静默 fallback, 失败直接抛错。
已知事实: 这些彩种部分命中赔付极低(ssq中4=¥10), 即便统计旗标为真也几乎不可盈利;
本脚本只回答"票层是否存在可被 ML 提取的相对可排序性", 不回答"能否盈利"。

统计协议(v2, 红队修复后): 最后 N_TEST 期扩展窗 walk-forward。confirmatory 唯一判定
指标 = top10 vs 池均的逐期配对 paired_z, 推断双轨合取: (a) H0 下 d_t 为鞅差序列,
n=600 自归一 t 渐近 N(0,1) 的参数化单边 p; (b) 固定真实分数、重抽开奖的精确 MC null
(B=10000, Phipson-Smyth 无偏 p)。标签置换(N_PERM=30)降级为校准诊断。AUC/hit 率全部
descriptive_only。Bonferroni: 4 彩种 α=0.05/4=0.0125。
环境变量 SETTICKET_SMOKE=1 → 缩小规模冒烟(显式打印, 非静默)。
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import (  # noqa: E402
    confirmatory_verdict, mc_redraw_null, paired_stats, shuffle_diagnostic)
from features import RollingState, ticket_features  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data", "raw", "multi_lottery")
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2.json")

# key -> (文件, 号池N, 开出K, 票长pick, 命中阈值hit_t[有奖意义的最低部分命中])
GAMES = {
    "ssq": ("ssq_history.json", 33, 6, 6, 4),
    "dlt": ("dlt_history.json", 35, 5, 5, 3),
    "7lc": ("7lc_history.json", 30, 7, 7, 4),
    "sh15x5": ("sh15x5_history.json", 15, 5, 5, 4),
}

SMOKE = os.environ.get("SETTICKET_SMOKE") == "1"
POOL_M = 30 if SMOKE else 100          # 每期候选票数(快乐8 验证过的 pool≈100 天花板)
N_TEST = 40 if SMOKE else 600          # 测试窗期数
N_PERM = 2 if SMOKE else 30            # 置换次数
WARMUP = 300                            # 特征预热期(滚动窗最大240+余量)
RETRAIN_EVERY = 50                      # 与 3d/setlottery probe 同款
MAX_PAIRS_PER_PERIOD = 60               # pairwise 采样上限(stage39 同概念)
TOP_K = 10
RANDOM_SEED = 20260610
PERM_SEED_BASE = 7000
PERM_N_JOBS = int(os.environ.get("SETTICKET_JOBS", "8"))
HGBT_KW = dict(max_iter=120, learning_rate=0.05, max_depth=4)  # stage39 production 同款
ALPHA = 0.05
N_GAMES = len(GAMES)


def load_draws(fname: str, pick: int) -> list[np.ndarray]:
    rows = json.load(open(os.path.join(DATA_DIR, fname), encoding="utf-8"))
    rows.sort(key=lambda r: int(str(r["period"])))
    periods = [int(str(r["period"])) for r in rows]
    if any(b <= a for a, b in zip(periods, periods[1:])):
        raise ValueError(f"{fname}: period 排序后非严格递增(重复或乱序)")
    stamps = [str(r["timestamp"]) for r in rows]
    if any(b < a for a, b in zip(stamps, stamps[1:])):
        raise ValueError(f"{fname}: period 排序与 timestamp 顺序矛盾(期号格式混杂?)")
    draws = [np.asarray(sorted(int(x) for x in r["main"]), dtype=np.int64) for r in rows]
    for i, d in enumerate(draws):
        if len(d) != pick or len(set(d.tolist())) != pick:
            raise ValueError(f"{fname} row {i}: 开奖号码异常 {d}")
    return draws


def build_dataset(draws: list[np.ndarray], n_universe: int, pick: int):
    """逐期: 先生成池+特征+标签(只用 <t 历史), 再 update(draws[t]) 防泄漏。"""
    state = RollingState(n_universe)
    draw_k = len(draws[0])
    pools, feats, hits = {}, {}, {}
    for t, draw in enumerate(draws):
        if t >= WARMUP:
            rng = np.random.default_rng(RANDOM_SEED * 1000 + t)
            seen, tickets = set(), []
            while len(tickets) < POOL_M:
                tk = tuple(sorted(rng.choice(np.arange(1, n_universe + 1), size=pick, replace=False).tolist()))
                if tk not in seen:
                    seen.add(tk)
                    tickets.append(tk)
            arr = np.asarray(tickets, dtype=np.int64)
            pools[t] = arr
            feats[t] = ticket_features(state, arr, (n_universe, draw_k))
            actual = set(draw.tolist())
            hits[t] = np.asarray([len(actual.intersection(tk)) for tk in tickets], dtype=np.int8)
        state.update(draw)
    return pools, feats, hits


def pairwise_xy(periods: list[int], feats: dict, hits: dict, rng: np.random.Generator):
    """stage39 同款: 采样 pair, hits 差≥1 才成对, X=特征差分。"""
    xs, ys = [], []
    for t in periods:
        idx = rng.integers(0, len(hits[t]), size=(MAX_PAIRS_PER_PERIOD * 2, 2))
        idx = idx[idx[:, 0] != idx[:, 1]]
        diff = hits[t][idx[:, 0]].astype(np.int32) - hits[t][idx[:, 1]].astype(np.int32)
        keep = np.flatnonzero(diff != 0)[:MAX_PAIRS_PER_PERIOD]
        if len(keep) == 0:
            continue
        xs.append(feats[t][idx[keep, 0]] - feats[t][idx[keep, 1]])
        ys.append((diff[keep] > 0).astype(np.int32))
    x, y = np.vstack(xs), np.concatenate(ys)
    if len(set(y.tolist())) < 2:
        raise ValueError("pairwise 训练集标签单一")
    return x, y


def score_pool(model, feat: np.ndarray) -> np.ndarray:
    """票分 = 对池内所有对手的平均胜率(stage39 score_period 同款, 向量化)。"""
    m = len(feat)
    ai, bi = np.repeat(np.arange(m), m - 1), np.concatenate([np.delete(np.arange(m), i) for i in range(m)])
    probs = model.predict_proba(feat[ai] - feat[bi])[:, 1]
    return probs.reshape(m, m - 1).mean(axis=1)


def walk_forward(periods, feats, hits, shuffle=False, rng=None):
    test = periods[-N_TEST:]
    scores, model = {}, None
    for j, t in enumerate(test):
        if j % RETRAIN_EVERY == 0:
            fit_rng = np.random.default_rng(RANDOM_SEED + j)
            x, y = pairwise_xy([p for p in periods if p < t], feats, hits, fit_rng)
            if shuffle:
                y = rng.permutation(y)
            model = HistGradientBoostingClassifier(random_state=RANDOM_SEED, **HGBT_KW)
            model.fit(x, y)
        scores[t] = score_pool(model, feats[t])
    return scores


def evaluate(scores: dict, hits: dict, hit_t: int) -> dict:
    """confirmatory: paired_z(top10 均命中 vs 池均, 逐期配对); 其余全为 descriptive。"""
    diffs, top_bot, top_rates, pool_rates, aucs = [], [], [], [], []
    for t, s in scores.items():
        order = np.argsort(-s)
        top, bottom = order[:TOP_K], order[TOP_K:]
        diffs.append(hits[t][top].mean() - hits[t].mean())
        top_bot.append(hits[t][top].mean() - hits[t][bottom].mean())
        top_rates.append((hits[t][top] >= hit_t).mean())
        pool_rates.append((hits[t] >= hit_t).mean())
        y = hits[t] >= hit_t
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, s))
    z, param_p = paired_stats(np.asarray(diffs))
    return {
        "n_test_periods": len(diffs),
        "paired_z": round(z, 4),
        "parametric_p_one_sided": round(param_p, 8),
        "descriptive": {
            "topk_minus_pool_mean_hits": round(float(np.mean(diffs)), 5),
            "topk_minus_bottom_mean_hits": round(float(np.mean(top_bot)), 5),
            "topk_hit_ge_t_rate": round(float(np.mean(top_rates)), 5),
            "pool_hit_ge_t_rate": round(float(np.mean(pool_rates)), 5),
            "per_period_auc_mean": round(float(np.mean(aucs)), 5) if aucs else None,
            "n_periods_with_auc": len(aucs),
            "descriptive_only": True,
        },
    }


def one_perm(periods, feats, hits, k):
    """标签置换 walk-forward → paired_z(仅作校准诊断, 不产 p)。"""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(RANDOM_SEED + PERM_SEED_BASE + k)
        scores = walk_forward(periods, feats, hits, shuffle=True, rng=rng)
        diffs = [hits[t][np.argsort(-s)[:TOP_K]].mean() - hits[t].mean() for t, s in scores.items()]
        return paired_stats(np.asarray(diffs))[0]


def run_game(key: str) -> dict:
    fname, n_universe, draw_k, pick, hit_t = GAMES[key]
    t0 = time.time()
    draws = load_draws(fname, draw_k)
    pools, feats, hits = build_dataset(draws, n_universe, pick)
    periods = sorted(feats)
    print(f"[{key}] n_rows={len(draws)} featured={len(periods)} build={time.time() - t0:.0f}s", flush=True)
    scores = walk_forward(periods, feats, hits)
    real = evaluate(scores, hits, hit_t)
    print(f"[{key}] real: {json.dumps(real, ensure_ascii=False)}", flush=True)
    mc = mc_redraw_null(pools, scores, real["paired_z"], (n_universe, draw_k, TOP_K))
    from joblib import Parallel, delayed, parallel_backend
    with parallel_backend("loky", inner_max_num_threads=1):
        null_z = Parallel(n_jobs=PERM_N_JOBS)(
            delayed(one_perm)(periods, feats, hits, k) for k in range(N_PERM))
    result = {
        "game": key, "universe": n_universe, "pick": pick, "hit_threshold": hit_t,
        "pool_m": POOL_M, "n_test": N_TEST, "smoke": SMOKE,
        "real": real,
        "mc_redraw_null": mc,
        "label_shuffle_diagnostic": shuffle_diagnostic(np.asarray(null_z, dtype=np.float64)),
        "verdict": confirmatory_verdict(
            real["paired_z"], real["parametric_p_one_sided"], mc["p_phipson_smyth"], ALPHA / N_GAMES),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[{key}] mc_p={mc['p_phipson_smyth']} param_p={real['parametric_p_one_sided']} "
          f"flagged={result['verdict']['flagged']}", flush=True)
    return result


def main():
    print(f"[setticket probe v2] SMOKE={SMOKE} pool={POOL_M} n_test={N_TEST} "
          f"diag_perm={N_PERM} jobs={PERM_N_JOBS}", flush=True)
    out = {"protocol_version": 2,
           "protocol": "stage39-protocol, history-only variant; confirmatory=paired_z "
                       "(参数化 N(0,1) ∧ 重抽开奖 MC B=10000, Phipson-Smyth); "
                       "标签置换仅作校准诊断; AUC/hit率仅 descriptive",
           "config_locked_from": "stage39 production (Stage74-validated): HGBT 超参/TOP_K/pool≈100",
           "known_deviations": [
               "候选池: 均匀随机票, 非 stage39 七层结构化 sources(集合彩种无 upstream 工件)",
               "特征: 22 维纯历史, 非 41 维(缺 rank/consensus/stage35 等 upstream 派生特征)",
               "pair 标签: 真实 hits 差≥1, 非 preference_score+PAIR_MARGIN(总训练对数相当)",
               "null 结论只支持'纯历史特征+随机池下票层不可排序', 不构成 stage39 架构迁移性的证伪",
           ],
           "bonferroni_alpha_4games": ALPHA / N_GAMES,
           "games": {}}
    for key in GAMES:
        out["games"][key] = run_game(key)
    sig = [k for k, g in out["games"].items() if g["verdict"]["flagged"]]
    neg = [k for k, g in out["games"].items()
           if g["real"]["paired_z"] < 0 and g["mc_redraw_null"]["p_phipson_smyth"] > 1 - ALPHA / N_GAMES]
    out["n_significant_bonferroni"] = len(sig)
    out["significant_games"] = sig
    out["negative_direction_flags"] = neg
    out["conclusion"] = ("发现正向票层旗标(需深挖复核): " + ", ".join(sig)) if sig else \
        "纯历史特征+随机池下 4 彩种 pairwise 票层均无正向可排序性信号(过 Bonferroni 0 个); " \
        "不构成 stage39 架构迁移性的证伪" + \
        (f"; 负向旗标待查: {', '.join(neg)}" if neg else "")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {OUT_PATH}\n{out['conclusion']}", flush=True)


if __name__ == "__main__":
    main()
