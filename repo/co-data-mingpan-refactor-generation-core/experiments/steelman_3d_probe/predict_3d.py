"""Steel-man probe: 把快乐8主架构那种"带特征工程的 ML 预测"严格搬到福彩3D逐位预测。

目标(诚实实证, 对抗"号码可预测"假设):
  - 3D 拆成 3 个独立 10 类多分类(每位预测 0-9)。
  - 特征严格只用 index<t 的历史(无泄漏)。
  - HistGradientBoostingClassifier(优先) → LogisticRegression → numpy 多项 logistic。
  - 扩展窗 walk-forward, 每 RETRAIN_EVERY 期重训一次, 测试窗=最后 N_TEST 期。
  - 逐位指标: top-1 / top-3 命中率、宏观 OvR ROC-AUC、多类 log-loss(对比 ln10)。
  - 池策略 ROI: 模型 top-w 选号 vs 同宽度随机选号(应≈-48%)。
  - 置换检验: 打乱训练标签重训 ≥30 次, 报置换 AUC 均值与真实 AUC 的 p 值。
  - 排列三同管线快速复测。

铁律: 绝不伪造、绝不 mock、绝不静默 fallback、失败直接抛错暴露。所有数字真跑。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Callable

import numpy as np
import pandas as pd

# ---- 模型可用性探测(真实, 不静默) ----
_MODEL_BACKEND = None
try:
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
    _MODEL_BACKEND = "HistGradientBoostingClassifier"
except Exception:  # pragma: no cover
    try:
        from sklearn.linear_model import LogisticRegression  # noqa: F401
        _MODEL_BACKEND = "LogisticRegression(multinomial)"
    except Exception:  # pragma: no cover
        _MODEL_BACKEND = "numpy_multinomial_logistic"

from sklearn.metrics import roc_auc_score, log_loss

# ---- 常量(无 magic number) ----
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THREED_PATH = os.path.join(ROOT, "data", "raw", "multi_lottery", "3d_history.json")
PL3_PATH = os.path.join(ROOT, "data", "raw", "multi_lottery", "pl3_history.json")
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")

N_DIGITS = 10            # 每位 0-9
N_POSITIONS = 3          # 三位
LAG_K = 5                # 近 5 期滞后
ROLL_WINDOWS = (30, 60, 120, 240)  # 滚动频率窗口
N_TEST = 1000            # 测试窗(最后 N_TEST 期)
RETRAIN_EVERY = 50       # 每 50 期重训
N_PERMUTATIONS = 30      # 置换次数
RANDOM_SEED = 12345

# HGBC 超参(为 walk-forward × permutation 的可计算性收敛, 仍是真实梯度提升, 非 mock)
HGBC_MAX_ITER = 120
HGBC_MAX_DEPTH = 4
PERM_N_JOBS = 8          # 置换并行核数(每核内部线程限 1 防超订)

# 直选盘口(中福彩官方): 单注 ¥2, 命中三位有序全中赔 1040。
STAKE = 2.0
PRIZE = 1040.0
RANDOM_TOP1 = 0.10       # 随机 top-1 命中率(1/10)
RANDOM_TOP3 = 0.30       # 随机 top-3 命中率
UNIFORM_LOGLOSS = math.log(N_DIGITS)  # ln10 ≈ 2.302585


# ============================================================
# 数据加载(升序校验, 无 fallback)
# ============================================================
def load_chronological(path: str) -> pd.DataFrame:
    """加载并反转成时间升序; 严格校验 first<last 与数字范围。"""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: 期望非空 list")
    rows = list(reversed(raw))  # 磁盘降序 → 升序
    periods = [r["period"] for r in rows]
    if not (periods[0] < periods[-1]):
        raise ValueError(f"{path}: 反转后 first({periods[0]}) 应 < last({periods[-1]})")
    mains = np.array([r["main"] for r in rows], dtype=int)
    if mains.shape[1] != N_POSITIONS:
        raise ValueError(f"{path}: main 维度应为 {N_POSITIONS}, got {mains.shape}")
    if mains.min() < 0 or mains.max() > N_DIGITS - 1:
        raise ValueError(f"{path}: 数字越界 [{mains.min()},{mains.max()}]")
    ts = pd.to_datetime([r["timestamp"] for r in rows], utc=True)
    if not pd.Series(ts).is_monotonic_increasing:
        raise ValueError(f"{path}: 时间戳反转后应单调递增")
    df = pd.DataFrame({
        "period": periods,
        "d0": mains[:, 0], "d1": mains[:, 1], "d2": mains[:, 2],
        "dow": ts.dayofweek.values,
    })
    return df


# ============================================================
# 特征工程(严格 index<t; rows[t] 与未来绝不进特征)
# ============================================================
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """为每个期 t 构造仅依赖 index<t 历史的特征。

    第 t 行特征用的是 t-1, t-2, ... 的开奖。第 0..LAG_K-1 行特征不全 → 训练/测试统一从 warmup 后开始。
    """
    n = len(df)
    digits = df[["d0", "d1", "d2"]].to_numpy()  # (n,3) 当前期开奖(仅作标签/历史源, 不作 t 行特征)
    feats: dict[str, np.ndarray] = {}

    # 1) 近 K 期各位滞后数字(t 行取 t-1..t-K)
    for lag in range(1, LAG_K + 1):
        for pos in range(N_POSITIONS):
            col = np.full(n, np.nan)
            col[lag:] = digits[:-lag, pos]
            feats[f"lag{lag}_p{pos}"] = col

    # 2) 滚动频率(窗口内每个数字出现次数; 仅用 index<t)
    #    对每位、每窗口、每数字: count_{t} = sum_{j<t, j>=t-w} 1[digit_j==d]
    for pos in range(N_POSITIONS):
        seq = digits[:, pos]
        for w in ROLL_WINDOWS:
            # 用前缀计数差实现; 但需 exclude 当前期 → 基于 shift(1) 序列
            past = np.roll(seq, 1).astype(float)
            past[0] = np.nan  # 第 0 期没有过去
            for d in range(N_DIGITS):
                ind = (past == d).astype(float)
                ind[np.isnan(past)] = 0.0
                csum = np.cumsum(ind)
                roll = csum.copy()
                roll[w:] = csum[w:] - csum[:-w]
                # 把暖机不足窗口的前期标 nan(过去样本数 < w)
                avail = np.arange(n)  # t 期可用过去样本数 = t (index 0..t-1)
                roll[avail < w] = np.nan
                feats[f"freq_p{pos}_d{d}_w{w}"] = roll

    # 3) 距上次出现的 gap(对每位每数字, t 期=自上次该位出现该数字以来的间隔; 仅看过去)
    for pos in range(N_POSITIONS):
        seq = digits[:, pos]
        last_seen = np.full(N_DIGITS, -1, dtype=int)
        gap_cols = {d: np.full(n, np.nan) for d in range(N_DIGITS)}
        for t in range(n):
            for d in range(N_DIGITS):
                if last_seen[d] >= 0:
                    gap_cols[d][t] = t - last_seen[d]
            # 更新: 当前期开奖在 t, 供 t+1 之后使用(t 行特征已先填完, 不泄漏)
            last_seen[seq[t]] = t
        for d in range(N_DIGITS):
            feats[f"gap_p{pos}_d{d}"] = gap_cols[d]

    # 4) 上一期该位 one-hot(转移特征)
    for pos in range(N_POSITIONS):
        prev = np.roll(digits[:, pos], 1).astype(float)
        prev[0] = np.nan
        for d in range(N_DIGITS):
            oh = (prev == d).astype(float)
            oh[np.isnan(prev)] = np.nan
            feats[f"prev_onehot_p{pos}_d{d}"] = oh

    # 5) 上一期三位和 / 奇偶(整体结构, 仍只用过去)
    prev_sum = np.roll(digits.sum(axis=1), 1).astype(float)
    prev_sum[0] = np.nan
    feats["prev_sum"] = prev_sum
    feats["prev_sum_odd"] = np.where(np.isnan(prev_sum), np.nan, (prev_sum % 2))

    # 6) 星期几(当前期 timestamp 是开奖日, 公开已知, 非未来开奖号 → 允许)
    feats["dow"] = df["dow"].to_numpy(dtype=float)

    fdf = pd.DataFrame(feats, index=df.index)
    return fdf


# ============================================================
# 模型封装(统一 fit/predict_proba 接口)
# ============================================================
def make_model() -> Callable:
    """返回 (fit_predict) 工厂; 真实使用 _MODEL_BACKEND。"""
    if _MODEL_BACKEND == "HistGradientBoostingClassifier":
        from sklearn.ensemble import HistGradientBoostingClassifier

        def fit_predict(X_tr, y_tr, X_te):
            clf = HistGradientBoostingClassifier(
                max_iter=HGBC_MAX_ITER, learning_rate=0.08, max_depth=HGBC_MAX_DEPTH,
                l2_regularization=1.0, early_stopping=False, random_state=RANDOM_SEED,
            )
            clf.fit(X_tr, y_tr)
            proba = clf.predict_proba(X_te)
            return _align_proba(proba, clf.classes_)
        return fit_predict

    if _MODEL_BACKEND == "LogisticRegression(multinomial)":
        from sklearn.linear_model import LogisticRegression
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        def fit_predict(X_tr, y_tr, X_te):
            imp = SimpleImputer(strategy="median").fit(X_tr)
            sc = StandardScaler().fit(imp.transform(X_tr))
            Xtr = sc.transform(imp.transform(X_tr))
            Xte = sc.transform(imp.transform(X_te))
            clf = LogisticRegression(max_iter=500, C=1.0, multi_class="multinomial")
            clf.fit(Xtr, y_tr)
            return _align_proba(clf.predict_proba(Xte), clf.classes_)
        return fit_predict

    # numpy 多项 logistic(最后兜底, 真实梯度下降, 非 mock)
    def fit_predict(X_tr, y_tr, X_te):
        return _numpy_multinomial(X_tr, y_tr, X_te)
    return fit_predict


def _align_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """把模型输出对齐到固定 10 列(缺失类别填 0)。"""
    full = np.zeros((proba.shape[0], N_DIGITS))
    for j, c in enumerate(classes):
        full[:, int(c)] = proba[:, j]
    # 重新归一(若有缺类)
    s = full.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return full / s


def _numpy_multinomial(X_tr, y_tr, X_te, lr=0.1, epochs=300, l2=1e-3):  # pragma: no cover
    """真实多项 logistic 梯度下降(仅在 sklearn 全不可用时走)。"""
    med = np.nanmedian(X_tr, axis=0)
    Xtr = np.where(np.isnan(X_tr), med, X_tr)
    Xte = np.where(np.isnan(X_te), med, X_te)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((Xtr.shape[0], 1))])
    Xte = np.hstack([Xte, np.ones((Xte.shape[0], 1))])
    W = np.zeros((Xtr.shape[1], N_DIGITS))
    Y = np.eye(N_DIGITS)[y_tr]
    n = Xtr.shape[0]
    for _ in range(epochs):
        logits = Xtr @ W
        logits -= logits.max(1, keepdims=True)
        P = np.exp(logits); P /= P.sum(1, keepdims=True)
        grad = Xtr.T @ (P - Y) / n + l2 * W
        W -= lr * grad
    logits = Xte @ W
    logits -= logits.max(1, keepdims=True)
    P = np.exp(logits); P /= P.sum(1, keepdims=True)
    return P


# ============================================================
# Walk-forward 评估(扩展窗, 严格训练早于测试)
# ============================================================
@dataclass
class FoldProba:
    test_idx: np.ndarray          # 被预测期的行 index
    proba: dict[int, np.ndarray]  # pos -> (n_test, 10)
    y_true: dict[int, np.ndarray] # pos -> (n_test,)


def walk_forward(df: pd.DataFrame, fdf: pd.DataFrame,
                 shuffle_labels: bool = False, rng: np.random.Generator | None = None) -> FoldProba:
    """扩展窗 walk-forward。第一个测试期 = n - N_TEST。每 RETRAIN_EVERY 期重训。

    训练集: 所有 index < block_start 且特征完整(warmup 之后)。严格早于测试块。
    shuffle_labels=True 时仅打乱训练标签(置换检验)。
    """
    n = len(df)
    if n < N_TEST + RETRAIN_EVERY * 5:
        raise ValueError(f"样本不足: n={n} < 需要 {N_TEST + RETRAIN_EVERY*5}")
    test_start = n - N_TEST
    fit_predict = make_model()
    X_all = fdf.to_numpy(dtype=float)
    y_all = {pos: df[f"d{pos}"].to_numpy(dtype=int) for pos in range(N_POSITIONS)}

    # warmup: 特征行第一处全非 nan 的下限(用最大窗 + lag 估)
    warmup = max(ROLL_WINDOWS) + LAG_K + 1

    proba = {pos: np.zeros((N_TEST, N_DIGITS)) for pos in range(N_POSITIONS)}
    y_true = {pos: np.zeros(N_TEST, dtype=int) for pos in range(N_POSITIONS)}
    test_idx = np.arange(test_start, n)

    for block_start in range(test_start, n, RETRAIN_EVERY):
        block_end = min(block_start + RETRAIN_EVERY, n)
        tr_mask = np.arange(n) < block_start
        tr_mask &= np.arange(n) >= warmup
        # 丢掉任何含 nan 特征的训练行(暖机不足)
        valid_tr = tr_mask & ~np.isnan(X_all).any(axis=1)
        X_tr = X_all[valid_tr]
        te_rows = np.arange(block_start, block_end)
        X_te = X_all[te_rows]
        # 测试行特征若有 nan(理论上不应有, 因 test_start >> warmup), 用训练中位数补
        if np.isnan(X_te).any():
            med = np.nanmedian(X_tr, axis=0)
            X_te = np.where(np.isnan(X_te), med, X_te)

        for pos in range(N_POSITIONS):
            y_tr = y_all[pos][valid_tr].copy()
            if shuffle_labels:
                assert rng is not None
                rng.shuffle(y_tr)
            p = fit_predict(X_tr, y_tr, X_te)
            rel = te_rows - test_start
            proba[pos][rel] = p
            y_true[pos][rel] = y_all[pos][te_rows]

    return FoldProba(test_idx=test_idx, proba=proba, y_true=y_true)


# ============================================================
# 指标
# ============================================================
def positional_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    top1 = (p.argmax(1) == y).mean() * 100.0
    top3_pred = np.argsort(-p, axis=1)[:, :3]
    top3 = np.mean([y[i] in top3_pred[i] for i in range(len(y))]) * 100.0
    # 宏观 OvR AUC(对每个出现的类别算 AUC 再平均)
    try:
        auc = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(N_DIGITS)))
    except Exception as e:
        raise RuntimeError(f"AUC 计算失败(不静默): {e}")
    ll = log_loss(y, p, labels=list(range(N_DIGITS)))
    return {
        "oos_top1_acc_pct": round(float(top1), 4),
        "oos_top3_acc_pct": round(float(top3), 4),
        "oos_macro_auc": round(float(auc), 6),
        "logloss": round(float(ll), 6),
        "uniform_logloss": round(float(UNIFORM_LOGLOSS), 6),
    }


def pooled_macro_auc(fp: FoldProba) -> float:
    aucs = []
    for pos in range(N_POSITIONS):
        aucs.append(roc_auc_score(fp.y_true[pos], fp.proba[pos],
                                  multi_class="ovr", average="macro",
                                  labels=list(range(N_DIGITS))))
    return float(np.mean(aucs))


def strategy_roi(fp: FoldProba, df: pd.DataFrame, w: tuple[int, int, int]) -> dict:
    """模型 top-w 选号 vs 同宽度随机选号的样本外 ROI%。

    每期构造 w0*w1*w2 注直选(各位取概率最高的 w_pos 个数字的笛卡尔积)。
    命中=三位有序全中(实际开奖在所选笛卡尔积内)。每注 ¥2, 命中赔 1040。
    """
    n_test = len(fp.test_idx)
    n_tickets_per_period = w[0] * w[1] * w[2]
    # 真实开奖(测试期)
    actual = {pos: fp.y_true[pos] for pos in range(N_POSITIONS)}

    # 模型选号
    sel = {}
    for pos in range(N_POSITIONS):
        sel[pos] = np.argsort(-fp.proba[pos], axis=1)[:, :w[pos]]  # (n_test, w_pos)
    model_hits = 0
    for i in range(n_test):
        if (actual[0][i] in sel[0][i] and actual[1][i] in sel[1][i]
                and actual[2][i] in sel[2][i]):
            model_hits += 1  # 该期命中一注(直选有序全中, 笛卡尔积内恰含真值)

    total_tickets = n_test * n_tickets_per_period
    cost = total_tickets * STAKE
    model_payout = model_hits * PRIZE
    model_roi = (model_payout - cost) / cost * 100.0

    # 同宽度随机选号(每位随机 w_pos 个不同数字), 期望命中率 = (w0/10)*(w1/10)*(w2/10)
    rng = np.random.default_rng(RANDOM_SEED + 777)
    rand_hits = 0
    for i in range(n_test):
        hit = True
        for pos in range(N_POSITIONS):
            chosen = rng.choice(N_DIGITS, size=w[pos], replace=False)
            if actual[pos][i] not in chosen:
                hit = False
        if hit:
            rand_hits += 1
    rand_payout = rand_hits * PRIZE
    rand_roi = (rand_payout - cost) / cost * 100.0

    return {
        "w": list(w),
        "tickets_per_period": n_tickets_per_period,
        "model_period_hits": model_hits,
        "model_roi_pct": round(float(model_roi), 4),
        "random_period_hits": rand_hits,
        "random_roi_pct": round(float(rand_roi), 4),
        "expected_random_roi_pct": round(
            ((w[0] / 10) * (w[1] / 10) * (w[2] / 10) * PRIZE / (n_tickets_per_period * STAKE) - 1) * 100.0, 4),
    }


def permutation_test(df: pd.DataFrame, fdf: pd.DataFrame, real_auc: float) -> dict:
    """打乱训练标签重训 N_PERMUTATIONS 次, 报置换 AUC 均值与 p 值。

    每个置换是与真实运行完全相同协议的独立 walk-forward(仅训练标签被打乱)。
    用 joblib 跨核并行(每次置换之间独立), 不改变任何统计逻辑。
    """
    from joblib import Parallel, delayed, parallel_backend
    from threadpoolctl import threadpool_limits

    def one_perm(k: int) -> float:
        with threadpool_limits(limits=1):
            fp = walk_forward(df, fdf, shuffle_labels=True,
                              rng=np.random.default_rng(RANDOM_SEED + 1000 + k))
            return pooled_macro_auc(fp)

    with parallel_backend("loky", inner_max_num_threads=1):
        perm_aucs = np.array(Parallel(n_jobs=PERM_N_JOBS)(
            delayed(one_perm)(k) for k in range(N_PERMUTATIONS)))
    p_value = float((perm_aucs >= real_auc).mean())
    return {
        "n_permutations": N_PERMUTATIONS,
        "permutation_auc_mean": round(float(perm_aucs.mean()), 6),
        "permutation_auc_std": round(float(perm_aucs.std()), 6),
        "permutation_auc_max": round(float(perm_aucs.max()), 6),
        "real_auc": round(float(real_auc), 6),
        "permutation_p": round(p_value, 6),
    }


# ============================================================
# 主流程
# ============================================================
def run_dataset(path: str, label: str, do_permutation: bool, do_roi: bool) -> dict:
    df = load_chronological(path)
    fdf = build_features(df)
    fp = walk_forward(df, fdf, shuffle_labels=False)

    per_position = []
    for pos in range(N_POSITIONS):
        m = positional_metrics(fp.proba[pos], fp.y_true[pos])
        m["position"] = pos + 1
        per_position.append(m)
    pooled = pooled_macro_auc(fp)

    out = {
        "label": label,
        "n_rows": int(len(df)),
        "n_test": int(len(fp.test_idx)),
        "n_train_first_fold": int(((np.arange(len(df)) < (len(df) - N_TEST))
                                   & (np.arange(len(df)) >= (max(ROLL_WINDOWS) + LAG_K + 1))).sum()),
        "model_used": _MODEL_BACKEND,
        "per_position": per_position,
        "pooled_macro_auc": round(float(pooled), 6),
    }

    if do_roi:
        out["roi_222"] = strategy_roi(fp, df, (2, 2, 2))
        out["roi_333"] = strategy_roi(fp, df, (3, 3, 3))

    if do_permutation:
        out["permutation"] = permutation_test(df, fdf, pooled)

    return out


def main():
    print(f"[model backend] {_MODEL_BACKEND}")
    print(f"[uniform logloss baseline] ln10 = {UNIFORM_LOGLOSS:.6f}")
    print(f"[random baselines] top1=10%, top3=30%, AUC=0.50")
    print("=" * 70)

    print("\n>>> 福彩3D (primary)")
    threed = run_dataset(THREED_PATH, "fc3d", do_permutation=True, do_roi=True)
    print(json.dumps(threed, ensure_ascii=False, indent=2))

    print("\n>>> 排列三 (replication)")
    pl3 = run_dataset(PL3_PATH, "pl3", do_permutation=True, do_roi=True)
    print(json.dumps(pl3, ensure_ascii=False, indent=2))

    results = {
        "model_used": _MODEL_BACKEND,
        "config": {
            "lag_k": LAG_K, "roll_windows": list(ROLL_WINDOWS),
            "n_test": N_TEST, "retrain_every": RETRAIN_EVERY,
            "n_permutations": N_PERMUTATIONS,
            "stake": STAKE, "prize": PRIZE, "random_seed": RANDOM_SEED,
        },
        "leakage_guard": (
            "所有特征仅用 index<t 历史: lag1-5 取 t-1..t-5; 滚动频率/转移 one-hot 基于 shift(1) "
            "序列; gap 在更新 last_seen 前先填本行; 训练 mask= index<block_start 且 >=warmup; "
            "测试块严格在 block_start 之后。rows[t] 与任何未来从不进入第 t 行特征。"
        ),
        "fc3d": threed,
        "pl3": pl3,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[results saved] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
