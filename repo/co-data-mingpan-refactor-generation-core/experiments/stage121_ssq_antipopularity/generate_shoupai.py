"""Stage121: 用反流行模型 + 手册六道过滤, 生成双色球守号候选 (向量化版).

流程 (严格遵循手册"先随机, 再过滤"):
1. 向量化随机生成大量候选 (6 红)
2. 手册硬过滤: 等差/全生日/低 AC/低和值/连号过多/集团/大号数/旧号重叠
3. 用拟合的流行度模型给每注打"拥挤分", 取最冷门 (中了最不容易分奖)
4. 自检: 拥挤分与手册特征方向是否自洽; 概率不变性声明
"""
import json
import math
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = json.load(open(os.path.join(HERE, "model_fit.json"), encoding="utf-8"))
PRIZE = json.load(open(os.path.join(HERE, "_fetch", "ssq_prize_history.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "shoupai_recommendation.json")
N_CAND = 200000
N_OUTPUT = 5
SEED = 20260611
C = FIT["coefficients"]
RED_COEF = np.array([C[f"red_{k}"] for k in range(1, 34)])
# prev_overlap 在候选阶段恒=0(无前期), 已由旧号重叠硬过滤覆盖, 不入评分
PAT = {k: C[k] for k in ["sum_z", "consec_pairs", "same_tail_pairs", "ac_value",
                         "all_birthday", "is_ap"]}
BLUE_POP = {int(k): v["vs_uniform"] for k, v in FIT["blue_popularity"].items()}
RECENT = np.array([sorted(p["reds"]) for p in PRIZE[:520]])  # 近 ~5 年开奖红球


def gen_candidates(n, rng):
    idx = np.sort(np.argsort(rng.random((n, 33)), axis=1)[:, :6] + 1, axis=1)
    return np.unique(idx, axis=0)


def batch_feats(R):
    """R: (n,6) 升序红球. 返回特征 dict (每个 (n,) 数组)."""
    n = R.shape[0]
    gaps = np.diff(R, axis=1)
    # AC: 不同正差值种类数 - 5
    ac = np.empty(n, dtype=int)
    for i in range(n):
        d = R[i]
        ac[i] = len({b - a for j, a in enumerate(d) for b in d[j + 1:]}) - 5
    # same_tail: 同尾(差%10==0)对数
    same_tail = np.zeros(n, dtype=int)
    for i in range(n):
        d = R[i]
        same_tail[i] = sum(1 for j, a in enumerate(d) for b in d[j + 1:] if (b - a) % 10 == 0)
    return {
        "sum": R.sum(1),
        "sum_z": (R.sum(1) - 102.0) / 21.0,
        "consec_pairs": (gaps == 1).sum(1),
        "same_tail_pairs": same_tail,
        "ac_value": ac,
        "all_birthday": (R[:, -1] <= 31).astype(int),
        "n_big": (R > 31).sum(1),
        "clusters": 1 + (gaps > 1).sum(1),
        "is_ap": (np.ptp(gaps, axis=1) == 0).astype(int),
    }


def handbook_mask(R, F):
    """手册六道硬过滤 → bool mask."""
    m = (F["is_ap"] == 0) & (F["ac_value"] >= 7) & (F["clusters"] >= 2) & (F["clusters"] <= 5)
    m &= (F["all_birthday"] == 0) & (F["n_big"] >= 2) & (F["consec_pairs"] < 2) & (F["sum"] >= 105)
    # 旧号重叠 >=5: 向量化 (n,520,6) 太大, 仅对已通过的少量候选逐个查
    idx = np.nonzero(m)[0]
    for i in idx:
        rs = set(R[i].tolist())
        if any(len(rs.intersection(w.tolist())) >= 5 for w in RECENT):
            m[i] = False
    return m


def crowd_scores(R, F, blue=None):
    """拥挤分 = 模型 log 流行度 (越低越冷门); blue=None 时只算红球部分."""
    s = RED_COEF[R - 1].sum(1)
    for k, c in PAT.items():
        s = s + c * F[k]
    if blue is not None:
        s = s + math.log(max(BLUE_POP.get(int(blue), 1.0), 1e-3))
    return s


def self_check(rng):
    R = gen_candidates(20000, rng)
    F = batch_feats(R)
    cs = crowd_scores(R, F)
    return {
        "corr_crowd_vs_sum": round(float(np.corrcoef(cs, F["sum"])[0, 1]), 3),
        "corr_crowd_vs_all_birthday": round(float(np.corrcoef(cs, F["all_birthday"])[0, 1]), 3),
        "corr_crowd_vs_n_big": round(float(np.corrcoef(cs, F["n_big"])[0, 1]), 3),
        "corr_crowd_vs_ac": round(float(np.corrcoef(cs, F["ac_value"])[0, 1]), 3),
        "interpretation": "负相关=该特征越高越冷门(好); 期望 sum/n_big/ac 为负, all_birthday 为正",
    }


def main():
    rng = np.random.default_rng(SEED)
    R = gen_candidates(N_CAND, rng)
    F = batch_feats(R)
    m = handbook_mask(R, F)
    Rp, Fp = R[m], {k: v[m] for k, v in F.items()}
    cs = crowd_scores(Rp, Fp)  # 红球拥挤分
    order = np.argsort(cs)     # 升序=最冷门
    cold_blues = sorted(BLUE_POP, key=BLUE_POP.get)[:6]
    picks = []
    for rank, i in enumerate(order):
        reds = Rp[i].tolist()
        if any(len(set(reds) & set(p["reds"])) >= 4 for p in picks):
            continue
        blue = cold_blues[len(picks) % len(cold_blues)]  # 分散到不同冷门蓝球
        full = float(cs[i] + math.log(max(BLUE_POP[blue], 1e-3)))
        picks.append({"reds": reds, "blue": int(blue), "crowd_score": round(full, 3),
                      "sum": int(Fp["sum"][i]), "ac": int(Fp["ac_value"][i]),
                      "n_big_nums": int(Fp["n_big"][i]), "blue_vs_uniform": BLUE_POP[blue]})
        if len(picks) >= N_OUTPUT:
            break
    out = {
        "generated_for": "双色球长期守号 (反流行 / 不影响中奖概率)",
        "model_validation": FIT["oos_validation"],
        "self_check": self_check(rng),
        "recommendations": picks,
        "cold_blue_pool": [int(b) for b in cold_blues],
        "n_candidates_passed_handbook": int(m.sum()),
        "picks_vs_median_crowd": round(float(picks[0]["crowd_score"] - np.median(cs)), 3),
        "honest_disclosure": [
            "本号码中头奖概率严格 = 1/17,721,088, 与任何其它号码完全相同; 守号/换号/机选概率一致。",
            "模型唯一作用: 一旦中奖, 同时中奖人数期望更少 → 单份奖金更高。OOS 验证最热vs最冷号实际同中人数差 1.55 倍。",
            "开奖号码本项目已严格证实 iid 不可预测; 本模型预测的是彩民扎堆行为(可预测), 非开奖结果。",
            "守号唯一真实风险是行为锁定(不敢停); 停买当期开出你的号不构成任何损失。",
            "建议: 固定小额(如每期1注2元)当娱乐订阅, 允许随时停。",
        ],
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("self_check:", json.dumps(out["self_check"], ensure_ascii=False))
    print(f"handbook 通过: {int(m.sum())}/{len(R)}, 推荐拥挤分 vs 中位: {out['picks_vs_median_crowd']}")
    for i, p in enumerate(picks, 1):
        print(f"  注{i}: 红 {p['reds']} 蓝 {p['blue']:>2} | 和={p['sum']} AC={p['ac']} 大号={p['n_big_nums']} 拥挤分={p['crowd_score']}")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
