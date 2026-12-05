"""Stage123 family: pick5 精选层共识.

5 来源各取精选 5 号 (s52p/datap/mpp/resp/s109p), 检验:
  - 5 来源投票 >=2 / >=3 (规则引用全部 5 来源, 任一缺失该期跳过)
  - 全部两两交集 C(5,2)=10 配置 (两来源任一缺失该期跳过)
统一协议: 超几何 null + 2000 轮置换 (seed=123), 全配置如实报告.
"""
import json
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion")
DATASET = BASE / "dataset.json"
OUT = BASE / "family_pick5_results.json"

N_BALLS = 80
N_DRAWN = 20
PERM_ROUNDS = 2000
SEED = 123
TOP_K = 5
SOURCE_NAMES = ["s52p", "datap", "mpp", "resp", "s109p"]


def top5_by_freq(tickets):
    """票集中号码频次 top5, 并列按号码升序."""
    if not tickets:
        return None
    counts = Counter(n for t in tickets for n in t)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [n for n, _ in ranked[:TOP_K]]


def extract_sources(period):
    """每期提取 5 来源的精选 5 号; 缺失为 None."""
    return {
        "s52p": top5_by_freq(period.get("stage52_main_tickets")),
        "datap": period.get("line_data_pick5") or None,
        "mpp": period.get("line_mingpan_pick5") or None,
        "resp": period.get("line_residual_pick5") or None,
        "s109p": top5_by_freq(period.get("stage109_primary_tickets")),
    }


def vote_rule(sources, names, min_votes):
    """names 全部存在才参与; 返回得票 >= min_votes 的号码集合, 缺失返回 None."""
    picks = [sources[n] for n in names]
    if any(p is None for p in picks):
        return None
    votes = Counter(n for p in picks for n in set(p))
    return sorted(n for n, v in votes.items() if v >= min_votes)


def intersect_rule(sources, a, b):
    """两来源精选交集; 任一缺失返回 None."""
    pa, pb = sources[a], sources[b]
    if pa is None or pb is None:
        return None
    return sorted(set(pa) & set(pb))


def hypergeom_moments(k):
    p = N_DRAWN / N_BALLS
    e = k * p
    var = k * p * (1 - p) * (N_BALLS - k) / (N_BALLS - 1)
    return e, var


def perm_pvalue(per_period_ks, obs_total, actuals):
    """每轮每期均匀无放回抽 k_t 个号, 命中对照真实开奖."""
    rng = random.Random(SEED)
    balls = list(range(1, N_BALLS + 1))
    count_ge = 0
    for _ in range(PERM_ROUNDS):
        total = 0
        for k, actual in zip(per_period_ks, actuals):
            total += sum(1 for n in rng.sample(balls, k) if n in actual)
        if total >= obs_total:
            count_ge += 1
    return (count_ge + 1) / (PERM_ROUNDS + 1)


def evaluate_config(name, picks_per_period):
    """picks_per_period: [(period, set_or_None, actual_set), ...]"""
    ks, hits_list, actuals = [], [], []
    exp_sum, var_sum = 0.0, 0.0
    for _, pick, actual in picks_per_period:
        if pick is None or len(pick) == 0:
            continue
        k = len(pick)
        h = len(set(pick) & actual)
        e, var = hypergeom_moments(k)
        ks.append(k)
        hits_list.append(h)
        actuals.append(actual)
        exp_sum += e
        var_sum += var
    n_periods = len(ks)
    total_picked = sum(ks)
    total_hits = sum(hits_list)
    z = (total_hits - exp_sum) / (var_sum ** 0.5) if var_sum > 0 else 0.0
    p_perm = perm_pvalue(ks, total_hits, actuals) if n_periods > 0 else 1.0
    return {
        "config": name,
        "n_periods": n_periods,
        "total_picked": total_picked,
        "total_hits": total_hits,
        "expected_hits": round(exp_sum, 3),
        "z": round(z, 3),
        "p_perm": round(p_perm, 5),
        "mean_pool_size": round(total_picked / n_periods, 3) if n_periods else 0.0,
    }


def build_configs():
    configs = [
        ("vote_ge2_all5", lambda s: vote_rule(s, SOURCE_NAMES, 2)),
        ("vote_ge3_all5", lambda s: vote_rule(s, SOURCE_NAMES, 3)),
    ]
    for a, b in combinations(SOURCE_NAMES, 2):
        configs.append((
            f"pair_{a}_x_{b}",
            lambda s, a=a, b=b: intersect_rule(s, a, b),
        ))
    return configs


def main():
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    periods = data["periods"]
    rows = [(p["period"], extract_sources(p), set(p["actual"])) for p in periods]

    results = []
    for name, rule in build_configs():
        picks = [(pid, rule(src), actual) for pid, src, actual in rows]
        res = evaluate_config(name, picks)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))

    payload = {
        "family": "pick5_consensus",
        "protocol": {
            "null": "hypergeometric iid H(80,20,k_t)",
            "perm_rounds": PERM_ROUNDS,
            "seed": SEED,
            "p_perm": "(count(perm_total>=obs)+1)/(rounds+1)",
            "skip_rule": "规则引用的来源该期缺失或 k_t=0 -> 该期跳过",
        },
        "n_configs": len(results),
        "results": results,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
