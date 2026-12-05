"""Stage124: 第二层人工筛选实际成绩的组级显著性检验.

统计纪律:
- 快乐8 每期 20/80, k 码票命中数 ~ Hypergeom(80,20,k), E=k/4.
- 同期多票共享同一次开奖 -> 组级 null 按期模拟整次开奖后全组计分.
- MC: numpy seed=123, N_SIMS=100000. 报告全部配置.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
N_SIMS = 100_000
SEED = 123
POOL = 80
DRAW = 20


def load_tickets():
    data = json.loads((BASE / "verified_tickets.json").read_text(encoding="utf-8"))
    return data["tickets"]


def hypergeom_pmf(x, k):
    """P(X=x), X = k 码票命中数, H(80,20,k). 精确整数计算."""
    if x < 0 or x > min(k, DRAW):
        return 0.0
    return math.comb(DRAW, x) * math.comb(POOL - DRAW, k - x) / math.comb(POOL, k)


def hypergeom_sf_ge(x, k):
    """P(X>=x) 精确尾概率."""
    return sum(hypergeom_pmf(i, k) for i in range(x, min(k, DRAW) + 1))


def simulate_ticket_hits(tickets):
    """每期模拟整次开奖 (20/80), 同期全部票共享; 返回 idx -> (N_SIMS,) 命中数."""
    rng = np.random.default_rng(SEED)
    sims = {}
    rows = np.arange(N_SIMS)[:, None]
    for period in sorted({t["period"] for t in tickets}):
        idxs = [i for i, t in enumerate(tickets) if t["period"] == period]
        vals = rng.random((N_SIMS, POOL))
        top = np.argpartition(vals, DRAW, axis=1)[:, :DRAW]
        mask = np.zeros((N_SIMS, POOL), dtype=bool)
        mask[rows, top] = True
        for i in idxs:
            cols = np.asarray(tickets[i]["ticket"]) - 1
            sims[i] = mask[:, cols].sum(axis=1).astype(np.int16)
    return sims


def group_stats(name, idxs, tickets, sims):
    """组级 MC 检验: 全组票同期共享开奖, total_hits vs MC null."""
    obs = int(sum(tickets[i]["hits"] for i in idxs))
    expected = sum(len(tickets[i]["ticket"]) / 4 for i in idxs)
    total = np.zeros(N_SIMS, dtype=np.int32)
    for i in idxs:
        total += sims[i]
    mean, std = float(total.mean()), float(total.std(ddof=0))
    z = (obs - mean) / std if std > 0 else 0.0
    p_pos = float((np.count_nonzero(total >= obs) + 1) / (N_SIMS + 1))
    p_neg = float((np.count_nonzero(total <= obs) + 1) / (N_SIMS + 1))
    p_two = min(1.0, 2 * min(p_pos, p_neg))
    return {
        "name": name,
        "n_tickets": len(idxs),
        "periods": sorted({tickets[i]["period"] for i in idxs}),
        "total_hits": obs,
        "expected": expected,
        "mc_mean": round(mean, 4),
        "mc_std": round(std, 4),
        "z": round(z, 4),
        "p_mc_one_sided_positive": round(p_pos, 6),
        "p_mc_one_sided_negative": round(p_neg, 6),
        "p_mc_two_sided": round(p_two, 6),
    }


def user_per_ticket(tickets):
    """user 组逐票精确超几何尾概率 + 参照概率."""
    rows = []
    for t in tickets:
        if t["group"] != "user":
            continue
        k, h = len(t["ticket"]), t["hits"]
        rows.append({
            "period": t["period"],
            "ticket": t["ticket"],
            "hits": h,
            "expected": k / 4,
            "p_exact_ge_obs": round(hypergeom_sf_ge(h, k), 6),
        })
    return rows


def hindsight_report(tickets):
    """事后构造票单独报告, 不进组检验."""
    rows = [t for t in tickets if t["group"] == "hindsight_claim"]
    p6 = hypergeom_pmf(6, 6)
    return {
        "n_tickets": len(rows),
        "total_hits": int(sum(t["hits"] for t in rows)),
        "all_six_of_six": all(t["hits"] == 6 for t in rows),
        "p_single_ticket_6of6": p6,
        "p_six_tickets_all_6of6_if_prospective": p6 ** len(rows),
        "verdict": "6 张票全部 6/6, 若为事前预测其联合概率 ~p^6 (天文级小); "
                   "唯一合理解释是事后用已开奖号构造, 不计入实战成绩.",
        "tickets": [{"period": t["period"], "ticket": t["ticket"], "hits": t["hits"]}
                    for t in rows],
    }


def template_timeline(tickets, sims, timeline):
    """每版规则票的实际表现 (规则均为拟合上一期开奖而改)."""
    rows = []
    templates = []
    for t in tickets:
        if t["group"] in ("gpt_pick5", "gpt_6code") and t["template"] not in templates:
            templates.append(t["template"])
    for tpl in templates:
        idxs = [i for i, t in enumerate(tickets) if t["template"] == tpl]
        rows.append(group_stats(tpl, idxs, tickets, sims))
    return {"rule_timeline_as_recorded": timeline, "per_template": rows}


def main():
    tickets = load_tickets()
    inputs = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
    executed = [t for t in tickets if t["group"] != "hindsight_claim"]
    sims = simulate_ticket_hits(tickets)

    def idxs_of(*groups):
        return [i for i, t in enumerate(tickets) if t["group"] in groups]

    groups = [
        group_stats("gpt_pick5", idxs_of("gpt_pick5"), tickets, sims),
        group_stats("gpt_6code", idxs_of("gpt_6code"), tickets, sims),
        group_stats("user", idxs_of("user"), tickets, sims),
        group_stats("combined_executed",
                    idxs_of("gpt_pick5", "gpt_6code", "user"), tickets, sims),
    ]

    user_rows = user_per_ticket(tickets)
    p_ge3_6code = hypergeom_sf_ge(3, 6)
    result = {
        "config": {"n_sims": N_SIMS, "seed": SEED, "pool": POOL, "draw": DRAW,
                   "null": "每期独立模拟整次开奖 20/80, 同期全部票共享同一开奖后计分",
                   "n_executed_tickets": len(executed)},
        "group_tests": groups,
        "user_supplement": {
            "per_ticket_exact": user_rows,
            "p_random_6code_ge3": round(p_ge3_6code, 6),
            "selection_bias_warning": (
                "这 3 张是用户记得并上报的票, 不是全量下注记录; "
                "若存在未上报的低命中票, 该组 z/p 系统性偏乐观, "
                "任何 p<0.05 都不能当作证据."),
        },
        "hindsight_claim": hindsight_report(tickets),
        "template_analysis": template_timeline(
            tickets, sims, inputs["rule_templates_timeline"]),
    }
    out = BASE / "scoring_results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"written: {out}")
    for g in groups:
        print(f"{g['name']}: hits={g['total_hits']} exp={g['expected']} "
              f"z={g['z']} p+={g['p_mc_one_sided_positive']} "
              f"p2={g['p_mc_two_sided']}")
    for r in result["template_analysis"]["per_template"]:
        print(f"  [tpl] {r['name']}: hits={r['total_hits']} exp={r['expected']} "
              f"z={r['z']} p+={r['p_mc_one_sided_positive']}")
    print(f"user per-ticket: {[(r['hits'], r['p_exact_ge_obs']) for r in user_rows]}")
    print(f"P(random 6-code >=3) = {p_ge3_6code:.6f}")


if __name__ == "__main__":
    main()
