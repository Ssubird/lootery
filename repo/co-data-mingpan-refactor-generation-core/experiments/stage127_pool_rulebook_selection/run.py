"""Stage127: rulebook selectors for choosing 6 codes from the main-arch pool.

The pool itself is taken from Stage126. This stage tests whether human-readable
trend rules (repeat quota, hot/cold, overdue, balance, tails) beat exact
random-6-from-the-same-pool, which isolates in-pool selection edge.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE126_DATASET = ROOT / "experiments" / "stage126_mainarch_fushi6" / "dataset.json"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
RESULTS_PATH = DIR / "rulebook_results.json"
SUMMARY_PATH = DIR / "summary.md"

SET_SIZE = 6
MID4_THRESHOLD = 4
MID5_THRESHOLD = 5
LOW_HIGH_SPLIT = 40
BALANCE_TARGET = SET_SIZE // 2
ZONE_SIZE = 20
N_ZONES = 4
ZONE_PICK_TARGET = 1
TAIL_MOD = 10
REPEAT_QUOTAS = (0, 1, 2, 3)
HOT_COLD_WINDOWS = (5, 10, 20)
OVERLAP_WINDOWS = (2, 3)
FAMILY_WISE_ALPHA = 0.05


@dataclass(frozen=True)
class PeriodContext:
    record: dict
    prior_draws: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class NullLookups:
    mid4: dict
    mid5: dict


Selector = Callable[[PeriodContext], list[int]]


def load_json(path: Path) -> object:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_contexts() -> list[PeriodContext]:
    payload = load_json(STAGE126_DATASET)
    history = load_json(HISTORY_PATH)
    records = sorted(payload["records"], key=lambda row: int(row["period"]))
    draws_by_period = {
        int(row["period"]): tuple(int(n) for n in row["numbers"])
        for row in history
    }
    all_periods = sorted(draws_by_period)
    contexts: list[PeriodContext] = []
    for record in records:
        period = int(record["period"])
        prior = tuple(draws_by_period[p] for p in all_periods if p < period)
        if not prior:
            raise ValueError(f"no prior draws for period {period}")
        contexts.append(PeriodContext(record=record, prior_draws=prior))
    return contexts


def pool(ctx: PeriodContext) -> list[int]:
    return [int(n) for n in ctx.record["pool"]]


def score_map(ctx: PeriodContext) -> dict[int, float]:
    return {int(num): float(val) for num, val in ctx.record["pool_scored"].items()}


def by_score(ctx: PeriodContext) -> list[int]:
    scores = score_map(ctx)
    return sorted(pool(ctx), key=lambda num: (-scores[num], num))


def consensus_counts(ctx: PeriodContext) -> Counter[int]:
    counts: Counter[int] = Counter()
    for entry in ctx.record["per_policy"]:
        counts.update(int(n) for n in entry["ticket"])
    return counts


def history_counts(ctx: PeriodContext, window: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    for draw in ctx.prior_draws[-window:]:
        counts.update(draw)
    return counts


def gap_since_seen(ctx: PeriodContext) -> dict[int, int]:
    gaps: dict[int, int] = {}
    for number in pool(ctx):
        gap = 1
        for draw in reversed(ctx.prior_draws):
            if number in draw:
                break
            gap += 1
        gaps[number] = gap
    return gaps


def fill_by_score(ctx: PeriodContext, chosen: list[int]) -> list[int]:
    result = list(dict.fromkeys(chosen))
    for number in by_score(ctx):
        if len(result) >= SET_SIZE:
            break
        if number not in result:
            result.append(number)
    return result[:SET_SIZE]


def take_ranked(ctx: PeriodContext, ranked: list[int]) -> list[int]:
    return fill_by_score(ctx, ranked[:SET_SIZE])


def select_score_top6(ctx: PeriodContext) -> list[int]:
    return by_score(ctx)[:SET_SIZE]


def select_count_top6(ctx: PeriodContext) -> list[int]:
    counts = consensus_counts(ctx)
    scores = score_map(ctx)
    ranked = sorted(pool(ctx), key=lambda n: (-counts[n], -scores[n], n))
    return ranked[:SET_SIZE]


def make_repeat_quota_selector(quota: int) -> Selector:
    def selector(ctx: PeriodContext) -> list[int]:
        last_draw = set(ctx.prior_draws[-1])
        repeated = [n for n in by_score(ctx) if n in last_draw]
        non_repeated = [n for n in by_score(ctx) if n not in last_draw]
        return fill_by_score(ctx, repeated[:quota] + non_repeated[: SET_SIZE - quota])

    return selector


def make_hot_selector(window: int) -> Selector:
    def selector(ctx: PeriodContext) -> list[int]:
        counts = history_counts(ctx, window)
        scores = score_map(ctx)
        ranked = sorted(pool(ctx), key=lambda n: (-counts[n], -scores[n], n))
        return ranked[:SET_SIZE]

    return selector


def make_cold_selector(window: int) -> Selector:
    def selector(ctx: PeriodContext) -> list[int]:
        counts = history_counts(ctx, window)
        scores = score_map(ctx)
        ranked = sorted(pool(ctx), key=lambda n: (counts[n], -scores[n], n))
        return ranked[:SET_SIZE]

    return selector


def select_overdue_top6(ctx: PeriodContext) -> list[int]:
    gaps = gap_since_seen(ctx)
    scores = score_map(ctx)
    ranked = sorted(pool(ctx), key=lambda n: (-gaps[n], -scores[n], n))
    return ranked[:SET_SIZE]


def select_fresh_top6(ctx: PeriodContext) -> list[int]:
    gaps = gap_since_seen(ctx)
    scores = score_map(ctx)
    ranked = sorted(pool(ctx), key=lambda n: (gaps[n], -scores[n], n))
    return ranked[:SET_SIZE]


def select_trend_up_top6(ctx: PeriodContext) -> list[int]:
    recent = history_counts(ctx, 5)
    older = history_counts(ctx, 20)
    scores = score_map(ctx)
    ranked = sorted(pool(ctx), key=lambda n: (-(recent[n] * 4 - older[n]), -scores[n], n))
    return ranked[:SET_SIZE]


def select_trend_down_top6(ctx: PeriodContext) -> list[int]:
    recent = history_counts(ctx, 5)
    older = history_counts(ctx, 20)
    scores = score_map(ctx)
    ranked = sorted(pool(ctx), key=lambda n: (recent[n] * 4 - older[n], -scores[n], n))
    return ranked[:SET_SIZE]


def make_last_window_overlap_selector(window: int) -> Selector:
    def selector(ctx: PeriodContext) -> list[int]:
        counts = history_counts(ctx, window)
        scores = score_map(ctx)
        ranked = sorted(pool(ctx), key=lambda n: (-counts[n], -scores[n], n))
        return ranked[:SET_SIZE]

    return selector


def select_parity_balanced(ctx: PeriodContext) -> list[int]:
    odds = [n for n in by_score(ctx) if n % 2 == 1]
    evens = [n for n in by_score(ctx) if n % 2 == 0]
    return fill_by_score(ctx, odds[:BALANCE_TARGET] + evens[:BALANCE_TARGET])


def select_low_high_balanced(ctx: PeriodContext) -> list[int]:
    low = [n for n in by_score(ctx) if n <= LOW_HIGH_SPLIT]
    high = [n for n in by_score(ctx) if n > LOW_HIGH_SPLIT]
    return fill_by_score(ctx, low[:BALANCE_TARGET] + high[:BALANCE_TARGET])


def select_zone_balanced(ctx: PeriodContext) -> list[int]:
    chosen: list[int] = []
    for zone in range(N_ZONES):
        start = zone * ZONE_SIZE + 1
        end = start + ZONE_SIZE - 1
        zone_numbers = [n for n in by_score(ctx) if start <= n <= end]
        chosen.extend(zone_numbers[:ZONE_PICK_TARGET])
    return fill_by_score(ctx, chosen)


def select_tail_diverse(ctx: PeriodContext) -> list[int]:
    chosen: list[int] = []
    used_tails: set[int] = set()
    for number in by_score(ctx):
        tail = number % TAIL_MOD
        if tail in used_tails:
            continue
        chosen.append(number)
        used_tails.add(tail)
        if len(chosen) >= SET_SIZE:
            break
    return fill_by_score(ctx, chosen)


def select_prefer_adjacent(ctx: PeriodContext) -> list[int]:
    candidates = set(pool(ctx))
    adjacency = {
        n: int(n - 1 in candidates) + int(n + 1 in candidates)
        for n in candidates
    }
    scores = score_map(ctx)
    ranked = sorted(candidates, key=lambda n: (-adjacency[n], -scores[n], n))
    return list(ranked[:SET_SIZE])


def select_avoid_adjacent(ctx: PeriodContext) -> list[int]:
    chosen: list[int] = []
    for number in by_score(ctx):
        if all(abs(number - existing) > 1 for existing in chosen):
            chosen.append(number)
        if len(chosen) >= SET_SIZE:
            break
    return fill_by_score(ctx, chosen)


def build_selectors() -> dict[str, Selector]:
    selectors: dict[str, Selector] = {
        "score_top6": select_score_top6,
        "count_top6": select_count_top6,
        "overdue_top6": select_overdue_top6,
        "fresh_top6": select_fresh_top6,
        "trend_up_top6": select_trend_up_top6,
        "trend_down_top6": select_trend_down_top6,
        "parity_balanced": select_parity_balanced,
        "low_high_balanced": select_low_high_balanced,
        "zone_balanced": select_zone_balanced,
        "tail_diverse": select_tail_diverse,
        "prefer_adjacent": select_prefer_adjacent,
        "avoid_adjacent": select_avoid_adjacent,
    }
    for quota in REPEAT_QUOTAS:
        selectors[f"repeat{quota}_last1"] = make_repeat_quota_selector(quota)
    for window in HOT_COLD_WINDOWS:
        selectors[f"hot{window}_top6"] = make_hot_selector(window)
        selectors[f"cold{window}_top6"] = make_cold_selector(window)
    for window in OVERLAP_WINDOWS:
        selectors[f"last{window}_overlap_top6"] = make_last_window_overlap_selector(window)
    return selectors


def hit_count(chosen: list[int], draw: list[int]) -> int:
    if len(set(chosen)) != SET_SIZE:
        raise ValueError(f"selector produced {len(set(chosen))} unique numbers: {chosen}")
    return len(set(chosen).intersection(draw))


def selector_overlaps(contexts: list[PeriodContext], selector: Selector) -> list[int]:
    overlaps: list[int] = []
    for ctx in contexts:
        overlaps.append(hit_count(selector(ctx), ctx.record["draw20"]))
    return overlaps


def pool_random_probability(ctx: PeriodContext, threshold: int) -> float:
    draw_hits = len(set(pool(ctx)).intersection(ctx.record["draw20"]))
    pool_size = len(pool(ctx))
    probability = 0.0
    for hits in range(threshold, SET_SIZE + 1):
        if hits > draw_hits or SET_SIZE - hits > pool_size - draw_hits:
            continue
        probability += (
            math.comb(draw_hits, hits)
            * math.comb(pool_size - draw_hits, SET_SIZE - hits)
            / math.comb(pool_size, SET_SIZE)
        )
    return probability


def poisson_binomial_tail(probabilities: list[float], observed: int) -> dict[str, float]:
    distribution = [1.0]
    for probability in probabilities:
        next_dist = [0.0] * (len(distribution) + 1)
        for idx, value in enumerate(distribution):
            next_dist[idx] += value * (1.0 - probability)
            next_dist[idx + 1] += value * probability
        distribution = next_dist
    mean = sum(probabilities)
    variance = sum(p * (1.0 - p) for p in probabilities)
    std = math.sqrt(variance)
    tail = sum(distribution[observed:])
    z = (observed - mean) / std if std > 0 else float("nan")
    return {"mean": mean, "std": std, "z": z, "p_one_sided": tail}


def summarize_selector(name: str, overlaps: list[int], nulls: NullLookups) -> dict:
    mid4 = sum(1 for overlap in overlaps if overlap >= MID4_THRESHOLD)
    mid5 = sum(1 for overlap in overlaps if overlap >= MID5_THRESHOLD)
    return {
        "name": name,
        "overlap_histogram": {str(i): overlaps.count(i) for i in range(SET_SIZE + 1)},
        "mid4plus_count": mid4,
        "z_mid4plus": round((mid4 - nulls.mid4["mean"]) / nulls.mid4["std"], 4),
        "p_mid4plus": round(nulls.mid4["tails"][mid4], 8),
        "mid5_count": mid5,
        "z_mid5": round((mid5 - nulls.mid5["mean"]) / nulls.mid5["std"], 4),
        "p_mid5": round(nulls.mid5["tails"][mid5], 8),
    }


def build_tail_lookup(probabilities: list[float]) -> dict:
    tails = {}
    for observed in range(len(probabilities) + 1):
        tails[observed] = poisson_binomial_tail(probabilities, observed)["p_one_sided"]
    stats = poisson_binomial_tail(probabilities, 0)
    return {"mean": stats["mean"], "std": stats["std"], "tails": tails}


def build_results() -> dict:
    contexts = load_contexts()
    selectors = build_selectors()
    mid4_probabilities = [pool_random_probability(ctx, MID4_THRESHOLD) for ctx in contexts]
    mid5_probabilities = [pool_random_probability(ctx, MID5_THRESHOLD) for ctx in contexts]
    nulls = NullLookups(
        mid4=build_tail_lookup(mid4_probabilities),
        mid5=build_tail_lookup(mid5_probabilities),
    )

    rows = []
    for name, selector in selectors.items():
        overlaps = selector_overlaps(contexts, selector)
        rows.append(summarize_selector(name, overlaps, nulls))
    rows.sort(key=lambda row: (-row["mid4plus_count"], row["p_mid4plus"], row["name"]))

    best = rows[0]
    n_rules = len(rows)
    return {
        "meta": {
            "n_periods": len(contexts),
            "n_rules": n_rules,
            "set_size": SET_SIZE,
            "cost_yuan": SET_SIZE * 2,
            "baseline": "exact per-period random 6 from the same Stage126 main-arch pool",
            "null_mid4plus_mean": round(nulls.mid4["mean"], 4),
            "null_mid4plus_std": round(nulls.mid4["std"], 4),
            "null_mid5_mean": round(nulls.mid5["mean"], 4),
            "bonferroni_alpha": round(FAMILY_WISE_ALPHA / n_rules, 8),
            "best_rule": best["name"],
            "best_bonferroni_p_mid4plus": round(min(1.0, best["p_mid4plus"] * n_rules), 8),
            "mid5_warning": "mid5 expected is below 3 periods under pool-random; treat as descriptive only.",
        },
        "selectors": rows,
    }


def write_summary(payload: dict) -> None:
    meta = payload["meta"]
    rows = payload["selectors"]
    lines = [
        "# Stage127 — 池内走势图规则能否优化 6码复式",
        "",
        f"数据: Stage126 main-arch pool, {meta['n_periods']} 期 OOS。",
        f"基准: {meta['baseline']}。",
        "",
        "## 结论",
        "",
        (
            f"最佳规则 `{meta['best_rule']}` 的 Bonferroni 后 p="
            f"{meta['best_bonferroni_p_mid4plus']:.4f}; "
            "未达到 family-wise 0.05。"
        ),
        "也就是说，重号、冷热、遗漏、均衡、尾数/连号这些池内规则，在当前样本上没有稳健打赢池内随机。",
        "",
        "## Top 规则",
        "",
        "| 规则 | 中4+ | z | raw p | 中5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows[:12]:
        lines.append(
            f"| `{row['name']}` | {row['mid4plus_count']} | "
            f"{row['z_mid4plus']:.2f} | {row['p_mid4plus']:.4f} | {row['mid5_count']} |"
        )
    lines.extend([
        "",
        "## 口径",
        "",
        f"- 池内随机中4+期望: {meta['null_mid4plus_mean']:.2f}，std={meta['null_mid4plus_std']:.2f}。",
        f"- Bonferroni 阈值: {meta['bonferroni_alpha']:.6f}，规则数: {meta['n_rules']}。",
        f"- {meta['mid5_warning']}",
        "- 这个实验只检验“从已给定池子里挑 6 个”的规则，不重新评估池子本身。",
    ])
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_results()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(payload)
    best = payload["selectors"][0]
    print(
        f"best={best['name']} mid4+={best['mid4plus_count']} "
        f"z={best['z_mid4plus']} raw_p={best['p_mid4plus']} "
        f"bonf_p={payload['meta']['best_bonferroni_p_mid4plus']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
