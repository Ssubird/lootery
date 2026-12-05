"""Stage80a - 对 dbscan_hot / organic_purchase / pair_lift 几个 stand-alone source
做同框架 (paired bootstrap + Bonferroni + max-of-N) 严格验证，确认是否值得注入 stage39 GBM.

测试每个 source 的 top-K pool (K=12/20/30/40) hit_rate vs baseline_main 240 期 paired bootstrap.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core.common import complete_ranking, pool_hits
from co_data_mingpan.negative_pool_core import organic_features as stage69
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage73_positive_rerank_optimizer import run as stage73  # noqa: E402

POOL_SIZES = (12, 20, 30, 40)
BOOTSTRAP_ITERS = 5000
MAX_OF_N_ITERS = 10000
RNG_SEED = 20260528


@dataclass(frozen=True)
class Stage80aConfig:
    history_path: Path
    stage39_report_path: Path
    output_dir: Path


def run(config: Stage80aConfig) -> dict[str, Any]:
    rng = random.Random(RNG_SEED)
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    period_index = {row.period: index for index, row in enumerate(history_rows)}
    cache = stage69.OrganicCache(history_rows, period_index)

    split = int(len(records) * stage73.TRAIN_FRACTION)
    bundle = stage73._train_rankers(records[:split], cache)

    source_rankings: dict[str, list[Sequence[int]]] = {
        "baseline_main": [],
        "pair_lift_w240": [],
        "organic_purchase": [],
        "organic_balanced": [],
        "blend_pair_organic": [],
        "pairwise_model": [],
        "dbscan_hot_kill": [],
    }
    for row in records:
        source_rankings["baseline_main"].append(complete_ranking(row.state.positive))
        source_rankings["pair_lift_w240"].append(complete_ranking(stage73._positive_candidates(row, cache, "pair")))
        source_rankings["organic_purchase"].append(complete_ranking(stage73._positive_candidates(row, cache, "organic_purchase")))
        source_rankings["organic_balanced"].append(complete_ranking(_organic_balanced(row, cache)))
        source_rankings["blend_pair_organic"].append(complete_ranking(stage73._blend_candidates(row, cache)))
        source_rankings["pairwise_model"].append(
            complete_ranking(stage73._model_candidates(row, cache, bundle.pairwise, "pairwise"))
        )
        blocked = stage73._negative_pool(row, cache)
        kill_pool = _kill_then_complete(row.state.positive, blocked)
        source_rankings["dbscan_hot_kill"].append(kill_pool)

    baseline_hits_by_pool = _hits_by_pool(records, source_rankings["baseline_main"])

    plan_results: list[dict[str, Any]] = []
    for name, rankings in source_rankings.items():
        if name == "baseline_main":
            continue
        hits_by_pool = _hits_by_pool(records, rankings)
        for size in POOL_SIZES:
            full_hits = hits_by_pool[size]
            full_base = baseline_hits_by_pool[size]
            full_stat = _stats(full_hits, full_base, rng)
            test_hits = full_hits[split:]
            test_base = full_base[split:]
            test_stat = _stats(test_hits, test_base, rng)
            plan_results.append({
                "source": name,
                "pool_size": size,
                "n_full": len(records),
                "n_test": len(records) - split,
                "full": full_stat,
                "test": test_stat,
            })

    plan_results.sort(key=lambda row: -row["full"]["mean_diff"])
    n_tests = len(plan_results)
    bonferroni_alpha = 0.05 / n_tests
    for row in plan_results:
        row["full"]["bonferroni_pass"] = row["full"]["p_one_sided"] < bonferroni_alpha
        row["test"]["bonferroni_pass"] = row["test"]["p_one_sided"] < bonferroni_alpha

    gumbel_full = _max_of_n_null(
        records_count=len(records),
        baseline_hits=[baseline_hits_by_pool[size] for size in POOL_SIZES],
        n_configs=n_tests,
        iters=MAX_OF_N_ITERS,
        rng=rng,
    )
    observed_max_full = max(row["full"]["mean_diff"] for row in plan_results)
    p_max_full = sum(1 for value in gumbel_full["max_samples"] if value >= observed_max_full) / len(gumbel_full["max_samples"])

    payload = {
        "stage": "stage80a_source_signal_falsification",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "n_records": len(records),
            "n_sources": len(source_rankings) - 1,
            "n_tests": n_tests,
            "bonferroni_alpha": bonferroni_alpha,
            "bootstrap_iters": BOOTSTRAP_ITERS,
            "max_of_n_iters": MAX_OF_N_ITERS,
        },
        "max_of_n_null_full": {
            "observed_max": observed_max_full,
            "h0_mean": gumbel_full["mean"],
            "h0_p95": gumbel_full["p95"],
            "h0_p99": gumbel_full["p99"],
            "p_max_of_n": p_max_full,
        },
        "summary": {
            "n_bonferroni_pass_full": sum(1 for row in plan_results if row["full"]["bonferroni_pass"]),
            "n_bonferroni_pass_test": sum(1 for row in plan_results if row["test"]["bonferroni_pass"]),
            "best_full_source": plan_results[0]["source"] + f"::pool{plan_results[0]['pool_size']}",
            "best_full_delta": plan_results[0]["full"]["mean_diff"],
            "best_full_p": plan_results[0]["full"]["p_one_sided"],
        },
        "results": plan_results,
    }
    _write(payload, config.output_dir)
    return payload


def _organic_balanced(row: Any, cache: stage69.OrganicCache) -> tuple[int, ...]:
    pair = stage73._positive_candidates(row, cache, "pair")
    organic = stage73._positive_candidates(row, cache, "organic_purchase")
    seen: set[int] = set()
    out: list[int] = []
    for left, right in zip(pair, organic):
        for number in (left, right):
            if number not in seen:
                seen.add(number)
                out.append(number)
    return tuple(out)


def _kill_then_complete(positive: Sequence[int], blocked: Sequence[int]) -> tuple[int, ...]:
    blocked_set = set(blocked)
    kept = tuple(number for number in positive if number not in blocked_set)
    return complete_ranking(kept + tuple(blocked))


def _hits_by_pool(records: Sequence[Any], rankings: Sequence[Sequence[int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {size: [] for size in POOL_SIZES}
    for row, ranking in zip(records, rankings):
        for size in POOL_SIZES:
            out[size].append(pool_hits(ranking[:size], row.actual))
    return out


def _stats(hits: Sequence[int], baseline: Sequence[int], rng: random.Random) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(hits, baseline)]
    n = len(diffs)
    mean_diff = sum(diffs) / n if n else 0.0
    variance = sum((value - mean_diff) ** 2 for value in diffs) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(variance)
    se = sd / math.sqrt(n) if n else float("nan")
    z = mean_diff / se if se > 0 else 0.0
    p = _paired_bootstrap_p(diffs, rng)
    return {"mean_diff": mean_diff, "sd": sd, "se": se, "z": z, "p_one_sided": p, "n": n}


def _paired_bootstrap_p(diffs: Sequence[float], rng: random.Random) -> float:
    n = len(diffs)
    if n == 0:
        return 1.0
    observed = sum(diffs) / n
    centered = [value - observed for value in diffs]
    count_ge = 0
    for _ in range(BOOTSTRAP_ITERS):
        sample_mean = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if sample_mean >= observed:
            count_ge += 1
    return count_ge / BOOTSTRAP_ITERS


def _max_of_n_null(
    records_count: int,
    baseline_hits: Sequence[Sequence[int]],
    n_configs: int,
    iters: int,
    rng: random.Random,
) -> dict[str, Any]:
    if not baseline_hits or records_count == 0:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max_samples": [0.0]}
    sds: list[float] = []
    for hits in baseline_hits:
        n = len(hits)
        mean_h = sum(hits) / n
        var_h = sum((value - mean_h) ** 2 for value in hits) / max(n - 1, 1)
        sds.append(math.sqrt(var_h) * math.sqrt(2.0))
    sd = sum(sds) / len(sds)
    se = sd / math.sqrt(records_count)
    samples = sorted(max(rng.gauss(0.0, se) for _ in range(n_configs)) for _ in range(iters))
    return {
        "mean": sum(samples) / len(samples),
        "p95": samples[int(0.95 * len(samples))],
        "p99": samples[int(0.99 * len(samples))],
        "max_samples": samples,
        "se_used": se,
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {k: v for k, v in payload.items()}
    summary["max_of_n_null_full"] = {k: v for k, v in payload["max_of_n_null_full"].items() if k != "max_samples"}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "final_report.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    cfg = payload["config"]
    h0 = payload["max_of_n_null_full"]
    summary = payload["summary"]
    lines = [
        "# Stage80a: 单 source stand-alone signal 严格验证",
        "",
        f"- generated: `{payload['generated_at']}`",
        f"- n_sources: `{cfg['n_sources']}` × `{len(POOL_SIZES)}` pools = `{cfg['n_tests']}` tests",
        f"- Bonferroni α: `{cfg['bonferroni_alpha']:.5f}`",
        "",
        "## TL;DR",
        "",
        f"- Bonferroni 全窗口通过: **{summary['n_bonferroni_pass_full']}** / {cfg['n_tests']}",
        f"- Bonferroni test 通过: **{summary['n_bonferroni_pass_test']}** / {cfg['n_tests']}",
        f"- max-of-N null p (full window): **{h0['p_max_of_n']:.4f}** (observed `{h0['observed_max']:+.4f}` vs H0 mean `{h0['h0_mean']:+.4f}`)",
        "",
        "## All sources × pools by full mean_diff",
        "",
        "| Source | Pool | mean_diff_full | z_full | p_full | Bonferroni? | mean_diff_test | p_test |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in payload["results"]:
        bonf = "✓" if row["full"]["bonferroni_pass"] else "✗"
        lines.append(
            f"| `{row['source']}` | {row['pool_size']} | {row['full']['mean_diff']:+.3f} | "
            f"{row['full']['z']:+.2f} | {row['full']['p_one_sided']:.4f} | {bonf} | "
            f"{row['test']['mean_diff']:+.3f} | {row['test']['p_one_sided']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> Stage80aConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "stage80a_source_signal_falsification")
    args = parser.parse_args(argv)
    return Stage80aConfig(args.history, args.stage39_report, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    summary = result["summary"]
    print(f"[stage80a] n_tests={result['config']['n_tests']}")
    print(f"[stage80a] bonferroni_pass_full={summary['n_bonferroni_pass_full']}")
    print(f"[stage80a] bonferroni_pass_test={summary['n_bonferroni_pass_test']}")
    print(f"[stage80a] best_full={summary['best_full_source']} delta={summary['best_full_delta']:+.4f} p={summary['best_full_p']:.4f}")
    print(f"[stage80a] max-of-N null p={result['max_of_n_null_full']['p_max_of_n']:.4f}")
