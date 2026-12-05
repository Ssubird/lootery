"""Stage78 - 同框架严格复核 Stage75 swap_budget 192 配置.

复用 stage75 plan matrix，对每个 (plan, pool_size) vs baseline_main 做：
  1. 240 期 paired bootstrap (n=5000)
  2. Bonferroni 校正 (n_tests = 192)
  3. Gumbel max-of-N null: top-1 delta 在 H0 下是否仍异常
  4. Fat-tail check: 剔除最大单期 net 后 delta 是否仍正

输出 reports/stage78_swap_budget_falsification_recheck/{summary.json,final_report.md}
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

from co_data_mingpan.negative_pool_core.common import pool_hits
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage73_positive_rerank_optimizer import run as stage73  # noqa: E402
from experiments.stage75_swap_budget_optimizer import run as stage75  # noqa: E402

POOL_SIZES = (12, 20, 30, 40)
BOOTSTRAP_ITERS = 5000
MAX_OF_N_ITERS = 10000
RNG_SEED = 20260528


@dataclass(frozen=True)
class Stage78Config:
    history_path: Path
    stage39_report_path: Path
    output_dir: Path


def run(config: Stage78Config) -> dict[str, Any]:
    rng = random.Random(RNG_SEED)
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * stage73.TRAIN_FRACTION)
    cache = stage73.stage69.OrganicCache(
        history_rows,
        {row.period: index for index, row in enumerate(history_rows)},
    )
    bundle = stage73._train_rankers(records[:split], cache)
    plans = stage75._plan_matrix(records, cache, bundle)

    baseline_hits = _hits_by_pool(records, plans["baseline_main"])

    plan_results: list[dict[str, Any]] = []
    for name, plan_rows in plans.items():
        if name == "baseline_main":
            continue
        hits_by_pool = _hits_by_pool(records, plan_rows)
        for size in POOL_SIZES:
            full_hits = hits_by_pool[size]
            full_base = baseline_hits[size]
            test_hits = full_hits[split:]
            test_base = full_base[split:]
            full_stat = _stats(full_hits, full_base, rng)
            test_stat = _stats(test_hits, test_base, rng)
            plan_results.append({
                "plan": name,
                "pool_size": size,
                "n_train": split,
                "n_test": len(records) - split,
                "n_full": len(records),
                "full": full_stat,
                "test": test_stat,
            })

    plan_results.sort(key=lambda row: -row["test"]["mean_diff"])

    n_tests = len(plan_results)
    bonferroni_alpha = 0.05 / n_tests

    for row in plan_results:
        row["test"]["bonferroni_pass"] = row["test"]["p_one_sided"] < bonferroni_alpha
        row["full"]["bonferroni_pass"] = row["full"]["p_one_sided"] < bonferroni_alpha

    max_test_mean_diffs = [row["test"]["mean_diff"] for row in plan_results]
    max_full_mean_diffs = [row["full"]["mean_diff"] for row in plan_results]

    gumbel = _max_of_n_null(
        records_count=len(records) - split,
        baseline_hits_test=[baseline_hits[size][split:] for size in POOL_SIZES],
        n_configs=n_tests,
        iters=MAX_OF_N_ITERS,
        rng=rng,
    )
    observed_max_test = max(max_test_mean_diffs)
    p_max_of_n_test = sum(1 for value in gumbel["max_samples"] if value >= observed_max_test) / len(gumbel["max_samples"])

    top10 = plan_results[:10]
    for row in top10:
        full_hits = _hits_by_pool(records, plans[row["plan"]])[row["pool_size"]]
        full_base = baseline_hits[row["pool_size"]]
        test_diffs = [a - b for a, b in zip(full_hits[split:], full_base[split:])]
        worst_idx = max(range(len(test_diffs)), key=lambda i: test_diffs[i])
        net_excluded = sum(test_diffs) - test_diffs[worst_idx]
        n_excluded = len(test_diffs) - 1
        row["fat_tail"] = {
            "best_period_net_gain": test_diffs[worst_idx],
            "delta_excluding_best": net_excluded / n_excluded,
            "still_positive_after_exclusion": (net_excluded / n_excluded) > 0,
        }

    payload = {
        "stage": "stage78_swap_budget_falsification_recheck",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_report": str(config.stage39_report_path),
        "config": {
            "n_records": len(records),
            "train_periods": split,
            "test_periods": len(records) - split,
            "bootstrap_iters": BOOTSTRAP_ITERS,
            "max_of_n_iters": MAX_OF_N_ITERS,
            "n_tests": n_tests,
            "bonferroni_alpha": bonferroni_alpha,
        },
        "max_of_n_null": {
            "n_configs": n_tests,
            "observed_max_test_mean_diff": observed_max_test,
            "h0_mean": gumbel["mean"],
            "h0_p95": gumbel["p95"],
            "h0_p99": gumbel["p99"],
            "p_max_of_n_test": p_max_of_n_test,
        },
        "summary": {
            "n_total_plan_pool_configs": n_tests,
            "n_bonferroni_pass_test": sum(1 for row in plan_results if row["test"]["bonferroni_pass"]),
            "n_bonferroni_pass_full": sum(1 for row in plan_results if row["full"]["bonferroni_pass"]),
            "best_test_plan": plan_results[0]["plan"] + f"::pool{plan_results[0]['pool_size']}",
            "best_test_mean_diff": plan_results[0]["test"]["mean_diff"],
            "best_test_p_one_sided": plan_results[0]["test"]["p_one_sided"],
        },
        "top10_with_fat_tail": top10,
        "all_plan_results": plan_results,
    }

    _write(payload, config.output_dir)
    return payload


def _hits_by_pool(records: Sequence[Any], plan_rows: Sequence[Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {size: [] for size in POOL_SIZES}
    for row, plan in zip(records, plan_rows):
        for size in POOL_SIZES:
            out[size].append(pool_hits(plan.ranking[:size], row.actual))
    return out


def _stats(hits: Sequence[int], baseline: Sequence[int], rng: random.Random) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(hits, baseline)]
    n = len(diffs)
    mean_diff = sum(diffs) / n if n else 0.0
    variance = sum((value - mean_diff) ** 2 for value in diffs) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(variance)
    se = sd / math.sqrt(n) if n else float("nan")
    z = mean_diff / se if se > 0 else 0.0

    p_one_sided = _paired_bootstrap_p(diffs, rng)
    return {
        "mean_diff": mean_diff,
        "sd": sd,
        "se": se,
        "z": z,
        "p_one_sided": p_one_sided,
        "n": n,
    }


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
    baseline_hits_test: Sequence[Sequence[int]],
    n_configs: int,
    iters: int,
    rng: random.Random,
) -> dict[str, Any]:
    if not baseline_hits_test or records_count == 0:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max_samples": [0.0]}
    pooled_sds: list[float] = []
    for hits in baseline_hits_test:
        n = len(hits)
        mean_h = sum(hits) / n
        var_h = sum((value - mean_h) ** 2 for value in hits) / max(n - 1, 1)
        pooled_sds.append(math.sqrt(var_h) * math.sqrt(2.0))
    sd = sum(pooled_sds) / len(pooled_sds)
    se = sd / math.sqrt(records_count)

    max_samples: list[float] = []
    for _ in range(iters):
        max_diff = max(rng.gauss(0.0, se) for _ in range(n_configs))
        max_samples.append(max_diff)
    max_samples.sort()
    p95 = max_samples[int(0.95 * len(max_samples))]
    p99 = max_samples[int(0.99 * len(max_samples))]
    mean = sum(max_samples) / len(max_samples)
    return {"mean": mean, "p95": p95, "p99": p99, "max_samples": max_samples, "se_used": se}


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    payload_to_dump = {key: value for key, value in payload.items() if key != "max_of_n_null"}
    payload_to_dump["max_of_n_null"] = {
        key: value for key, value in payload["max_of_n_null"].items() if key != "max_samples"
    }
    summary_path.write_text(json.dumps(payload_to_dump, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "final_report.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    summary = payload["summary"]
    cfg = payload["config"]
    h0 = payload["max_of_n_null"]
    lines = [
        "# Stage78: 同框架严格复核 Stage75 swap_budget 192 配置",
        "",
        f"- generated: `{payload['generated_at']}`",
        f"- n_configs: `{cfg['n_tests']}` (plan × pool)",
        f"- train/test: `{cfg['train_periods']}` / `{cfg['test_periods']}`",
        f"- bootstrap iters: `{cfg['bootstrap_iters']}`",
        f"- Bonferroni α: `{cfg['bonferroni_alpha']:.5f}`",
        "",
        "## TL;DR",
        "",
        f"- 192 配置中 test paired-bootstrap p<Bonferroni 阈值的: **{summary['n_bonferroni_pass_test']}**",
        f"- 240 期 full-window p<Bonferroni 阈值的: **{summary['n_bonferroni_pass_full']}**",
        f"- max-of-N null (n={h0['n_configs']}) 下 top-1 test delta `{h0['observed_max_test_mean_diff']:+.4f}` 的 p = **{payload['max_of_n_null']['p_max_of_n_test']:.4f}**",
        f"- H0 mean = `{h0['h0_mean']:+.4f}`, p95 = `{h0['h0_p95']:+.4f}`, p99 = `{h0['h0_p99']:+.4f}`",
        "",
        "## Top10 by test mean_diff + fat-tail check",
        "",
        "| Plan | Pool | mean_diff | p_1sided | Bonferroni? | best_period_net | Δ_excl_best | 剔除大单后仍正? |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for row in payload["top10_with_fat_tail"]:
        bonf = "✓" if row["test"]["bonferroni_pass"] else "✗"
        still = "✓" if row["fat_tail"]["still_positive_after_exclusion"] else "✗"
        lines.append(
            f"| `{row['plan']}` | {row['pool_size']} | {row['test']['mean_diff']:+.3f} | "
            f"{row['test']['p_one_sided']:.4f} | {bonf} | "
            f"{row['fat_tail']['best_period_net_gain']:+d} | "
            f"{row['fat_tail']['delta_excluding_best']:+.3f} | {still} |"
        )
    lines.extend([
        "",
        "## All plans by test mean_diff",
        "",
        "| Plan | Pool | mean_diff | z | p_1sided | Bonferroni? |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for row in payload["all_plan_results"]:
        bonf = "✓" if row["test"]["bonferroni_pass"] else "✗"
        lines.append(
            f"| `{row['plan']}` | {row['pool_size']} | {row['test']['mean_diff']:+.3f} | "
            f"{row['test']['z']:+.2f} | {row['test']['p_one_sided']:.4f} | {bonf} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> Stage78Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "stage78_swap_budget_falsification_recheck")
    args = parser.parse_args(argv)
    return Stage78Config(args.history, args.stage39_report, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print(f"[stage78] n_tests={result['config']['n_tests']}")
    print(f"[stage78] bonferroni_pass_test={result['summary']['n_bonferroni_pass_test']}")
    print(f"[stage78] bonferroni_pass_full={result['summary']['n_bonferroni_pass_full']}")
    print(f"[stage78] best_test={result['summary']['best_test_plan']} delta={result['summary']['best_test_mean_diff']:+.4f} p={result['summary']['best_test_p_one_sided']:.4f}")
    print(f"[stage78] max-of-N null p={result['max_of_n_null']['p_max_of_n_test']:.4f}")
