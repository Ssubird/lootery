"""Report rendering for Stage136."""

from __future__ import annotations


def build_summary(payload: dict) -> str:
    baseline = payload["baseline_fushi_return"]
    pso_best = payload["pso_best"]["metrics"]
    deltas = payload["pso_best"]["diagnostics"]["baseline_delta_counts"]
    oracle_forensics = payload["fullhit_oracle_forensics"]
    oracle_full = next(row for row in payload["candidate_oracles"] if row["name"] == "full_derived_union")
    lines = [
        "# Stage136 - Overfit GE5 PSO Forensics",
        "",
        payload["meta"]["candidate_rule"],
        "",
        f"Baseline fushi_return: ge5={baseline['ge5']}, ge4={baseline['ge4']}, "
        f"avg={baseline['avg']}, return={baseline['total_return']}, ROI={baseline['roi']:.3f}.",
        "",
        "## Candidate Oracle",
        "",
        oracle_table(payload["candidate_oracles"]),
        "",
        "## Non-Leaking PSO Best",
        "",
        f"global linear PSO: ge5={pso_best['ge5']}, ge4={pso_best['ge4']}, "
        f"avg={pso_best['avg']}, return={pso_best['total_return']}, ROI={pso_best['roi']:.3f}.",
        "",
        f"relative to baseline: gained ge5 periods={deltas.get('ge5_gained_periods', 0)}, "
        f"lost ge5 periods={deltas.get('ge5_lost_periods', 0)}, "
        f"better periods={deltas.get('better_periods', 0)}, worse periods={deltas.get('worse_periods', 0)}.",
        "",
        "## Full-Hit Oracle Verdict",
        "",
        f"full_derived_union oracle reaches ge5={oracle_full['metrics']['ge5']}/"
        f"{oracle_full['metrics']['n_periods']} and exact6={oracle_full['metrics']['exact']}; "
        "the non-leaking PSO does not.",
        "",
        "## PSO Weights",
        "",
        "| feature | weight |",
        "|---|---:|",
    ]
    lines.extend(format_weight(row) for row in payload["pso_best"]["top_weights"])
    lines.extend([
        "",
        "## Oracle Supplement Forensics",
        "",
        f"candidate hits: original_pool={oracle_forensics['candidate_hit_counts']['original_pool']}, "
        f"supplement_only={oracle_forensics['candidate_hit_counts']['supplement_only']}.",
        "",
        f"supplement winner rank buckets: {oracle_forensics['supplement_best_rank_buckets']}.",
        "",
        family_table(payload),
    ])
    return "\n".join(lines) + "\n"


def oracle_table(rows: list[dict]) -> str:
    lines = ["| mode | avg size | ge5 | ge4 | exact6 | min | avg | return | ROI | misses<5 |"]
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        metrics = row["metrics"]
        lines.append(
            f"| {row['name']} | {row['avg_size']:.2f} | {metrics['ge5']} | {metrics['ge4']} | "
            f"{metrics['exact']} | {metrics['min']} | {metrics['avg']:.3f} | "
            f"{metrics['total_return']} | {metrics['roi']:.3f} | {len(row['miss_periods'])} |"
        )
    return "\n".join(lines)


def format_weight(row: dict) -> str:
    return f"| {row['feature']} | {row['weight']:.4f} |"


def family_table(payload: dict) -> str:
    rates = payload["fullhit_oracle_forensics"]["family_hit_rates"]
    families = payload["meta"]["family_names"]
    lines = ["| family | all hits | all hit rate | top4 hits | top4 hit rate |"]
    lines.append("|---|---:|---:|---:|---:|")
    for family in families:
        row = rates[family]
        lines.append(
            f"| {family} | {row['all_hits']} | {row['all_hit_rate']:.3f} | "
            f"{row['top4_hits']} | {row['top4_hit_rate']:.3f} |"
        )
    return "\n".join(lines)
