"""Report rendering for Stage137 latent-space overfit."""

from __future__ import annotations


def build_summary(payload: dict) -> str:
    lines = [
        "# Stage137 - Latent Space GE5 Overfit",
        "",
        payload["meta"]["rule"],
        "",
        "## Capacity Sweep",
        "",
        capacity_table(payload["models"]),
        "",
        "## Key Verdict",
        "",
        verdict(payload),
        "",
        "## Best Exact Model Feature Weights",
        "",
        "| feature | weight |",
        "|---|---:|",
    ]
    lines.extend(format_weight(row) for row in payload["best_exact_model"]["feature_weights"])
    lines.extend(["", "## Best Exact Model Diagnostics", "", diagnostics(payload["best_exact_model"])])
    return "\n".join(lines) + "\n"


def capacity_table(models: list[dict]) -> str:
    lines = ["| dim | ge5 | ge4 | exact6 | min | avg | return | ROI |"]
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in models:
        metrics = row["metrics"]
        lines.append(
            f"| {row['dim']} | {metrics['ge5']} | {metrics['ge4']} | {metrics['exact']} | "
            f"{metrics['min']} | {metrics['avg']:.3f} | {metrics['total_return']} | {metrics['roi']:.3f} |"
        )
    return "\n".join(lines)


def verdict(payload: dict) -> str:
    half = payload["smallest_ge5_half"]
    all_ge5 = payload["smallest_ge5_all"]
    exact = payload["best_exact_model"]
    return (
        f"dim={half['dim']} already reaches ge5={half['metrics']['ge5']}; "
        f"dim={all_ge5['dim']} reaches ge5={all_ge5['metrics']['ge5']}/"
        f"{all_ge5['metrics']['n_periods']}; "
        f"dim={exact['dim']} reaches exact6={exact['metrics']['exact']}."
    )


def format_weight(row: dict) -> str:
    return f"| {row['feature']} | {row['weight']:.6f} |"


def diagnostics(model: dict) -> str:
    diag = model["diagnostics"]
    return (
        f"selected source counts: {diag['selected_family_counts']}\n\n"
        f"selected hit source counts: {diag['selected_hit_family_counts']}"
    )
