"""Report rendering for Stage138."""

from __future__ import annotations


def build_summary(payload: dict) -> str:
    metrics = payload["latent8"]["metrics"]
    lines = [
        "# Stage138 - Latent8 Forward Rule Analysis",
        "",
        "dim=8 is treated as the useful overfit capacity, not the exact6 memory model.",
        "",
        f"Latent8 metrics: ge5={metrics['ge5']}, ge4={metrics['ge4']}, "
        f"exact6={metrics['exact']}, min={metrics['min']}, avg={metrics['avg']:.3f}.",
        "",
        "## Forward Rule Draft",
        "",
    ]
    lines.extend(f"- {rule}" for rule in payload["forward_rules"])
    lines.extend(["", "## Feature Weights", "", "| feature | weight |", "|---|---:|"])
    lines.extend(format_weight(row) for row in payload["latent8"]["feature_weights"])
    lines.extend(["", "## Source Efficiency", "", source_table(payload["latent8"]["source_efficiency"])])
    lines.extend(["", "## Dimension Profiles", ""])
    lines.extend(format_dimension(row) for row in payload["dimension_profiles"])
    lines.extend(["", "## Forward Proxy Check", "", proxy_text(payload["forward_proxy"])])
    return "\n".join(lines) + "\n"


def format_weight(row: dict) -> str:
    return f"| {row['feature']} | {row['weight']:.6f} |"


def source_table(rows: list[dict]) -> str:
    lines = ["| source | selected | hits | precision |"]
    lines.append("|---|---:|---:|---:|")
    for row in rows:
        lines.append(f"| {row['source']} | {row['selected']} | {row['hits']} | {row['precision']:.3f} |")
    return "\n".join(lines)


def format_dimension(row: dict) -> str:
    return (
        f"dim {row['dimension']}: strength={row['strength']:.4f}; "
        f"positive numbers={row['positive_numbers']}; negative numbers={row['negative_numbers']}; "
        f"hit contribution={row['hit_contribution']:.4f}."
    )


def proxy_text(proxy: dict) -> str:
    metrics = proxy["metrics"]
    return (
        f"observable kNN proxy ge5={metrics['ge5']}, ge4={metrics['ge4']}, "
        f"avg={metrics['avg']:.3f}; this is intentionally much lower than latent8, "
        "so the period vector is a state variable, not a simple fixed feature rule."
    )
