"""Report rendering for Stage139."""

from __future__ import annotations


def build_summary(payload: dict) -> str:
    lines = [
        "# Stage139 - Latent16/32 Rule Forensics",
        "",
        "16 dimensions are treated as the ge5-all capacity; 32 dimensions are treated as exact6 memory capacity.",
        "",
        "## Capacity",
        "",
        model_table(payload["models"]),
        "",
        "## Forward Rule Cards",
        "",
    ]
    lines.extend(f"- {rule}" for rule in payload["forward_rules"])
    lines.extend(["", "## Source Mix", "", source_mix(payload["models"])])
    lines.extend(["", "## Shared Feature Signals", "", feature_table(payload["feature_consensus"])])
    lines.extend(["", "## Dimension Axes", ""])
    for model in payload["models"]:
        lines.extend([f"### dim={model['dim']}", ""])
        lines.extend(format_axis(axis) for axis in model["dimension_profiles"][:6])
        lines.append("")
    lines.extend(["## Interpretable Proxy", "", proxy_text(payload["models"])])
    return "\n".join(lines).rstrip() + "\n"


def model_table(models: list[dict]) -> str:
    lines = ["| dim | ge5 | ge4 | exact6 | min | avg | return | ROI |"]
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in models:
        metrics = model["metrics"]
        lines.append(
            f"| {model['dim']} | {metrics['ge5']} | {metrics['ge4']} | {metrics['exact']} | "
            f"{metrics['min']} | {metrics['avg']:.3f} | {metrics['total_return']} | {metrics['roi']:.3f} |"
        )
    return "\n".join(lines)


def source_mix(models: list[dict]) -> str:
    lines = ["| dim | source | selected | hit share | precision |"]
    lines.append("|---:|---|---:|---:|---:|")
    for model in models:
        for row in model["source_efficiency"]:
            lines.append(
                f"| {model['dim']} | {row['source']} | {row['selected']} | "
                f"{row['hit_share']:.3f} | {row['precision']:.3f} |"
            )
    return "\n".join(lines)


def feature_table(rows: list[dict]) -> str:
    lines = ["| feature | dim16 | dim32 | direction |"]
    lines.append("|---|---:|---:|---|")
    for row in rows:
        lines.append(f"| {row['feature']} | {row['dim16']:.6f} | {row['dim32']:.6f} | {row['direction']} |")
    return "\n".join(lines)


def format_axis(axis: dict) -> str:
    return (
        f"- axis {axis['dimension']}: strength={axis['strength']:.3f}, "
        f"positive={axis['positive_numbers']}, negative={axis['negative_numbers']}, "
        f"tails+={axis['positive_tails']}, tails-={axis['negative_tails']}"
    )


def proxy_text(models: list[dict]) -> str:
    lines = []
    for model in models:
        proxy = model["tree_proxy"]
        lines.append(
            f"dim={model['dim']} tree proxy: precision={proxy['precision']:.3f}, "
            f"recall={proxy['recall']:.3f}; fixed observable rules explain only a slice."
        )
    return "\n".join(lines)
