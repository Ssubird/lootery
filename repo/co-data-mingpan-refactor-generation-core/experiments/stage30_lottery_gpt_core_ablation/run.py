"""Stage30: LotteryGPT core-model ablation planner/runner.

Stage30 returns to the original project intent: use LLM-style modeling as the
central predictor, while treating Stage25-29 as evaluation and safety gates.

Default mode is `plan`: write a reproducible ablation matrix without launching
expensive training. Use `--mode run --max-runs N` to execute the first N missing
ablation jobs. Use `--mode summarize --require-results` to fail if expected
validation reports are not present.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v40_lottery_gpt_core_ablation_20260517"
DEFAULT_CONFIG = "config/keno8.yaml"


@dataclass(frozen=True)
class AblationSpec:
    name: str
    purpose: str
    args: tuple[str, ...]
    expected_dir: Path
    priority: int
    risk: str


@dataclass(frozen=True)
class Args:
    config_path: str
    output_dir: Path
    mode: str
    python_exe: str
    max_runs: int
    require_results: bool
    device: str | None


def ablation_specs(config_path: str, root: Path, device: str | None) -> tuple[AblationSpec, ...]:
    base = root / "reports" / "experiments" / "v40_lottery_gpt_core_ablation_20260517"
    device_args = ("--device", device) if device else ()
    common = (
        "--config", config_path,
        "--context-draws", "7",
        "--validation-fraction", "0.2",
        "--multiplier", "5",
        "--temperature", "0.9",
        "--top-k", "20",
        "--top-p", "1.0",
        *device_args,
    )
    return (
        AblationSpec(
            name="e0_causal_sorted_baseline",
            purpose="Pure LotteryGPT causal baseline; establishes whether the decoder still carries signal.",
            args=(*common, "--epochs", "20", "--profile", "tiny", "--target-order", "sorted"),
            expected_dir=base / "e0_causal_sorted_baseline",
            priority=0,
            risk="low",
        ),
        AblationSpec(
            name="e1_set_random_rope_swiglu",
            purpose="Correct the lottery-as-text bias by randomizing target order and adding set BCE auxiliary loss.",
            args=(
                *common,
                "--epochs", "30",
                "--profile", "tiny",
                "--ffn-type", "dense_modern",
                "--position-encoding", "rope",
                "--target-order", "random",
                "--set-loss-weight", "0.25",
                "--contrastive-loss-weight", "0.05",
            ),
            expected_dir=base / "e1_set_random_rope_swiglu",
            priority=1,
            risk="low",
        ),
        AblationSpec(
            name="e2_source_conditioned_set",
            purpose="Put data/fusion/residual/codex source rankings into the prompt as LLM-style context.",
            args=(
                *common,
                "--epochs", "30",
                "--profile", "tiny",
                "--ffn-type", "dense_modern",
                "--position-encoding", "rope",
                "--target-order", "zone_shuffle",
                "--set-loss-weight", "0.25",
                "--contrastive-loss-weight", "0.05",
                "--use-source-tokens",
                "--source-names", "data_line,fusion_line,residual_attention_line,codex_target20",
                "--source-top-k", "12",
            ),
            expected_dir=base / "e2_source_conditioned_set",
            priority=2,
            risk="medium",
        ),
        AblationSpec(
            name="e3_number_covariate_structural",
            purpose="Move from token-only GPT to number-aware scoring through number covariates and structural features.",
            args=(
                *common,
                "--epochs", "30",
                "--profile", "balanced",
                "--ffn-type", "dense_modern",
                "--position-encoding", "rope",
                "--target-order", "zone_shuffle",
                "--set-loss-weight", "0.30",
                "--contrastive-loss-weight", "0.05",
                "--use-source-tokens",
                "--use-structural-features",
                "--use-structural-tokens",
                "--use-native-data-tokens",
                "--use-number-covariates",
                "--number-feature-weight", "0.7",
                "--source-names", "data_line,fusion_line,residual_attention_line,codex_target20",
                "--source-top-k", "12",
            ),
            expected_dir=base / "e3_number_covariate_structural",
            priority=3,
            risk="medium",
        ),
        AblationSpec(
            name="e4_retrieval_augmented_lotterygpt",
            purpose="LLM-style in-context retrieval: add similar historical regimes as RET token blocks.",
            args=(
                *common,
                "--epochs", "30",
                "--profile", "balanced",
                "--ffn-type", "dense_modern",
                "--position-encoding", "rope",
                "--target-order", "zone_shuffle",
                "--set-loss-weight", "0.30",
                "--contrastive-loss-weight", "0.05",
                "--use-source-tokens",
                "--use-native-data-tokens",
                "--use-number-covariates",
                "--retrieval-count", "3",
                "--retrieval-top-k", "12",
                "--source-top-k", "12",
            ),
            expected_dir=base / "e4_retrieval_augmented_lotterygpt",
            priority=4,
            risk="medium",
        ),
        AblationSpec(
            name="e5_moe_diagnostic_only",
            purpose="MoE as a diagnostic, not a default winner; inspect router entropy and expert load.",
            args=(
                *common,
                "--epochs", "30",
                "--profile", "tiny",
                "--ffn-type", "moe",
                "--moe-num-experts", "4",
                "--moe-top-k", "2",
                "--moe-load-balance-weight", "0.01",
                "--target-order", "random",
                "--set-loss-weight", "0.25",
                "--use-source-tokens",
                "--source-top-k", "12",
            ),
            expected_dir=base / "e5_moe_diagnostic_only",
            priority=5,
            risk="high",
        ),
    )


def command_for(spec: AblationSpec, python_exe: str) -> list[str]:
    return [python_exe, "experiments/stage1_lottery_gpt/run.py", *spec.args, "--output-dir", str(spec.expected_dir)]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validation_path(spec: AblationSpec) -> Path:
    return spec.expected_dir / "stage1_lottery_gpt_validation_report.json"


def prediction_path(spec: AblationSpec) -> Path:
    return spec.expected_dir / "stage1_lottery_gpt_prediction.json"


def spec_status(spec: AblationSpec) -> dict[str, Any]:
    validation = validation_path(spec)
    prediction = prediction_path(spec)
    status: dict[str, Any] = {
        "name": spec.name,
        "purpose": spec.purpose,
        "priority": spec.priority,
        "risk": spec.risk,
        "output_dir": str(spec.expected_dir),
        "validation_report": str(validation),
        "prediction_report": str(prediction),
        "has_validation": validation.exists(),
        "has_prediction": prediction.exists(),
    }
    if validation.exists():
        report = read_json(validation)
        status["validation_summary"] = report.get("summary")
        status["prefix_summary"] = report.get("prefix_summary")
        status["split"] = report.get("split")
    if prediction.exists():
        payload = read_json(prediction)
        status["top20"] = payload.get("top20")
        status["history_best_val_loss"] = payload.get("metadata", {}).get("history_best_val_loss") or payload.get("history", {}).get("best_val_loss")
    return status


def score_status(status: Mapping[str, Any]) -> float | None:
    summary = status.get("validation_summary")
    prefix = status.get("prefix_summary")
    if not isinstance(summary, Mapping):
        return None
    avg = float(summary.get("avg", 0.0))
    ge4 = float(summary.get("ge4", 0.0))
    ge5 = float(summary.get("ge5", 0.0))
    zero = float(summary.get("zero", 0.0))
    prefix5 = 0.0
    if isinstance(prefix, Mapping) and isinstance(prefix.get("5"), Mapping):
        prefix5 = float(prefix["5"].get("ge3", 0.0))
    return round(0.40 * avg + 0.20 * ge4 + 0.10 * ge5 + 0.10 * prefix5 - 0.15 * zero, 6)


def summarize(specs: Sequence[AblationSpec], args: Args) -> dict[str, Any]:
    rows = []
    for spec in specs:
        item = spec_status(spec)
        item["model_selection_score"] = score_status(item)
        item["command"] = command_for(spec, args.python_exe)
        rows.append(item)
    ranked = sorted(
        [row for row in rows if row["model_selection_score"] is not None],
        key=lambda row: (float(row["model_selection_score"]), -int(row["priority"])),
        reverse=True,
    )
    missing = [row["name"] for row in rows if not row["has_validation"]]
    if args.require_results and missing:
        raise FileNotFoundError(f"missing validation reports for Stage30 ablations: {missing}")
    return {
        "stage": "stage30_lottery_gpt_core_ablation",
        "mode": args.mode,
        "config": {
            "config_path": args.config_path,
            "output_dir": str(args.output_dir),
            "python_exe": args.python_exe,
            "device": args.device,
            "max_runs": args.max_runs,
            "require_results": args.require_results,
        },
        "interpretation": {
            "main_point": "Stage25-29 are guardrails; Stage30 returns to LotteryGPT as the central representation model.",
            "promotion_rule": "A LotteryGPT variant should be promoted only if validation lift survives Stage26-style null audit and improves Stage24/25 ticket selection after Stage22/23/24 replay.",
            "do_not_promote_on": "best_val_loss alone, hit5-dominated ROI, or one short-window selector spike.",
        },
        "ablation_status": rows,
        "ranked_completed": ranked,
        "missing_results": missing,
    }


def run_commands(specs: Sequence[AblationSpec], args: Args) -> list[dict[str, Any]]:
    to_run = [spec for spec in specs if not validation_path(spec).exists()]
    if args.max_runs >= 0:
        to_run = to_run[: args.max_runs]
    results = []
    for spec in to_run:
        cmd = command_for(spec, args.python_exe)
        completed = subprocess.run(cmd, cwd=ROOT, check=False)
        results.append({"name": spec.name, "command": cmd, "returncode": completed.returncode})
        if completed.returncode != 0:
            raise RuntimeError(f"Stage30 ablation failed: {spec.name}, returncode={completed.returncode}")
    return results


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage30_lottery_gpt_core_ablation_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "stage30_lottery_gpt_core_ablation_summary.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage30 LotteryGPT Core Ablation", ""]
    lines.append(payload["interpretation"]["main_point"])
    lines.extend(["", "## Ablation status", ""])
    lines.append("| priority | name | has validation | score | risk | purpose |")
    lines.append("|---:|---|---:|---:|---|---|")
    for row in payload["ablation_status"]:
        lines.append(
            f"| {row['priority']} | {row['name']} | {row['has_validation']} | "
            f"{row.get('model_selection_score')} | {row['risk']} | {row['purpose']} |"
        )
    lines.extend(["", "## Commands", ""])
    for row in payload["ablation_status"]:
        lines.append(f"### {row['name']}")
        lines.append("")
        lines.append("```powershell")
        lines.append(" ".join(str(part) for part in row["command"]))
        lines.append("```")
        lines.append("")
    if payload.get("ranked_completed"):
        lines.extend(["## Ranked completed runs", ""])
        for index, row in enumerate(payload["ranked_completed"], start=1):
            lines.append(f"{index}. `{row['name']}` score=`{row['model_selection_score']}`")
    if payload.get("missing_results"):
        lines.extend(["", "## Missing results", ""])
        for name in payload["missing_results"]:
            lines.append(f"- `{name}`")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", choices=("plan", "run", "summarize"), default="plan")
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--max-runs", type=int, default=1)
    parser.add_argument("--require-results", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    ns = parser.parse_args(argv)
    return Args(
        config_path=str(ns.config),
        output_dir=ns.output_dir,
        mode=str(ns.mode),
        python_exe=str(ns.python_exe),
        max_runs=int(ns.max_runs),
        require_results=bool(ns.require_results),
        device=ns.device,
    )


def run(args: Args) -> dict[str, Any]:
    specs = ablation_specs(args.config_path, ROOT, args.device)
    run_results = []
    if args.mode == "run":
        run_results = run_commands(specs, args)
    payload = summarize(specs, args)
    payload["run_results"] = run_results
    write_outputs(payload, args.output_dir)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
