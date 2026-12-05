#!/usr/bin/env python3
"""Initialize artifact registry with existing experiment outputs.

Idempotent: re-running keeps the latest registry state.
Run once after pulling claude_方案 v7.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.registry import (
    Artifact,
    add_shadow_candidate,
    register,
    reject,
)

EXPERIMENTS_DIR = ROOT / "reports" / "experiments"


def _read_summary_metrics(report_path: Path) -> dict:
    """Best-effort: pull a few key numbers from a stage report JSON."""
    if not report_path.exists():
        return {}
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    metrics: dict[str, object] = {}
    # Stage40 portfolio_report shape
    if isinstance(data, dict):
        # Recursively pick a few well-known keys
        for k in ("last120", "last60", "last240", "windows"):
            v = data.get(k)
            if isinstance(v, dict):
                for mk, mv in v.items():
                    if isinstance(mv, (int, float)):
                        metrics[f"{k}_{mk}"] = mv
        for k in (
            "block5_wilson_lb",
            "last120_block5_wilson_lb",
            "last120_hit4plus",
            "last120_roi_no5",
            "last240_hit4plus",
            "abstain_rate",
            "verdict",
        ):
            v = data.get(k)
            if isinstance(v, (int, float, str)):
                metrics[k] = v
    return metrics


def build_artifacts() -> list[tuple[Artifact, bool]]:
    """Return (artifact, promote_flag) tuples for known existing outputs."""
    items: list[tuple[Artifact, bool]] = []

    # Stage40 portfolio (current promoted daily_decision)
    v68 = "v68_stage40_portfolio_optimizer_20260520"
    v68_dir = EXPERIMENTS_DIR / v68
    if v68_dir.exists():
        items.append(
            (
                Artifact(
                    artifact_id=v68,
                    stage="stage40_portfolio_optimizer",
                    channel="daily_decision",
                    promotion_status="promoted",
                    paths={
                        "daily_decision": str(v68_dir / "stage40_daily_decision.json"),
                        "summary": str(v68_dir / "stage40_portfolio_summary.md"),
                        "report": str(v68_dir / "stage40_portfolio_report.json"),
                    },
                    metrics=_read_summary_metrics(v68_dir / "stage40_portfolio_report.json"),
                    target_period="2026128",
                    commit_sha="fcf0d9f",
                    input_artifacts=(
                        "v67_stage39_expanded_ticket_verifier_20260520",
                    ),
                    note="codex v4 output, current promoted",
                ),
                True,
            )
        )

    # Stage39 verifier
    v67 = "v67_stage39_expanded_ticket_verifier_20260520"
    v67_dir = EXPERIMENTS_DIR / v67
    if v67_dir.exists():
        items.append(
            (
                Artifact(
                    artifact_id=v67,
                    stage="stage39_expanded_ticket_verifier",
                    channel="verifier_report",
                    promotion_status="promoted",
                    paths={
                        "report": str(v67_dir / "stage39_report.json"),
                        "verifier_rows": str(v67_dir / "stage39_verifier_rows.json"),
                        "daily_decision": str(v67_dir / "stage39_daily_decision.json"),
                        "summary": str(v67_dir / "stage39_summary.md"),
                    },
                    metrics=_read_summary_metrics(v67_dir / "stage39_report.json"),
                    target_period="2026128",
                    commit_sha="17d3735",
                    note="codex v4, verdict=stage39_did_not_break_ceiling, 2/6 promotion conditions",
                ),
                True,
            )
        )

    # Stage38 pattern mining
    v66 = "v66_pattern_mining_20260520"
    v66_dir = EXPERIMENTS_DIR / v66
    if v66_dir.exists():
        items.append(
            (
                Artifact(
                    artifact_id=v66,
                    stage="stage38_pattern_mining",
                    channel="pattern_mining",
                    promotion_status="promoted",
                    paths={
                        "pair_lift_matrix": str(v66_dir / "pair_lift_matrix.json"),
                        "hub_scores": str(v66_dir / "hub_scores.json"),
                        "triple_lift_top": str(v66_dir / "triple_lift_top5000.json"),
                        "forensic_g1": str(v66_dir / "forensic_g1_report.json"),
                        "report": str(v66_dir / "stage38_pattern_mining_report.json"),
                        "summary": str(v66_dir / "stage38_pattern_mining_summary.md"),
                    },
                    metrics={
                        "g1_hit10_count": 3,
                        "g1_hit10_periods": ["2021179", "2021275", "2021283"],
                        "walk_forward_oos_avg_lift": 0.893,
                        "note": "claude OOS audit: not used as verifier feature",
                    },
                    commit_sha="4ca80dd",
                    note="codex v4 pattern mining; OOS证伪后仅作研究产物",
                ),
                True,
            )
        )

    # Stage36 cadence — console/diagnostics 读 v58 (augmented gpt_data)，registry
    # 提升 v58 与 UI 对齐 (改造计划 A5；旧为 v53，是不同/更早的 run)。
    v58_cadence = "v58_cadence_on_augmented_gpt_data_20260520"
    v58_cadence_dir = EXPERIMENTS_DIR / v58_cadence
    if v58_cadence_dir.exists():
        items.append(
            (
                Artifact(
                    artifact_id=v58_cadence,
                    stage="stage36_rolling_hit4_cadence",
                    channel="cadence_report",
                    promotion_status="promoted",
                    paths={
                        "report": f"reports/experiments/{v58_cadence}/stage36_rolling_hit4_cadence_report.json",
                    },
                    metrics=_read_summary_metrics(
                        v58_cadence_dir / "stage36_rolling_hit4_cadence_report.json"
                    ),
                    note="A5: cadence 卡读 v58，提升 v58 与 UI 对齐 (旧 promoted=v53 不匹配)",
                ),
                True,
            )
        )

    # Stage37 calibration gate
    v60 = "v60_calibration_on_augmented_gpt_data_20260520"
    v60_dir = EXPERIMENTS_DIR / v60
    if v60_dir.exists():
        # find the report file
        report_path = next(v60_dir.glob("*report.json"), None)
        summary_path = next(v60_dir.glob("*summary*.md"), None)
        items.append(
            (
                Artifact(
                    artifact_id=v60,
                    stage="stage37_calibration_conformal_gate",
                    channel="calibration",
                    promotion_status="promoted",
                    paths={
                        "report": str(report_path) if report_path else "",
                        "summary": str(summary_path) if summary_path else "",
                    },
                    metrics=_read_summary_metrics(report_path) if report_path else {},
                    note="abstain gate; pro §13 will upgrade to risk-mode selector",
                ),
                True,
            )
        )

    # Stage33b ceiling investigation (research artifact, not promoted)
    v_stage33b = next(EXPERIMENTS_DIR.glob("*stage33b*"), None)
    if v_stage33b and v_stage33b.is_dir():
        items.append(
            (
                Artifact(
                    artifact_id=v_stage33b.name,
                    stage="stage33b_ceiling_investigation",
                    channel="backbone_diagnostic",
                    promotion_status="promoted",
                    paths={"dir": str(v_stage33b)},
                    metrics={
                        "gpt_data_top5_avg_hits": 1.8125,
                        "gpt_data_top5_ge4_count": 15,
                        "e4_hybrid_top5_avg_hits": 1.2958,
                        "e4_hybrid_top5_ge4_count": 1,
                        "lift_ge4": 15.0,
                    },
                    note="ground truth: gpt_data > e4_hybrid on xuan5 top5 hit4+",
                ),
                True,
            )
        )

    # Stage33c multi-window leaderboard (Phase D, research)
    v_stage33c = next(EXPERIMENTS_DIR.glob("*stage33c*"), None)
    if v_stage33c and v_stage33c.is_dir():
        items.append(
            (
                Artifact(
                    artifact_id=v_stage33c.name,
                    stage="stage33c_xuan5_objective_leaderboard",
                    channel="backbone_leaderboard",
                    promotion_status="research",
                    paths={
                        "report": str(v_stage33c / "stage33c_leaderboard_report.json"),
                        "summary": str(v_stage33c / "stage33c_leaderboard_summary.md"),
                    },
                    metrics={},
                    note="Phase D — only gpt_data backbone tested so far; needs ≥2 backbones for z-score to differentiate",
                ),
                False,
            )
        )

    # Stage40b motif lookahead audit (Phase E, rejected per OOS evidence)
    v_stage40b = next(EXPERIMENTS_DIR.glob("*stage40b_motif*"), None)
    if v_stage40b and v_stage40b.is_dir():
        items.append(
            (
                Artifact(
                    artifact_id=v_stage40b.name,
                    stage="stage40b_motif_lookahead_audit",
                    channel="pattern_mining",
                    promotion_status="rejected",
                    paths={"report": str(v_stage40b / "stage40b_motif_lookahead_report.json")},
                    metrics={"walk_forward_mean_lift": 0.963, "primary_lift": 1.257},
                    note="walk-forward mean lift 0.963 < 1.10 → rejected; training_injection_allowed=False",
                ),
                False,
            )
        )

    # Stage35c bounded residual (Phase F, research)
    v_stage35c = next(EXPERIMENTS_DIR.glob("*stage35c*"), None)
    if v_stage35c and v_stage35c.is_dir():
        items.append(
            (
                Artifact(
                    artifact_id=v_stage35c.name,
                    stage="stage35c_bounded_residual_adapter",
                    channel="residual_adapter",
                    promotion_status="research",
                    paths={"report": str(v_stage35c / "stage35c_bounded_residual_report.json")},
                    metrics={},
                    note="Phase F — logit + ranking dual route epsilon sweep; needs walk-forward lift verification before shadow",
                ),
                False,
            )
        )

    # Stage41 verifier v4 + embargo (Phase G, register as shadow candidate)
    v_stage41 = next(EXPERIMENTS_DIR.glob("*stage41*"), None)
    if v_stage41 and v_stage41.is_dir():
        items.append(
            (
                Artifact(
                    artifact_id=v_stage41.name,
                    stage="stage41_verifier_v4_embargo",
                    channel="verifier_report",
                    promotion_status="shadow",
                    paths={"report": str(v_stage41 / "stage41_verifier_v4_report.json")},
                    metrics={"top1_v3_vs_v4_same_rate": 0.2521, "embargo_periods": 5},
                    note="Phase G — disagrees with v3 on 75% of periods; shadow until ≥20 paper-trade periods (Phase H)",
                ),
                False,
            )
        )

    # === 改造计划 A5: 补登页面读取但 registry 原本缺失的 report channel ===
    # 相对路径(可移植)，由 webapp/services/report_paths.promoted_report 解析(ROOT-join)。
    a5_reports = [
        ("v63_stage27_on_augmented_gpt_data_20260520", "stage27_regime_detector_v2",
         "regime_detector", "stage27_regime_detector_v2_report.json"),
        ("v39_set_ticket_metrics_20260517", "stage29_set_ticket_metrics",
         "set_ticket_metrics", "stage29_set_ticket_metrics_report.json"),
        ("v75_stage43_hit5_coverage_study_20260520", "stage43_hit5_coverage_study",
         "hit5_coverage", "stage43_hit5_coverage_study_report.json"),
        ("v76_stage44_short_term_reversion_roi_20260520", "stage44_short_term_reversion_roi",
         "short_term_reversion", "stage44_per_period.json"),
        ("v89_stage55_betting_anomaly_detection", "stage55_betting_anomaly_detection",
         "betting_anomaly", "stage55_anomaly_report.json"),
    ]
    for art_id, stage, channel, filename in a5_reports:
        if (EXPERIMENTS_DIR / art_id).exists():
            items.append(
                (
                    Artifact(
                        artifact_id=art_id,
                        stage=stage,
                        channel=channel,
                        promotion_status="promoted",
                        paths={"report": f"reports/experiments/{art_id}/{filename}"},
                        note="A5: registry 单一事实源 — webapp 读取此 report 路径",
                    ),
                    True,
                )
            )

    return items


SHADOW_CANDIDATES: list[dict[str, str]] = [
    {
        "candidate_id": "stage41_verifier_v4_embargo_20260520",
        "stage": "stage41_verifier_v4_embargo",
        "first_shadow_period": "2026129",
        "note": "Phase G — claude_方案 v7 shadow protocol; needs 20 paper-trade periods",
    },
    {
        "candidate_id": "stage35c_bounded_residual_adapter_20260520",
        "stage": "stage35c_bounded_residual_adapter",
        "first_shadow_period": "2026129",
        "note": "Phase F — register only after walk-forward lift > baseline",
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be registered without writing.",
    )
    args = parser.parse_args(argv)
    artifacts = build_artifacts()
    print(f"Will register {len(artifacts)} artifacts:")
    for a, promote_flag in artifacts:
        promo = "PROMOTE" if promote_flag else f"register({a.promotion_status})"
        print(f"  [{promo}] {a.channel:>22} <- {a.artifact_id}")
    print(f"\nWill add {len(SHADOW_CANDIDATES)} shadow candidates:")
    for c in SHADOW_CANDIDATES:
        print(f"  [shadow] {c['candidate_id']}")
    if args.dry_run:
        return 0
    for a, promote_flag in artifacts:
        register(a, promote=promote_flag)
        if a.promotion_status == "rejected":
            # Re-apply rejection for note clarity
            reject(a.artifact_id, reason=a.note)
    for c in SHADOW_CANDIDATES:
        add_shadow_candidate(
            candidate_id=c["candidate_id"],
            stage=c["stage"],
            first_shadow_period=c["first_shadow_period"],
            note=c.get("note", ""),
        )
    print(f"\nRegistry written to: reports/experiments/registry.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
