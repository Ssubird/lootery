"""Stage86 overlap-anomaly ROI experiment (用户问题④).

Pins the experiment's core math + that it lands NULL (high adjacent-overlap is not a
usable next-period signal — 快乐8 号码层 iid, overlap 是泊松尾巴). Guards against a
future refactor accidentally turning a null result into a fake signal.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "stage86_run", ROOT / "experiments" / "stage86_overlap_anomaly_roi" / "run.py"
)
s86 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(s86)


def test_overlap_counts_shared_numbers() -> None:
    assert s86.overlap([1, 2, 3, 4], [3, 4, 5, 6]) == 2
    assert s86.overlap([1, 2], [3, 4]) == 0


def test_xuan5_roi_uses_fixed_prize_table() -> None:
    # 5 hits in the top-5 ticket → xuan5 jackpot; ROI = prize/2 - 1, strongly positive
    draw = [1, 2, 3, 4, 5] + list(range(10, 25))
    assert s86.xuan5_roi([1, 2, 3, 4, 5], draw) > 0
    # 0 hits → total loss
    assert s86.xuan5_roi([60, 61, 62, 63, 64], draw) == -1.0


def test_permutation_p_in_unit_range() -> None:
    rois = [(-1.0 if i % 2 else 0.5) for i in range(40)]
    p = s86._permutation_p(rois, [0, 2, 4, 6], s86._mean([rois[i] for i in (0, 2, 4, 6)]))
    assert 0.0 <= p <= 1.0


def test_experiment_lands_null_no_bonferroni_signal() -> None:
    """The headline honest result: high-overlap anomaly yields NO usable edge.

    Recomputed from real history — if a future change makes this 'significant',
    the test fails so the claim gets scrutinised (no silent fake signal, G1/G8)."""
    periods = s86.load_periods_chronological()
    results = [s86.run_config(periods, t, p) for t in s86.THETAS for p in s86.PICK_SIZES]
    verdict = s86._verdict(results)
    assert verdict["significant_bonferroni"] == 0
    # And the lift is not positive anywhere — anomaly periods do no better, mostly worse.
    assert all(r["lift_vs_nontrigger"] <= 0.0 for r in results)
