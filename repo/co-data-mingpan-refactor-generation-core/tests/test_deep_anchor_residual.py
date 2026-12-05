import numpy as np
import torch

from co_data_mingpan.experiments.deep_anchor_residual import (
    DeepOffsetNet,
    CandidateBatch,
    gated_choices,
    paired_randomization,
)


def test_deep_offset_network_emits_one_logit_per_candidate() -> None:
    model = DeepOffsetNet(12)
    output = model(torch.zeros((7, 12)))
    assert output.shape == (7,)


def test_paired_randomization_reports_win_tie_loss() -> None:
    rows = [
        {"representative_hits": {"candidate": 2, "baseline": 1}},
        {"representative_hits": {"candidate": 1, "baseline": 1}},
        {"representative_hits": {"candidate": 0, "baseline": 1}},
    ]
    result = paired_randomization(rows, "candidate", "baseline", simulations=100)
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 1)
    assert result["mean_hit_delta"] == 0.0


def test_gate_keeps_center_until_neighbor_advantage_clears_threshold() -> None:
    batch = CandidateBatch(
        features=np.zeros((3, 1), dtype=np.float32),
        labels=np.zeros(3, dtype=np.float32),
        groups=(("p", 20, 19), ("p", 20, 20), ("p", 20, 21)),
    )
    choices = gated_choices([0.56, 0.50, 0.54], batch, (20,))
    assert choices["gate_0.02"] == (19,)
    assert choices["gate_0.10"] == (20,)
