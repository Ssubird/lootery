import numpy as np

from co_data_mingpan.models.offline_policy_grpo import blend_probabilities, optimize_source_weights, ranking_hits


def test_offline_grpo_learns_better_source_weight():
    labels = np.zeros((8, 80), dtype=np.float64)
    labels[:, :20] = 1.0
    good = np.tile(np.linspace(1.0, 0.01, 80), (8, 1))
    bad = np.tile(np.linspace(0.01, 1.0, 80), (8, 1))
    probs = np.stack([good, bad])

    result = optimize_source_weights(["good", "bad"], probs, labels)
    blended = blend_probabilities(probs, [result.weights["good"], result.weights["bad"]])

    assert result.weights["good"] > result.weights["bad"]
    assert ranking_hits(blended, labels, 12).mean() == 12.0
