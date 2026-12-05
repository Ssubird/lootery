import numpy as np

from co_data_mingpan.evaluation.calibration_gate import gate_by_calibration
from co_data_mingpan.evaluation.deflated_sharpe import deflated_sharpe_ratio, probability_of_backtest_overfitting


def test_calibration_gate_rejects_absolute_ece_breach() -> None:
    decision = gate_by_calibration(train_ece=0.02, holdout_ece=0.08, ece_threshold=0.05)
    assert not decision.allowed
    assert decision.reason == "holdout_ece_exceeds_absolute_threshold"


def test_calibration_gate_allows_stable_holdout_ece() -> None:
    decision = gate_by_calibration(train_ece=0.02, holdout_ece=0.023, ece_threshold=0.05)
    assert decision.allowed
    assert decision.reason == "calibration_within_gate"


def test_calibration_gate_rejects_zero_brier_skill_despite_low_ece() -> None:
    decision = gate_by_calibration(
        train_ece=0.001,
        holdout_ece=0.001,
        ece_threshold=0.05,
        brier_skill_score=0.0,
    )
    assert not decision.allowed
    assert decision.reason == "brier_skill_not_positive"


def test_deflated_sharpe_penalizes_many_trials() -> None:
    single_trial = deflated_sharpe_ratio(sr_observed=1.2, n_trials=1, skewness=0.0, kurtosis=3.0, n_samples=120)
    many_trials = deflated_sharpe_ratio(sr_observed=1.2, n_trials=240, skewness=0.0, kurtosis=3.0, n_samples=120)
    assert many_trials < single_trial


def test_probability_of_backtest_overfitting_returns_rate() -> None:
    is_returns = np.array(
        [
            [1.0, 0.2],
            [1.1, -0.1],
            [0.9, 0.1],
            [1.0, 0.0],
        ]
    )
    oos_returns = np.array(
        [
            [-1.0, 0.2],
            [-1.2, 0.3],
            [-0.8, 0.1],
            [-1.0, 0.2],
        ]
    )
    assert probability_of_backtest_overfitting(is_returns, oos_returns, n_partitions=2) == 1.0
