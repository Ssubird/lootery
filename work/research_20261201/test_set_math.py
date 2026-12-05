"""Independent enumeration, derivatives, and lottery-law checks."""
from __future__ import annotations

import itertools
import unittest
from math import comb, log

import numpy as np
import torch

import set_math as sm


def enumerate_law(s, k):
    subsets = np.array(list(itertools.combinations(range(len(s)), k)), dtype=int)
    energy = np.asarray(s)[subsets].sum(axis=1)
    z = np.logaddexp.reduce(energy)
    prob = np.exp(energy - z)
    return subsets, prob, z


class SetMathTest(unittest.TestCase):
    def test_partition_marginals_small_enumeration(self):
        s = np.array([-1.2, 0.7, 2.1, -0.3, 0.4, 1.5])
        sets, p, z = enumerate_law(s, 3)
        marginal = np.zeros(6)
        for subset, mass in zip(sets, p):
            marginal[subset] += mass
        self.assertAlmostEqual(float(sm.numpy_log_partition(s, 3)), z, places=12)
        self.assertAlmostEqual(float(sm.partition(s, 3)), np.exp(z), places=11)
        np.testing.assert_allclose(sm.marginal_probabilities(s, 3), marginal, atol=2e-14)
        t = torch.tensor(s, dtype=torch.float64, requires_grad=True)
        sm.torch_log_partition(t, 3).backward()
        np.testing.assert_allclose(t.grad.numpy(), marginal, atol=2e-14)

    def test_nll_enumeration_and_gradcheck(self):
        t = torch.tensor([[-1.2, 0.7, 2.1, -0.3, 0.4, 1.5],
                          [0.2, 1.7, -0.1, 0.3, -0.4, 0.5]],
                         dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 1, 0]], dtype=torch.float64)
        expected = []
        for s, observed in zip(t.detach().numpy(), y.numpy()):
            expected.append(enumerate_law(s, 3)[2] - (s * observed).sum())
        np.testing.assert_allclose(sm.conditional_set_nll(t, y, 3, "none").detach(), expected, atol=2e-14)
        self.assertTrue(torch.autograd.gradcheck(lambda x: sm.conditional_set_nll(x, y, 3), (t,), atol=1e-5, rtol=1e-4))

    def test_uniform_80_and_hypergeometric(self):
        s = np.zeros((2, 80))
        np.testing.assert_allclose(sm.numpy_log_partition(s), log(comb(80, 20)), atol=1e-12)
        np.testing.assert_allclose(sm.marginal_probabilities(s), 0.25, atol=2e-14)
        for cover in (3, 4, 6, 10):
            pmf = sm.numpy_hit_distribution(s, np.arange(cover))
            exact = np.array([comb(cover, h) * comb(80 - cover, 20 - h) / comb(80, 20)
                              for h in range(cover + 1)])
            np.testing.assert_allclose(pmf, np.broadcast_to(exact, pmf.shape), atol=2e-14)
        t = torch.zeros((2, 80), dtype=torch.float64, requires_grad=True)
        y = torch.zeros_like(t)
        y[:, :20] = 1
        loss = sm.conditional_set_nll(t, y)
        self.assertAlmostEqual(float(loss.detach()), log(comb(80, 20)), places=12)
        loss.backward()
        np.testing.assert_allclose(t.grad, (0.25 - y.numpy()) / 2, atol=3e-14)

    def test_shift_invariance_and_extreme_finite_gradients(self):
        t = torch.linspace(-50, 50, 80, dtype=torch.float64)[None].requires_grad_()
        y = torch.zeros_like(t)
        y[:, -20:] = 1
        base = sm.conditional_set_nll(t, y)
        for shift in (-10000.0, 10000.0):
            torch.testing.assert_close(sm.conditional_set_nll(t + shift, y), base, atol=1e-10, rtol=1e-10)
        base.backward()
        self.assertTrue(torch.isfinite(t.grad).all())
        extreme = torch.linspace(-10000, 10000, 80, dtype=torch.float64)[None].requires_grad_()
        value = sm.conditional_set_nll(extreme, y)
        value.backward()
        self.assertTrue(torch.isfinite(value) and torch.isfinite(extreme.grad).all())

    def test_batched_selection_enumeration(self):
        scores = np.array([[0.1, 1.2, -0.9, 0.6, 0.7, -0.2],
                           [0.4, -0.2, 0.8, 1.6, -0.7, 0.0]])
        selected = np.array([[0, 3, 5], [1, 2, 4]])
        actual = sm.numpy_hit_distribution(scores, selected, 3)
        for row, sel, result in zip(scores, selected, actual):
            subsets, p, _ = enumerate_law(row, 3)
            expected = np.zeros(4)
            for subset, mass in zip(subsets, p):
                expected[len(set(subset) & set(sel))] += mass
            np.testing.assert_allclose(result, expected, atol=2e-14)

    def test_six_number_wheel_correlated_payout(self):
        np.testing.assert_array_equal(sm.payout(5, np.arange(7), 6), [0, 0, 0, 9, 52, 1100, 6000])
        wheel = sm.expected_return(np.zeros(80), np.arange(6), 5)
        single = sm.expected_return(np.zeros(80), np.arange(5), 5)
        self.assertEqual(wheel["cost"], 12)
        self.assertAlmostEqual(float(wheel["expected_payout"]), 6 * float(single["expected_payout"]), places=12)
        # All six tickets hit5 iff all six selected numbers are drawn; the six
        # hit5 events are extremely dependent, not products of marginal events.
        joint = comb(20, 6) / comb(80, 6)
        independent_wrong = (comb(20, 5) / comb(80, 5)) ** 6
        self.assertAlmostEqual(float(wheel["hit_distribution"][6]), joint, places=15)
        self.assertGreater(joint, independent_wrong * 1e10)
        self.assertTrue(wheel["top_score_optimal_by_monotonicity"])

    def test_top_score_exchange_and_select10_limit(self):
        scores = np.array([-1.2, 0.7, 2.1, -0.3, 0.4, 1.5])
        best = np.argsort(-scores)[:3]
        value = float(sm.expected_return(scores, best, 3, 3)["expected_payout"])
        for selected in itertools.combinations(range(6), 3):
            other = float(sm.expected_return(scores, np.array(selected), 3, 3)["expected_payout"])
            self.assertGreaterEqual(value + 1e-12, other)
        ten = sm.expected_return(np.zeros(80), np.arange(10), 10)
        self.assertFalse(ten["top_score_optimal_by_monotonicity"])
        self.assertEqual(ten["ten_top_prize_assumption"], 5_000_000)
        no_float = sm.expected_return(np.zeros(80), np.arange(10), 10, ten_top_prize=0)
        self.assertGreater(float(ten["expected_payout"]), float(no_float["expected_payout"]))

    def test_boundaries_and_invalid_observations(self):
        s = np.array([0.1, -0.2, 0.8])
        np.testing.assert_array_equal(sm.marginal_probabilities(s, 0), np.zeros(3))
        np.testing.assert_array_equal(sm.marginal_probabilities(s, 3), np.ones(3))
        np.testing.assert_array_equal(sm.numpy_hit_distribution(s, np.array([0, 1]), 0), [1, 0, 0])
        np.testing.assert_array_equal(sm.numpy_hit_distribution(s, np.array([0, 1]), 3), [0, 0, 1])
        with self.assertRaises(ValueError):
            sm.numpy_hit_distribution(s, np.array([0, 0]), 2)
        with self.assertRaises(ValueError):
            sm.conditional_set_nll(torch.zeros(3), torch.tensor([1, 0, 0]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
