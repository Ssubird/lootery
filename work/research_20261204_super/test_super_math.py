"""Strict unit tests for super_math.py (10 mathematical verification checks)."""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
import torch

from super_math import (
    bocpd_set_filter,
    causal_pairwise_synergy,
    expected_return,
    joint_wheel_321_pick,
    optimize_pick10_ticket,
    plackett_luce_order_nll,
    pos_to_order_tensor,
    torch_log_elem_sym,
    torch_soft_payout_loss,
)


class TestSuperMath(unittest.TestCase):
    def test_01_plackett_luce_uniform_baseline(self):
        # Under zero logits, NLL of ordered k=20 out of N=80 is sum_{m=0}^{19} log(80 - m)
        logits = torch.zeros((4, 80), dtype=torch.float64, requires_grad=True)
        rng = np.random.default_rng(42)
        orders = torch.tensor(np.array([rng.choice(80, 20, replace=False) for _ in range(4)]), dtype=torch.long)
        nll = plackett_luce_order_nll(logits, orders)
        expected = sum(math.log(80 - m) for m in range(20))
        self.assertAlmostEqual(float(nll.detach()), expected, places=10)
        nll.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        # Shift invariance: grad sums to 0 per row
        self.assertTrue(torch.allclose(logits.grad.sum(dim=-1), torch.zeros(4, dtype=torch.float64), atol=1e-10))

    def test_02_plackett_luce_small_exhaustive_normalization(self):
        # For N=5, k=3, sum of exp(-NLL) over all 5*4*3 = 60 ordered permutations must equal 1.0!
        logits = torch.tensor([[0.7, -0.4, 1.2, 0.0, -0.9]], dtype=torch.float64)
        perms = list(itertools.permutations(range(5), 3))
        probs = []
        for p in perms:
            ord_t = torch.tensor([p], dtype=torch.long)
            nll = float(plackett_luce_order_nll(logits, ord_t))
            probs.append(math.exp(-nll))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

    def test_03_plackett_luce_mask_handling(self):
        # Rows with unknown order (pos=10.5) must be cleanly masked out by pos_to_order_tensor
        pos = np.zeros((3, 80))
        pos[0, :20] = np.arange(1, 21)
        pos[1, :20] = 10.5  # unknown order fallback
        pos[2, 60:80] = np.arange(20, 0, -1)
        order_idx, valid = pos_to_order_tensor(pos, 20)
        self.assertEqual(valid.tolist(), [True, False, True])
        self.assertEqual(order_idx[0].tolist(), list(range(20)))
        self.assertEqual(order_idx[2].tolist(), list(range(79, 59, -1)))
        logits = torch.randn(3, 80, dtype=torch.float64, requires_grad=True)
        loss = plackett_luce_order_nll(logits, order_idx, valid)
        loss.backward()
        # Masked row 1 must receive exact zero gradient!
        self.assertTrue(torch.all(logits.grad[1] == 0.0))

    def test_04_torch_log_elem_sym_gradcheck(self):
        x = torch.tensor([[0.3, -0.5, 0.8, 0.1, -0.2, 0.4]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z: torch_log_elem_sym(z, 3).sum(), (x,), eps=1e-6, atol=1e-5))

    def test_05_bocpd_causality_prefix_invariance(self):
        # Prefix invariance: truncating mat at T=70 must produce bit-identical scores for 0..70 as T=100!
        rng = np.random.default_rng(123)
        mat = np.zeros((100, 80))
        for t in range(100):
            mat[t, rng.choice(80, 20, replace=False)] = 1.0
        s100, _ = bocpd_set_filter(mat, hazard=1 / 30, max_run=80)
        s70, _ = bocpd_set_filter(mat[:70], hazard=1 / 30, max_run=80)
        self.assertAlmostEqual(float(np.max(np.abs(s100[:71] - s70))), 0.0, places=13)

    def test_06_bocpd_detects_planted_regime_shift(self):
        # Plant strong hot regime on balls 0..9 for draws 0..60, then abrupt shift to balls 70..79 for draws 60..120
        rng = np.random.default_rng(77)
        mat = np.zeros((120, 80))
        for t in range(60):
            hot = rng.choice(10, 8, replace=False)
            rest = rng.choice(np.arange(10, 80), 12, replace=False)
            mat[t, np.concatenate([hot, rest])] = 1.0
        for t in range(60, 120):
            hot = rng.choice(np.arange(70, 80), 8, replace=False)
            rest = rng.choice(np.arange(0, 70), 12, replace=False)
            mat[t, np.concatenate([hot, rest])] = 1.0
        scores, diag = bocpd_set_filter(mat, hazard=1 / 35, max_run=100, prior_strength=20.0, directions=(1.0, -1.0))
        # By t=115, balls 70..79 must score strictly higher than balls 0..9!
        self.assertGreater(float(scores[115, 70:80].mean()), float(scores[115, 0:10].mean()) + 0.5)
        self.assertGreater(diag["direction_posterior_last"][0], 0.8)

    def test_07_pick10_nonmonotone_zero_hit_advantage(self):
        # When 10 balls are cold (logit = -2.5) and we evaluate stage-realizable EV (cap=50,000),
        # Bottom-10 (~1.46 yuan) strictly beats Top-10 (~1.09 yuan) by +0.37 yuan (+34% EV)!
        logits = np.zeros(80, dtype=np.float64)
        logits[:10] = -2.5
        top10 = np.argsort(-logits)[:10]
        ev_top10 = float(expected_return(logits, top10, 10, k=20, ten_top_prize=50_000.0)["expected_payout"])
        opt_ticket, ev_opt = optimize_pick10_ticket(logits, ten_top_prize=50_000.0)
        self.assertGreater(ev_opt, ev_top10 + 0.30)
        self.assertTrue(set(opt_ticket.tolist()).issubset(set(range(10))))

    def test_08_pick10_high_signal_prefers_top10(self):
        # When 10 balls are strongly hot (logit = +2.5), optimize_pick10_ticket selects top-10 and matches top-10 EV
        logits = np.zeros(80, dtype=np.float64)
        logits[50:60] = 2.5
        top10 = np.sort(np.argsort(-logits)[:10])
        ev_top10 = float(expected_return(logits, top10, 10, k=20, ten_top_prize=50_000.0)["expected_payout"])
        opt_ticket, ev_opt = optimize_pick10_ticket(logits, ten_top_prize=50_000.0)
        self.assertGreaterEqual(ev_opt, ev_top10 - 1e-12)
        self.assertTrue(np.array_equal(opt_ticket, top10))

    def test_09_pairwise_synergy_and_joint_321(self):
        rng = np.random.default_rng(99)
        mat = np.zeros((100, 80))
        for t in range(100):
            mat[t, rng.choice(80, 20, replace=False)] = 1.0
        J = causal_pairwise_synergy(mat, window=80)
        self.assertEqual(J.shape, (80, 80))
        self.assertTrue(np.allclose(J, J.T))
        self.assertTrue(np.all(np.diag(J) == 0.0))
        F, C, R = rng.permutation(80), rng.permutation(80), rng.permutation(80)
        logits = rng.normal(0, 0.3, size=80)
        pick, fb = joint_wheel_321_pick(F, C, R, logits, J)
        self.assertEqual(len(set(pick.tolist())), 6)
        self.assertFalse(fb)

    def test_10_soft_payout_loss_finite_grad(self):
        logits = torch.randn(8, 80, dtype=torch.float64, requires_grad=True)
        y = torch.zeros(8, 80, dtype=torch.float64)
        for i in range(8):
            y[i, i : i + 20] = 1.0
        loss = torch_soft_payout_loss(logits, y)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
