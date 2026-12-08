"""Tests for the Volitional Index and the tripartite loop.

Run from the repository root:

    PYTHONPATH=src/python python -m unittest discover -s tests -v

The first tests check the paper formalism directly (Kowalski 2026,
SSRN 7248922); the last one checks the behaviour the trader example
claims: the volitional agent trades fewer times than the naive agent
on the same synthetic series.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for examples.paper_trader

from triarche.volitional import (  # noqa: E402
    Coefficients,
    Evidence,
    VolitionalDecider,
    decide,
    softmax,
    volitional_coordinates,
)


class TestVolitionalIndex(unittest.TestCase):
    def test_reconstruction_identity(self):
        # pi_A = (C-V)/2, pi_B = (C+V)/2, pi_S = 1-C (paper section 2.2).
        for pi_A, pi_S, pi_B in [(0.5, 0.2, 0.3), (0.1, 0.7, 0.2), (1 / 3, 1 / 3, 1 / 3)]:
            V, C = volitional_coordinates(pi_A, pi_S, pi_B)
            self.assertAlmostEqual((C - V) / 2, pi_A)
            self.assertAlmostEqual((C + V) / 2, pi_B)
            self.assertAlmostEqual(1 - C, pi_S)
            self.assertLessEqual(abs(V), C + 1e-12)
            self.assertLessEqual(C, 1.0 + 1e-12)

    def test_softmax_sums_to_one(self):
        pi_A, pi_S, pi_B = softmax(1.0, 0.0, -1.0)
        self.assertAlmostEqual(pi_A + pi_S + pi_B, 1.0)

    def test_uniform_distribution_suspends(self):
        # At (1/3, 1/3, 1/3): V = 0, C = 2/3, and epsilon > 0 selects S.
        V, C = volitional_coordinates(1 / 3, 1 / 3, 1 / 3)
        self.assertEqual(decide(V, C, theta=0.55, epsilon=0.15), "S")

    def test_suspension_with_lowest_stop_weight(self):
        # Proposition 1: S can be selected even when QS is the lowest
        # score — the rule is not argmax. Equal QA and QB with QS below
        # both gives V = 0, hence S by the neutral band.
        decider = VolitionalDecider(Coefficients(theta=0.55, epsilon=0.15))
        ev = Evidence(HA=0.5, HB=0.5, PA_conf=0.5, PB_conf=0.5, E=0.0,
                      UA=0.8, UB=0.8, RA=0.0, RB=0.0, Psi=0.0)
        state = decider.step(ev)
        self.assertEqual(state.decision, "S")

    def test_decision_boundaries(self):
        # High commitment + strong negative orientation -> A.
        self.assertEqual(decide(-0.5, 0.9, 0.55, 0.15), "A")
        # High commitment + strong positive orientation -> B.
        self.assertEqual(decide(0.5, 0.9, 0.55, 0.15), "B")
        # Low commitment -> S regardless of orientation.
        self.assertEqual(decide(-0.5, 0.4, 0.55, 0.15), "S")
        # Neutral band -> S regardless of commitment.
        self.assertEqual(decide(0.1, 0.9, 0.55, 0.15), "S")

    def test_no_direct_switch_without_large_orientation_change(self):
        # Proposition 2: a direct A->B switch needs |dV| > 2*epsilon.
        # Consecutive decisions that flip A->B with a small V change
        # must pass through S — checked here on the rule itself.
        eps = 0.15
        theta = 0.55
        # V moves from -0.2 (A) to +0.2 (B): change 0.4 > 2*eps is
        # required for a direct flip; with a 0.2 step the middle
        # sample must be S.
        self.assertEqual(decide(-0.2, 0.9, theta, eps), "A")
        self.assertEqual(decide(0.0, 0.9, theta, eps), "S")
        self.assertEqual(decide(0.2, 0.9, theta, eps), "B")

    def test_damping_flattens_toward_uniform(self):
        # As delta -> 0, the distribution tends to (1/3, 1/3, 1/3).
        pi_A, pi_S, pi_B = softmax(0.001 * 2.0, 0.001 * 0.0, 0.001 * -2.0)
        for p in (pi_A, pi_S, pi_B):
            self.assertAlmostEqual(p, 1 / 3, places=2)


class TestTraderStability(unittest.TestCase):
    def test_volitional_trades_less_than_naive(self):
        import numpy as np

        from examples.paper_trader import make_prices, run_naive, run_volitional, signals

        for seed in range(5):
            prices = make_prices(seed=seed)
            z, m10, sigma = signals(prices)
            naive = run_naive(z, prices)
            vol = run_volitional(z, m10, sigma, prices)
            self.assertLess(
                vol["trades"], naive["trades"],
                f"seed {seed}: volitional traded {vol['trades']} vs naive {naive['trades']}",
            )
            self.assertLessEqual(vol["whipsaws"], naive["whipsaws"])


if __name__ == "__main__":
    unittest.main()
