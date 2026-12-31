import unittest

import numpy as np

from eval.segment_kl import solve_segments
from exp.table2_kl_aligned import Batch


class AlignedBudgetTest(unittest.TestCase):
    def test_mixed_numbers_of_segments(self):
        # Includes a unanimous utterance and a duplicated text with zero slot mass.
        p = np.array([[.75, .25, 0, 0], [.5, .25, .25, 0], [.25] * 4])
        cost = np.array([[2., 1., 2., 2.], [1., 2., 0., 1.], [4., 3., 2., 1.]])
        utts = [(str(i), (), [], list(range(b-a)), a, b, 0)
                for i, (a, b) in enumerate([(0, 1), (1, 1), (1, 3)])]
        batch = Batch(utts, 3, "en", [], p, cost, cost, cost, np.array([3, 3, 3]))
        for eps in [0., .05, 1.5, 8.]:
            picks, beta, kl = batch.dynamic(eps)
            self.assertEqual(kl[1], 0)
            for i in (0, 2):
                a, b = utts[i][4:6]
                q, expected_beta, expected_kl = solve_segments(p[a:b], cost[a:b], eps)
                self.assertAlmostEqual(beta[i], expected_beta)
                self.assertAlmostEqual(kl[i], expected_kl)
                for j, k in enumerate(picks[a:b]):
                    self.assertEqual(q[j, k], q[j].max())

    def test_zero_budget_gates_before_counting_votes(self):
        # The acoustically excluded fourth system duplicates the first text.
        cost = np.array([[9., 10., 10.5, 12.]])
        p = np.array([[.5, .25, .25, 0.]])
        d = Batch([("id", (), [], [0], 0, 1, 0)], 1, "en",
                  [["word", "other", "base", "Word!"]], p, cost, cost, cost,
                  np.array([2]))
        np.testing.assert_array_equal(d.dynamic(0.)[0], [0])
        np.testing.assert_array_equal(d.admitted(), [[True, True, True, False]])
        gated = d.vote_prior(d.admitted())
        np.testing.assert_allclose(gated, [[1/3, 1/3, 1/3, 0.]])
        np.testing.assert_array_equal(d.pick(gated), [2])
        np.testing.assert_array_equal(d.admitted(0.), [[True, False, True, False]])

    def test_bayes_uses_every_candidate_without_an_acoustic_cutoff(self):
        from exp.table2_bayes import decisions

        reads = np.array([[1., 2., 3., 40.], [1., 2., 3., 40.]])
        costs = np.array([[60., 62., 63., 40.], [60., 61., 63., 40.]])
        p = np.array([[.25] * 4, [.5, 0., .25, .25]])
        batch = Batch([("id", (), [], [0, 1], 0, 2, 0)], 2, "en", [], p,
                      costs, reads, costs - reads, np.array([0, 0]))
        picks = decisions(batch, 2.)
        np.testing.assert_array_equal(picks["bayes"], [3, 3])
        np.testing.assert_array_equal(picks["zero"], [0, 0])
        np.testing.assert_array_equal(picks["zero_bayes_tie"], [3, 0])
