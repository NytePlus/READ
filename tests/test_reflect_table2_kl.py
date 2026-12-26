import itertools
import unittest

import numpy as np

from eval.kl_reflect import solve
from eval.segment_kl import solve_segments
from exp.reflect_table2_kl import merge_votes


class SegmentBudgetTests(unittest.TestCase):
    def test_matches_explicit_joint_distribution(self):
        p = np.array([[.25, .75], [.5, .5], [.75, .25]])
        costs = np.array([[1., 2.], [2., 0.], [3., 1.]])
        choices = np.array(list(itertools.product(range(2), repeat=3)))
        idx = (np.arange(3), choices)
        joint = p[idx].prod(1)
        score = costs[idx].sum(1)
        for eps in (0., .2, 1., 10.):
            expected = solve(np.log(joint)[None], score[None], eps)
            got = solve_segments(p, costs, eps)
            np.testing.assert_allclose(got.probabilities[idx].prod(1), expected.probabilities[0])
            self.assertAlmostEqual(got.divergence, expected.divergence[0])
            self.assertLessEqual(got.divergence, eps + 1e-10)

    def test_duplicate_realizations_and_zeros(self):
        s = [4., 3., 1., 1.]
        p = merge_votes(["One!", "one", "two", "too"], s, 0)
        np.testing.assert_allclose(p, [0., .5, .25, .25])
        q, beta, kl = solve_segments([p], [s], 1.)
        np.testing.assert_allclose(q, [[0., 0., .5, .5]])
        self.assertEqual(beta, 0.)
        self.assertAlmostEqual(kl, np.log(2))

    def test_all_equal_and_bad_inputs(self):
        q, _, kl = solve_segments([[1., 3.]], [[5., 5.]], .3)
        self.assertEqual(kl, 0)
        np.testing.assert_allclose(q, [[.25, .75]])
        for p, eps in (([[0, 0]], .2), ([[1, 1]], -1), ([[0, -1]], .1)):
            with self.assertRaises(ValueError):
                solve_segments(p, [[1, 2]], eps)
