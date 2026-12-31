import unittest

import numpy as np

from eval.segment_kl import Gate, distinct


class GateTests(unittest.TestCase):
    def test_multiplicity_invariance(self):
        scores = {"a": [2], "b": [1]}
        expected = [(1, "B", 1), (2, "A", 2)]
        for k in range(1, 5):
            pairs = [(3, "a")] * k + [(1, "B"), (2, "A")]
            self.assertEqual(distinct(pairs, ["a"] * k + ["b", "a"], scores), expected)

    def test_sum_and_budget(self):
        g = Gate([[0., 1., np.inf]] * 3, [[3., 0., 0.]] * 3, [0, 0, 1], 3)
        p = np.exp([0., -1.])
        q = np.exp([-3., -1.])
        p /= p.sum()
        q /= q.sum()
        kl = q @ np.log(q/p)
        np.testing.assert_allclose(g.shift, [2*kl, kl, 0])
        eps = 1.5 * kl
        np.testing.assert_equal(g.scales(eps, False), [0, 1, 1])
        t = g.scales(eps, True)
        self.assertTrue(0 < t[0] < 1)
        np.testing.assert_allclose(g.divergence(t), [eps, kl, 0])
        np.testing.assert_equal(g.pick(g.scales(0, True)), [0, 0, 0])
        np.testing.assert_equal(g.pick(g.scales(1e3, True)), [1, 1, 1])

    def test_stability_and_validation(self):
        g = Gate([[0, 2000]], [[4000, 0]], [0], 1)
        self.assertAlmostEqual(g.shift[0], 2000)
        self.assertAlmostEqual(g.divergence(g.scales(.5, True))[0], .5, places=6)
        with self.assertRaises(ValueError):
            g.scales(-1, False)
