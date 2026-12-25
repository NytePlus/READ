import unittest

import numpy as np

from eval.scoring import REFLECTScore
from exp.reflect_mi import choose


class MutualInformationTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(
            read=np.array([[10., 9., 11., 0.]]),
            ctx=np.array([[20., 15., 0., 0.]]),
            prior=np.array([[20., 30., 0., 0.]]),
            lengths=np.ones((1, 4)),
            valid=np.array([[True, True, True, False]]),
        )

    def test_equal_weights_recover_gated_bayesian(self):
        scorer = REFLECTScore(lambda_=2.)
        for ratio in (1., .85):
            expected = scorer.select([10., 9., 11.], [20., 15., 0.],
                                     mode="gated-bayesian", gamma=1 - ratio)
            self.assertEqual(choose(self.data, ratio, 1, 2, 2, 0).item(), expected)

    def test_sign_and_clipping(self):
        self.assertEqual(choose(self.data, 1, 0, 1, 0, 0).item(), 0)
        self.assertEqual(choose(self.data, 1, 0, 0, 1, 0).item(), 1)
        self.assertEqual(choose(self.data, 1, 1, 2, 2, 0, 8).item(), 0)

    def test_empty_history_tie_and_coverage(self):
        self.data["ctx"] = self.data["prior"].copy()
        self.assertEqual(choose(self.data, 1, 0, 0, 1, 0).item(), 0)
        with self.assertRaises(ValueError):
            choose(self.data, 1.01, 1, 1, 1, 0)
