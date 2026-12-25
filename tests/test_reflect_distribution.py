import math
import unittest

import numpy as np

from exp.reflect_distribution import compare, merge, mutual_information, normalize


class DistributionTests(unittest.TestCase):
    def test_independence_and_deterministic_channel(self):
        a = (["x", "z"], np.log([.3, .7]))
        self.assertAlmostEqual(mutual_information([a, a]), 0)
        self.assertAlmostEqual(mutual_information([(["x"], [0]), (["z"], [0])]),
                               math.log(2))

    def test_product_and_underflow(self):
        p = normalize(np.log([.1, .9]) + np.log([.6, .4]) - 5000)
        np.testing.assert_allclose(np.exp(p), [1/7, 6/7])
        self.assertAlmostEqual(compare(p, p)["js"], 0)
        self.assertAlmostEqual(merge(p, [[0, 1]])[0], 0)

    def test_gate_has_zero_support(self):
        p = np.log([.5, .5])
        q = np.array([0., -np.inf])
        metrics = compare(p, q)
        self.assertTrue(math.isinf(metrics["kl_asr_ref"]))
        self.assertAlmostEqual(metrics["kl_ref_asr"], math.log(2))
        self.assertAlmostEqual(metrics["tv"], .5)
        self.assertAlmostEqual(metrics["js"], compare(q, p)["js"])

    def test_rank_mixture(self):
        from exp.reflect_distribution import rank_information
        a, b = np.array([0., -np.inf]), np.array([-np.inf, 0.])
        self.assertAlmostEqual(rank_information([(a, a), (b, b)])["mi"], math.log(2))
        self.assertAlmostEqual(rank_information([(a, a), (a, b)])["mi"], 0)

    def test_two_window_product(self):
        from unittest.mock import patch
        import torch
        from exp.reflect_whisper_probs import two_windows

        def logp(step, features, strings):
            return [math.log(.5 if s else .1) for s in strings]

        with patch("exp.reflect_whisper_probs.score", side_effect=logp):
            out = two_windows(None, torch.zeros(2, 1, 1), ["one two"])
        self.assertAlmostEqual(math.exp(out[0]), .1*.5 + .5*.5 + .5*.1)

    def test_prompt_and_eot(self):
        from types import SimpleNamespace
        import torch
        from exp.reflect_whisper_probs import score

        def logits(x, features):
            return torch.zeros(*x.shape, 4)

        step = SimpleNamespace(model=SimpleNamespace(logits=logits), prompt=(0, 1),
                               tokenizer=SimpleNamespace(encode=lambda s: [2] * len(s.split())),
                               eos_id=3)
        got = score(step, torch.zeros(3, 1, 1), ["one two", "one", ""])
        np.testing.assert_allclose(got, -math.log(4)*np.array([3, 2, 1]), rtol=1e-6)
