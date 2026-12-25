import unittest

import numpy as np

from eval.kl_reflect import solve


class KLReflectTests(unittest.TestCase):
    def test_zero_budget_returns_normalized_asr(self):
        s = solve(np.log([[.2, .3]]), [[0., 2.]], 0)
        np.testing.assert_allclose(s.probabilities, [[.4, .6]])
        self.assertTrue(np.isposinf(s.beta[0]))
        self.assertEqual(s.divergence[0], 0)

    def test_mixed_active_and_saturated_with_ties(self):
        p = np.array([[.1, .9], [.8, .2], [.3, .7]])
        scores = [[0, 1], [0, 1], [1, 1]]
        s = solve(np.log(p), scores, .5)
        self.assertGreater(s.beta[0], 0)
        np.testing.assert_array_equal(s.beta[1:], [0, 0])
        np.testing.assert_allclose(s.probabilities[1:], [[1, 0], [.3, .7]])
        np.testing.assert_allclose(s.divergence, [.5, -np.log(.8), 0], atol=1e-12)
        t = solve(np.log([[.15, .6, .25]]), [[0, 0, 5]], 1)
        np.testing.assert_allclose(t.probabilities, [[.2, .8, 0]])

    def test_known_temperature_and_shift_invariance(self):
        p = np.array([[.05, .25, .7]])
        scores = np.array([[1., 2., 4.]])
        q = p * np.exp(-scores / 3)
        q /= q.sum()
        budget = float((q * np.log(q / p)).sum())
        s = solve(np.log(p) - 2000, 2 * scores + 800, budget)
        np.testing.assert_allclose(s.probabilities, q)
        self.assertAlmostEqual(s.beta[0], 6.)

    def test_only_candidate_and_large_gaps(self):
        s = solve([[-700]], [[1]], .2)
        self.assertEqual(s.beta[0], 0.)
        self.assertEqual(s.probabilities[0, 0], 1.)
        s = solve([[-1000., 0]], [[0., 4000.]], .1)
        self.assertAlmostEqual(s.divergence[0], .1)
        self.assertAlmostEqual(s.probabilities.sum(), 1.)

    def test_random_feasibility_and_objective(self):
        rng = np.random.default_rng(1234)
        logp = rng.normal(size=(300, 5)) * 4
        cost = rng.normal(size=logp.shape) * 50
        objective = np.inf
        for eps in (0., .001, .3, 1., 10., 100.):
            s = solve(logp, cost, eps)
            np.testing.assert_allclose(s.probabilities.sum(axis=1), 1.)
            new = (s.probabilities * cost).sum(axis=1)
            self.assertTrue(np.all(new <= objective + 1e-9))
            objective = new
            self.assertTrue(np.all(s.divergence <= eps + 1e-10))
            active = (s.beta > 0) & np.isfinite(s.beta)
            np.testing.assert_allclose(s.divergence[active], eps, atol=1e-10)

    def test_invalid_inputs(self):
        for args in (([[0]], [[1]], -1), ([[0]], [[1]], np.nan),
                     ([0], [1], 1), ([[0]], [[1, 2]], 1), ([[np.inf]], [[1]], 1)):
            with self.assertRaises(ValueError):
                solve(*args)


class ExperimentTests(unittest.TestCase):
    def test_evaluate_with_different_candidate_counts(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from exp.reflect_kl import evaluate

        policy = dict(dev="LS-dev-clean", lm_weight=2., budget=.1, fixed_beta=1.)
        items = [
            dict(id="1-a", texts=["a", "b"], logp=[-1., -3.],
                 read=[10., 11.], lm=[10., 2.], edits=[0, 1], ref_len=1),
            dict(id="2-b", texts=["a"], logp=[-5.], read=[50.], lm=[5.],
                 edits=[1], ref_len=2),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "details.jsonl"
            stats = evaluate(items, policy, path)
            a, b = map(json.loads, path.read_text().splitlines())
        self.assertAlmostEqual(a["kl"], .1)
        self.assertEqual(a["choices"]["reflect"], 1)
        self.assertEqual(a["choices"]["gated"], 0)
        self.assertEqual(a["choices"]["dynamic"], 0)
        self.assertEqual(b["beta"], 0)
        self.assertEqual(stats["diagnostics"]["active"], 1)
        self.assertAlmostEqual(stats["metrics"]["dynamic"]["wer"], 100 / 3)

    def test_public_api(self):
        from eval.scoring import REFLECTScore
        scorer = REFLECTScore(lambda_=2.)
        p = [[-1., -3.]]
        result = scorer.kl_posterior([[0, 3]], [[2, 0]], p, budget=.5)
        expected = solve(p, [[4, 3]], .5)
        np.testing.assert_allclose(result.probabilities, expected.probabilities)
        with self.assertRaises(ValueError):
            scorer.kl_posterior([[1, 2]], [[1]], p, budget=.1)
