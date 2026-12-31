import unittest

import numpy as np

from exp.asr_four_score import rnnt_forward
from exp.asr_gate import decision, summary


class AsrGateTest(unittest.TestCase):
    def test_direction_and_product(self):
        scores = np.log([[0.9, 0.1], [0.7, 0.3], [0.8, 0.2], [0.6, 0.4]])
        costs = -np.log([0.1, 0.9])
        d, a, b = decision(scores, costs)
        p = np.prod(np.exp(scores), axis=0) ** 0.25
        p /= p.sum()
        q = np.exp(-costs)
        self.assertAlmostEqual(d, sum(p * np.log(p / q)))
        self.assertGreater(abs(d - sum(q * np.log(q / p))), 0.01)
        self.assertEqual((a, b), (0, 1))
        self.assertEqual(decision(scores, costs * 5)[1], 0)
        data = np.array([[d, 1, 0, 5, 1]]).T
        self.assertEqual(summary(data, d)["off"], 0)
        self.assertEqual(summary(data, d - 0.01)["gated"], 1)
        self.assertAlmostEqual(decision(scores + np.arange(4)[:, None], costs)[0], d)
        self.assertEqual(decision(np.zeros((4, 1)), [40]), (0.0, 0, 0))
        with self.assertRaises(ValueError):
            decision(scores[:3], costs)

    def test_rnnt_sum(self):
        blank = np.log([[0.4, 0.7], [0.8, 0.9]])
        label = np.log([[0.6], [0.2]])
        self.assertAlmostEqual(
            np.exp(rnnt_forward(blank, label)), 0.6 * 0.7 * 0.9 + 0.4 * 0.2 * 0.9
        )

    def test_temperatures_only_use_dev_and_include_ties(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from exp.asr_gate import SYSTEMS, temperatures
        import hashlib

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            line = '{"errors":[0,0,1]}\n'
            (out / "dev.jsonl").write_text(line)
            key = hashlib.sha256(line.encode()).hexdigest()
            mapping = {
                m: {key: [0.0, 10.0, 5.0] if i < 2 else [0.0, 1.0, 10.0]}
                for i, m in enumerate(SYSTEMS)
            }
            with patch("exp.asr_gate.load_scores", return_value=mapping):
                result = temperatures(out, ["dev"])
            self.assertLess(result[0], 1.0)
            self.assertGreater(result[-1], 100.0)
