import unittest

import torch

from eval.scoring import REFLECTScore
from model.audio import Audio
from model.probability.qwen import TextTokenScore


class FakeREAD:
    def frame_scores(self, audio, *, text, align=False):
        attention = torch.tensor([
            [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]
        ])
        return torch.ones(4), attention, ["AB", " CD"]


class FakePrior:
    def token_scores(self, text, *, context=""):
        return [TextTokenScore(0, 2, -2.0), TextTokenScore(2, 5, -3.0)]


class REFLECTTests(unittest.TestCase):
    def test_alignment_preserves_language_nll(self):
        scorer = REFLECTScore(FakeREAD(), FakePrior(), lambda_=2.0)
        audio = Audio(torch.zeros(160), 16000)
        acoustic, language, _, pieces = scorer.components(
            audio, text="AB CD", context="previous speech"
        )
        self.assertEqual("".join(pieces), "AB CD")
        torch.testing.assert_close(acoustic.sum(), torch.tensor(4.0))
        torch.testing.assert_close(language.sum(), torch.tensor(5.0))
        torch.testing.assert_close(
            scorer.score(audio, text="AB CD", context="previous speech"),
            torch.tensor(14.0),
        )

    def test_lambda_must_be_nonnegative(self):
        with self.assertRaises(ValueError):
            REFLECTScore(FakeREAD(), FakePrior(), lambda_=-1)


if __name__ == "__main__":
    unittest.main()
