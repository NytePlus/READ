import unittest
from unittest.mock import Mock

import torch

from eval.scoring import REFLECTScore
from model.audio import Audio
from model.probability.models import TextPrior
from model.probability.qwen import Qwen2BaseTextPrior, Qwen3BaseTextPrior, TextTokenScore


class TextPriorNormalizationTests(unittest.TestCase):
    def test_cached_nll_needs_no_model(self):
        for prior in (TextPrior, Qwen2BaseTextPrior, Qwen3BaseTextPrior):
            with self.subTest(prior=prior):
                self.assertEqual(prior.normalize_nll(12., 4, 0.), 12.)
                self.assertEqual(prior.normalize_nll(12., 4, 0.5), 6.)
                self.assertEqual(prior.normalize_nll(12., 4, 1.), 3.)
                self.assertEqual(prior.normalize_nll(12., 0, 1.), 12.)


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

    def test_missing_alignment(self):
        audio_given_text = Mock()
        audio_given_text.frame_scores.return_value = torch.ones(2), None, []
        with self.assertRaisesRegex(RuntimeError, "alignment"):
            REFLECTScore(audio_given_text=audio_given_text).acoustic_frames(
                Audio(torch.zeros(2), 16000), text="a"
            )

    def test_cached_selection_modes(self):
        # Index 2 wins unrestricted fusion but fails the acoustic gate.
        reads = [10., 8., 11.]
        language = [5., 6., 0.]
        scorer = REFLECTScore()
        self.assertEqual(scorer.select(reads, language), 2)
        self.assertEqual(scorer.select(reads, language, mode="gated"), 0)
        self.assertEqual(scorer.select(reads, language, mode="gated-bayesian"), 1)
        self.assertEqual(REFLECTScore(lambda_=0).select(reads, language), 1)

    def test_gate_preserves_order_base_and_exact_boundary(self):
        # Threshold is 8, so only the base can survive above 8.
        reads = [8., 8.01, 10., 7.]
        self.assertEqual(REFLECTScore.gate(reads, 2, gamma=0.2, tau=0.), [0, 2, 3])
        self.assertEqual(REFLECTScore.gate(reads, 2, gamma=0.2, tau=0.25), [0, 1, 2, 3])

    def test_gate_rejects_invalid_base(self):
        for reads, base in [([], 0), ([1.], -1), ([1.], 1)]:
            with self.assertRaises(ValueError):
                REFLECTScore.gate(reads, base, gamma=0., tau=0.)

    def test_gated_ties_between_nonbase_candidates_keep_input_order(self):
        for mode in ("gated", "gated-bayesian"):
            winner = REFLECTScore().select([1., 1., 2.], [0., 0., 3.], mode=mode, base_idx=2)
            self.assertEqual(winner, 0)

    def test_gate_boundary_length_scaling_and_base_ties(self):
        scorer = REFLECTScore()
        gate = dict(mode="gated", gamma=0.2, tau=0.25, base_idx=1)
        self.assertEqual(scorer.select([10, 10], [3, 3], **gate), 1)
        self.assertEqual(scorer.select([10, 10], [4, 3], lengths=[2, 1], alpha=1, **gate), 0)
        self.assertEqual(scorer.select([10.01, 10], [0, 3], **gate), 1)
        # The discount applies only to admission. Raw costs are 10 vs 11.
        gate["mode"] = "gated-bayesian"
        self.assertEqual(scorer.select([10, 10], [0, 1], **gate), 0)

    def test_segment_scopes_and_empty_text(self):
        prior = Mock()
        prior.log_probs.return_value = torch.tensor([-1., -2., -3.])
        scorer = REFLECTScore(text_prior=prior)
        scores = scorer.segment_nll("a b c", context="prev", start=1, end=2)
        prior.log_probs.assert_called_once_with("a b c", context="prev", include_eos=False)
        self.assertEqual(scores, {
            "nll_full": 6., "len_full": 3, "nll_from_seg": 5., "len_from_seg": 2,
            "nll_seg": 2., "len_seg": 1,
        })
        empty = scorer.segment_nll("", context="", start=0, end=0)
        self.assertEqual((empty["nll_seg"], empty["len_seg"]), (0., 1))
        prior.log_probs.assert_called_once()

    def test_invalid_candidates(self):
        scorer = REFLECTScore()
        with self.assertRaises(ValueError):
            scorer.select([1], [])
        with self.assertRaises(ValueError):
            scorer.select([1], [2], alpha=1)
        with self.assertRaises(ValueError):
            scorer.select([1], [2], base_idx=1)

    def test_lambda_must_be_nonnegative(self):
        with self.assertRaises(ValueError):
            REFLECTScore(FakeREAD(), FakePrior(), lambda_=-1)


if __name__ == "__main__":
    unittest.main()
