import math
import unittest

import torch

from eval.scoring import REFLECTScore
from model.audio import Audio
from model.probability.deepseek import (
    DeepSeekFlashRanker,
    DeespeekFlashApiNextTokenPrior,
    DeespeekFlashApiTextPrior,
    align_token_sequences,
    rank_to_log_probs,
    tokenize_with_offsets,
)


class FakeREAD:
    def frame_scores(self, audio, *, text, align=False):
        pieces = [text] if not text else [m.group() for m in __import__("re").finditer(r"\S+\s*|\s+", text)]
        attention = torch.zeros((len(pieces) * 2, len(pieces)))
        for idx in range(len(pieces)):
            attention[idx * 2, idx] = 1.0
            attention[idx * 2 + 1, idx] = 1.0
        return torch.ones(len(pieces) * 2), attention, pieces


class DeepSeekPriorTests(unittest.TestCase):
    def test_multi_region_edit_distance_alignment(self):
        hyps = [
            "THE AIR IS HEAVY THE SEA IS CALM",
            "THE HEIR IS HEAVY THE SEE IS CALM",
            "THE ERR IS VERY HEAVY THE SEA IS CALM",
        ]
        alignment = align_token_sequences([tokenize_with_offsets(h) for h in hyps])
        # Two separate disagreement regions: (AIR/HEIR/ERR) and (HEAVY/VERY HEAVY + SEA/SEE)
        self.assertGreaterEqual(len(alignment.regions), 2)
        # Consensus words "THE", "IS", "IS", "CALM" are aligned across all 3 hypotheses.
        for k in range(3):
            self.assertTrue(alignment.aligned_mask[k][0])  # THE
            self.assertTrue(alignment.aligned_mask[k][-1])  # CALM
            self.assertFalse(alignment.aligned_mask[k][1])  # AIR / HEIR / ERR

    def test_rank_to_log_probs_normalized_and_monotonic(self):
        lps = rank_to_log_probs([1, 2, 3, 4], decay=1.0)
        self.assertAlmostEqual(sum(math.exp(x) for x in lps), 1.0, places=6)
        self.assertTrue(all(a > b for a, b in zip(lps, lps[1:])))

    def test_sentence_ranking_projects_to_each_region(self):
        hypotheses = [
            "THE AIR IS SKY BLUE",
            "THE HEIR IS SKY BLUE",
            "THE AIR IS SKY BLEW",
        ]
        alignment = align_token_sequences(
            [tokenize_with_offsets(text) for text in hypotheses]
        )
        variants = []
        for region in alignment.regions:
            variants.append(list(dict.fromkeys(region.hyp_variants)))

        ranker = DeepSeekFlashRanker.__new__(DeepSeekFlashRanker)
        ranker._chat = lambda system, user: '{"ranking": [3, 1, 2]}'
        projected = ranker.rank_regions("", hypotheses, variants)

        self.assertEqual(projected, [[1, 2], [2, 1]])

    def test_text_prior_group_and_reflect_integration(self):
        hyps = [
            "THE HEIR IS HEAVY THE SEA IS CALM",
            "THE AIR IS HEAVY THE SEA IS CALM",
        ]
        # Rank "AIR" (option 2) above "HEIR" (option 1)
        prior = DeespeekFlashApiTextPrior(
            aligned_prob=0.5,
            rank_decay=1.0,
            ranker=lambda ctx, hs, regs: [[2, 1]],
        )
        grouped = prior.score_group(hyps, ["weather context", "weather context"])
        self.assertEqual(len(grouped), 2)
        # Aligned tokens all share log(0.5); AIR gets higher log_prob than HEIR.
        self.assertAlmostEqual(grouped[0][0].log_prob, math.log(0.5), places=5)
        self.assertAlmostEqual(grouped[1][0].log_prob, math.log(0.5), places=5)
        self.assertGreater(grouped[1][1].log_prob, grouped[0][1].log_prob)
        self.assertGreater(
            float(prior.log_prob(hyps[1], context="weather context")),
            float(prior.log_prob(hyps[0], context="weather context")),
        )

        # Verify REFLECTScore frame-alignment preserves total language NLL.
        scorer = REFLECTScore(FakeREAD(), prior, lambda_=1.0)
        audio = Audio(torch.zeros(160), 16000)
        _, lang_0, _, _ = scorer.components(audio, text=hyps[0], context="weather context")
        _, lang_1, _, _ = scorer.components(audio, text=hyps[1], context="weather context")
        self.assertLess(float(lang_1.sum()), float(lang_0.sum()))

    def test_next_token_prior_group_and_lookup(self):
        vocab = {1: "THE", 2: "HEIR", 3: "AIR", 4: "IS", 5: "CALM"}
        prior = DeespeekFlashApiNextTokenPrior(
            decode_token=lambda tid: vocab[tid],
            aligned_prob=0.5,
            rank_decay=1.0,
            ranker=lambda ctx, hs, regs: [[2, 1]],  # prefer AIR over HEIR
        )
        seqs = [torch.tensor([1, 2, 4, 5]), torch.tensor([1, 3, 4, 5])]
        prior.score_sequence_group(seqs, "weather context")
        lp_heir = float(prior.log_prob(2, text_prefix=torch.tensor([1])))
        lp_air = float(prior.log_prob(3, text_prefix=torch.tensor([1])))
        lp_the = float(prior.log_prob(1, text_prefix=torch.tensor([], dtype=torch.long)))
        self.assertAlmostEqual(lp_the, math.log(0.5), places=5)
        self.assertGreater(lp_air, lp_heir)


if __name__ == "__main__":
    unittest.main()
