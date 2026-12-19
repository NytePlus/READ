"""Check REFLECT stage scoring without loading model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from exp import reflect_smoke, reflect_table1, reflect_table2
from exp.data import rows_at, shard_writer


class ScoringPathTests(unittest.TestCase):
    dataset = "LS-dev-clean"
    uid = "1-2-3"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            data=self.root, run_dir=self.root, datasets=[self.dataset], device="cpu",
            shard_index=0, num_shards=1, cosyvoice_dir="", qwen_dir="",
            lm_stage="lm", raw_text=True, no_context=True,
        )

    def write(self, stage, **values):
        with shard_writer(self.root, self.dataset, stage, 0, 1) as (_, write):
            write({"id": self.uid, **values})

    def row(self, stage):
        return rows_at(self.root, self.dataset, stage)[self.uid]

    def test_equal_inputs_give_equal_decisions_across_experiments(self):
        texts = ["base", "other", "third"]
        reads = [10., 9., 11.]
        lm = [2., 5., 0.]
        candidates = [
            {"text": text, "read": read, "context_text_nll": nll}
            for text, read, nll in zip(texts, reads, lm, strict=True)
        ]
        # Distinct edit counts identify the selected index in Table 1's summary.
        item = {"texts": texts, "read": reads, "lm": lm, "edits": [0, 1, 2], "ref_len": 2}
        row = {"segments": [{"texts": texts, "reads": reads}]}
        scores = {"seg_scores": {"0": {"nll_seg": lm, "len_seg": [1, 1, 1]}}}
        for lam, expected in [(0., 1), (0.4, 0), (1., 2)]:
            with self.subTest(lam=lam):
                smoke = reflect_smoke.select([{"candidates": candidates}], lam)
                table1 = reflect_table1._eval_bundle([item], lam)
                # A single segment with all candidates admitted reduces to linear fusion.
                table2 = reflect_table2._decode_utterance(
                    row, scores, base_idx=0, gamma=0., tau=0.2, alpha=0.,
                    scope="seg", mode="gated-bayesian", lam=lam,
                )
                self.assertEqual(smoke, [texts[expected]])
                self.assertEqual(table1["reflect_err"], expected)
                self.assertEqual(table2, texts[expected])

    def test_table1_sums_aligned_frames_and_ignores_legacy_cache(self):
        self.write("nbest", texts=["one"])
        self.write("read", scores=[99])
        audio = object()
        with (
            patch("model.probability.cosyvoice.CosyVoice2AudioGivenText"),
            patch.object(reflect_table1, "iter_corpus", return_value=[(self.uid, audio, "")]),
            patch("eval.scoring.READScore.frame_scores") as frames,
        ):
            frames.return_value = torch.tensor([2., 3.]), torch.ones(2, 1), ["one"]
            reflect_table1.run_read(self.args)
            frames.assert_called_once_with(audio, text="one", align=True)
        self.assertEqual(self.row("read_aligned")["scores"], [5.])
        self.assertEqual(self.row("read")["scores"], [99])

    def test_table2_excludes_eos_and_keeps_last_token(self):
        self.write("lm", seg_scores={})
        self.write("segments", totals=[1, 2, 3, 4], segments=[
            {"reads": [1] * 4, "texts": ["prefix"] * 4},
            {"reads": [1] * 4, "texts": ["one", "two words", "", "one"]},
        ])
        with patch("model.probability.qwen.Qwen2BaseTextPrior") as model:
            prior = model.return_value
            prior._ids.side_effect = str.split

            def log_probs(text, *, context, include_eos):
                self.assertFalse(include_eos)
                return -torch.arange(1, len(text.split()) + 1, dtype=torch.float32)

            prior.log_probs.side_effect = log_probs
            reflect_table2.run_lm(self.args)
        scores = self.row("lm_noeos")["seg_scores"]["1"]
        self.assertEqual(scores["nll_full"], [3, 6, 1, 3])
        self.assertEqual(scores["len_full"], [2, 3, 1, 2])
        for scope in ("seg", "from_seg"):
            self.assertEqual(scores[f"nll_{scope}"], [2, 5, 0, 2])
            self.assertEqual(scores[f"len_{scope}"], [1, 2, 1, 1])
        self.assertEqual(self.row("lm")["seg_scores"], {})

    def test_mixed_segments_and_lm_ignore_whitespace_only_cache(self):
        self.dataset = "ASRU-test"
        self.args.datasets = [self.dataset]
        self.args.pred_dir = self.root
        for system, text in zip(reflect_table2.config.SYSTEMS, ["我爱猫", "他爱狗"] * 2):
            self.write(system, texts=[text])
        self.write("segments", segments=[])
        self.write("lm_noeos", seg_scores={})
        self.write("lm_noeos_mer", seg_scores={})
        with (
            patch("model.probability.cosyvoice.CosyVoice2AudioGivenText"),
            patch.object(reflect_table2, "_iter_audio", return_value=[(self.uid, torch.ones(8), 16000, "")]),
            patch("eval.scoring.REFLECTScore.acoustic_frames") as frames,
            patch("model.probability.qwen.Qwen2BaseTextPrior") as model,
        ):
            frames.side_effect = lambda audio, text: (torch.ones(3), torch.eye(3), list(text))
            reflect_table2.run_segments(self.args)
            row = self.row("segments_mer")
            self.assertEqual([s["texts"][0] for s in row["segments"]], ["我爱", "猫"])
            self.assertEqual(reflect_table2._read_seg_text(row, 0), "我爱猫")
            prior = model.return_value
            prior._ids.side_effect = list
            prior.log_probs.side_effect = lambda text, **kwargs: -torch.ones(len(text))
            reflect_table2.run_lm(self.args)
            self.assertEqual(set(self.row("lm_noeos_mer_isolated")["seg_scores"]), {"0", "1"})
            self.assertEqual(self.row("segments")["segments"], [])
            self.assertEqual(self.row("lm_noeos")["seg_scores"], {})
