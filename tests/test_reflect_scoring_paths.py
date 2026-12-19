"""Check REFLECT stage scoring without loading model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from exp import reflect_table1, reflect_table2
from exp.reflect.results import rows_at, shard_writer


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

    def test_table1_sums_aligned_frames_and_ignores_legacy_cache(self):
        self.write("nbest", texts=["one"])
        self.write("read", scores=[99])
        audio = object()
        with (
            patch("model.probability.cosyvoice.CosyVoice2AudioGivenText"),
            patch.object(reflect_table1, "iter_corpus", return_value=[(self.uid, audio, "")]),
            patch("eval.scoring.READScore.frame_scores") as frames,
        ):
            frames.return_value = torch.tensor([2., 3.]), None, []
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
