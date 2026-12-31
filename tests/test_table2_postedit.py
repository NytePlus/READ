"""Run both Table 2 paths offline with deterministic tiny frame and text priors."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from eval.postedit import export_hypotheses, stage_name
from exp import reflect_table2 as reflect
from exp import reproduce as read
from exp.postedit import generate
from model.backends.llm_postedit import DeepSeekPostEditor


class TestTable2Candidate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ds, self.uid = "LS-clean", "1-2-3"
        folder = self.root / self.ds
        folder.mkdir()
        self.audio = (self.uid, torch.zeros(400), 16000, "correct")
        for system in reflect.SYSTEMS:
            row = {"id": self.uid, "reference": "correct", "texts": ["incorrect"]}
            (folder / f"{system}.0-of-1.jsonl").write_text(json.dumps(row) + "\n")
        self.cfg = SimpleNamespace(
            datasets=[self.ds],
            data=self.root,
            pred_dir=self.root,
            run_dir=self.root,
            device="cpu",
            cosyvoice_dir=self.root,
            num_shards=1,
            shard_index=0,
            llm_dir=None,
            no_context=True,
            raw_text=False,
            lm_stage="example",
            qwen_dir=self.root,
            stage="table2",
            limit=None,
        )
        self.out = self.root / "edited"

    def postedit(self):
        export_hypotheses(self.root, "first", {self.uid: "incorrect"})
        editor = DeepSeekPostEditor()
        with patch.object(
            DeepSeekPostEditor,
            "generate",
            return_value={
                "generated": "correct",
                "finish": "stop",
                "searches": 0,
                "failed_searches": 0,
                "requests": 1,
            },
        ) as client:
            generate(editor, self.root / "first.jsonl", self.out, self.ds, "en")
            client.assert_called_once_with("incorrect")
        self.cfg.llm_dir = self.out

    @staticmethod
    def frames(audio, *, text, align):
        return torch.tensor([0.8 if text == "correct" else 1.0]), torch.ones((1, 1)), [text]

    @patch("model.probability.cosyvoice.CosyVoice2AudioGivenText")
    def test_reflect_resegments_and_scores_a_fifth_only_dispute(self, _model):
        with (
            patch.object(reflect, "_iter_audio", side_effect=lambda *args: [self.audio]),
            patch.object(reflect.READScore, "frame_scores", side_effect=self.frames),
        ):
            reflect.run_segments(self.cfg)
            self.postedit()
            reflect.run_segments(self.cfg)
        baseline = reflect.rows_at(self.root, self.ds, "segments")[self.uid]
        self.assertEqual(len(baseline["totals"]), 4)
        segments = reflect.rows_at(self.root, self.ds, stage_name("segments", self.out, self.ds))
        self.assertEqual(segments[self.uid]["segments"][0]["texts"], ["incorrect"] * 4 + ["correct"])
        self.assertEqual(reflect._select_base_system(segments), 0)
        with patch("model.probability.qwen.Qwen2BaseTextPrior") as qwen:
            prior = qwen.return_value
            prior._ids.side_effect = lambda s: s.split()
            prior.log_probs.side_effect = lambda s, **kw: torch.tensor(
                [-0.1 if s == "correct" else -3.0, -1.0]
            )
            reflect.run_lm(self.cfg)
            self.assertEqual(prior.log_probs.call_count, 2)
        stage = stage_name("example", self.out, self.ds)
        lm = reflect.rows_at(self.root, self.ds, stage)[self.uid]
        self.assertEqual(len(lm["seg_scores"]["0"]["nll_seg"]), 5)
        params = dict(
            base_idx=0, gamma=0.05, tau=0.15, alpha=0.0, scope="seg", mode="gated-bayesian", lam=1.0
        )
        self.assertEqual(reflect._decode_utterance(segments[self.uid], lm, **params), "correct")
        # A spelling prior changes eligible costs but cannot bypass acoustic gating.
        seg = segments[self.uid]
        self.assertEqual(seg["changed_spellings"], ["correct"])
        lm["seg_scores"]["0"]["nll_seg"][4] = 9.0
        self.assertEqual(reflect._decode_utterance(seg, lm, **params), "incorrect")
        self.assertEqual(reflect._decode_utterance(seg, lm, spelling_weight=16, **params), "correct")
        segments[self.uid]["segments"][0]["reads"][4] = 50.0
        self.assertEqual(reflect._decode_utterance(seg, lm, spelling_weight=16, **params), "incorrect")
        self.assertEqual(reflect._decode_utterance(segments[self.uid], lm, **params), "incorrect")

    @patch("model.probability.cosyvoice.CosyVoice2AudioGivenText")
    def test_read_four_and_five_reports_do_not_mix(self, _model):
        with (
            patch.object(read, "corpus", side_effect=lambda *args: [self.audio]),
            patch.object(read.READScore, "frame_scores", side_effect=self.frames),
        ):
            read.score(self.cfg)
            self.postedit()
            read.score(self.cfg)
        base = read.table2_cells(self.root, self.ds, 1, export_hyp_dir=self.root / "draft")
        fifth = read.table2_cells(self.root, self.ds, 1, llm_dir=self.out)
        self.assertEqual(base[0], ["100.00"] * 5)
        self.assertEqual(fifth[0], ["100.00"] * 4 + ["0.00", "0.00"])
        self.assertEqual(
            json.loads((self.root / "draft" / (self.ds + ".jsonl")).read_text()),
            {"id": self.uid, "hyp": "incorrect"},
        )
