"""Regression fixtures for the optional retrieved-context REFLECT path."""

from itertools import permutations
import unittest
from unittest.mock import patch

from exp.reflect_table2 import _read_seg_winner, _select_base_system
from model.backends.public_sources import close_passages
from exp.reflect_public import context, decode, length, score


class TestPublicReflect(unittest.TestCase):
    def test_prior_uses_public_docs_and_history(self):
        self.assertEqual(context("Apple. A garden passage", "Rain!"), "apple a garden passage\nrain\n")
        self.assertEqual(
            context("Apple. A garden passage", "Rain!", evidence_last=True), "rain\napple a garden passage\n"
        )
        self.assertEqual(context("", ""), "\n\n")

    def test_source_permutation_cannot_affect_selection(self):
        # Candidate identity is absent from the scoring rule, including tie breaks.
        terms = ["pearl", "purl", "Paul", "Perl", "peril"]
        reads = [5, 1, 2, 3, 4]
        losses = [0.1, 1, 3, 5, 1]
        for order in permutations(range(5)):
            seg = dict(texts=[terms[i] for i in order], reads=[reads[i] for i in order])
            nll = [[losses[i] for i in order]]
            self.assertEqual(decode([seg], nll)[0], "purl")
            self.assertEqual(decode([seg], nll, 5.0)[0], "pearl")

    def test_guard_is_symmetric_on_repetitions(self):
        with patch("exp.reflect_public.words", side_effect=lambda x: x.split()):
            run = " ".join(["echo"] * 8)
            self.assertEqual(length(run), (8, 6))
            values = score(["focus here"] * 4 + [run], [25] * 5, [4] * 5, 1)
            self.assertEqual(values, [20, 20, 20, 20, 47])
            values = score([run] + ["focus here"] * 4, [25] * 5, [4] * 5, 1)
            self.assertEqual(values, [47, 20, 20, 20, 20])

    def test_base_discount_stays_with_an_original_recognizer(self):
        rows = {"u": {"totals": [200, 130, 140, 195, 75]}}
        base = _select_base_system(rows)
        self.assertEqual(base, 1)
        seg = {"reads": [135, 130, 155, 185, 127]}
        self.assertEqual(_read_seg_winner(seg, base, gamma=0), 4)
        self.assertEqual(_read_seg_winner(seg, base, gamma=0.05), 1)

    def test_close_passage_keeps_independent_title_only(self):
        cue = "A visitor feeds dogs near noon."
        doc = dict(title="Garden", snippet="visitor feeds cats near noon")
        other = dict(title="Seasons", snippet="Visitors come in spring.")
        blocked = dict(title="A visitor feeds cats", snippet="unrelated")
        self.assertEqual(close_passages(cue, "", [doc, other, blocked]), [dict(doc, snippet=""), other])
        self.assertEqual(close_passages("", cue, [doc]), [dict(doc, snippet="")])

    def test_no_invalid_or_missing_path(self):
        for w in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                score(["something"] * 5, [1] * 5, [0] * 5, w)
        with self.assertRaises(ValueError):
            score(["something"] * 4, [1] * 4, [1] * 4, 0.63)
        with self.assertRaises(ValueError):
            decode([{}], [])

    def test_optional_read_gate_matches_table2(self):
        from exp.reflect_table2 import _decode_utterance

        # The fifth path wins when eligible. A 5% base discount excludes it at tau zero.
        seg = dict(reads=[103.0, 100.0, 110.0, 104.0, 97.0], texts=["one", "two", "three", "four", "five"])
        losses = [8.0, 7.0, 6.0, 5.0, 0.5]
        for tau, gamma, expected in [(0.0, 0.05, 1), (0.0, 0.0, 4), (0.1, 0.05, 4)]:
            text, trace = decode([seg], [losses], 2.5, base=1, tau=tau, gamma=gamma)
            self.assertEqual(trace[0]["index"], expected)
            self.assertEqual(trace[0]["costs"], score(seg["texts"], seg["reads"], losses, 2.5))
            lm = {"seg_scores": {"0": {"nll_seg": losses, "len_seg": [1] * 5}}}
            self.assertEqual(
                text,
                _decode_utterance(
                    {"segments": [seg]},
                    lm,
                    base_idx=1,
                    gamma=gamma,
                    tau=tau,
                    scope="seg",
                    alpha=0.0,
                    mode="gated-bayesian",
                    lam=2.5,
                ),
            )
        for kwargs in ({"base": 4, "tau": 0.1}, {"base": 1, "tau": -1}, {"base": 1, "tau": 0, "gamma": 1}):
            with self.assertRaises(ValueError):
                decode([seg], [losses], **kwargs)
