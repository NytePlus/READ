import unittest

import torch

from eval.segments import WordSpan, combine_segments, extract_segments


def candidates(left, right):
    return [
        (torch.tensor(scores), [WordSpan(i, i + 1, word) for i, word in enumerate(text)])
        for scores, text in [
            ([1, 1, 5], ["one", left, "red"]),
            ([3, 3, 1], ["two", right, "blue"]),
        ]
    ]


class SegmentAlignmentTests(unittest.TestCase):
    def test_wer_agreement_preserves_text_and_scores(self):
        first, second = extract_segments(candidates("Three,", "3"))
        self.assertEqual((first.start, first.end, second.end), (0, 2, 3))
        self.assertEqual(first.texts, ["one Three,", "two 3"])
        self.assertEqual(first.reads, [2, 6])
        self.assertEqual(second.reads, [5, 1])

    def test_mer_agreement(self):
        scored = candidates("苹果，Ａ", "苹果a")
        self.assertEqual(combine_segments(scored, 0, language="zh-en"), "one 苹果，Ａ blue")
        self.assertEqual(len(extract_segments(candidates("苹果", "香蕉"), language="zh")), 1)

    def test_empty_tokens_do_not_create_boundaries(self):
        self.assertEqual(len(extract_segments(candidates("<unk>", "!"))), 1)

    def test_agreement_requires_matching_frames(self):
        scored = candidates("Three,", "3")
        scored[1][1][1] = WordSpan(1, 1, "3")
        self.assertEqual(len(extract_segments(scored)), 1)
