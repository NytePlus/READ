import unittest

import torch

from eval.segments import WordSpan, combine_segments, extract_segments, word_spans
from utils import normalizer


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


class WordSpanTests(unittest.TestCase):
    def test_mixed_words_and_characters_keep_frame_offsets(self):
        pieces = ["我", "lo", "ve", "中", "国", " don't", "。"]
        attention = torch.eye(len(pieces)).repeat_interleave(2, dim=0)
        spans = word_spans(pieces, attention, language="zh-en")
        self.assertEqual(spans, [
            WordSpan(0, 2, "我"), WordSpan(2, 6, "love"), WordSpan(6, 8, "中"),
            WordSpan(8, 10, "国"), WordSpan(10, 12, "don't"),
        ])
        original = "".join(pieces)
        self.assertEqual(tuple(s.word for s in spans), normalizer.wer(original, "zh-en"))
        row, = extract_segments([(torch.ones(14), spans)], language="zh-en")
        self.assertEqual(row.texts, [original])
        self.assertEqual(row.reads, [14.])

    def test_shared_piece_and_single_frame(self):
        spans = word_spans(["你好", "world"], torch.eye(2))
        self.assertEqual(spans, [WordSpan(0, 1, "你"), WordSpan(0, 1, "好"), WordSpan(1, 2, "world")])
        spans = word_spans(["你好", "world"], torch.ones(1, 2))
        self.assertEqual(spans, [WordSpan(0, 1, word) for word in ("你", "好", "world")])

    def test_normalized_offsets_preserve_source_forms(self):
        pieces = ["Ａ", "ﬁ", "中", "，", "OK"]
        spans = word_spans(pieces, torch.eye(5), language="zh-en")
        self.assertEqual(spans, [WordSpan(0, 2, "Ａﬁ"), WordSpan(2, 3, "中"), WordSpan(4, 5, "OK")])

    def test_chinese_consensus_splits_and_recombines_without_spaces(self):
        scored = [
            (torch.tensor(costs), word_spans(list(text), torch.eye(3), language="zh"))
            for text, costs in [("我爱猫", [1., 1., 6.]), ("他爱狗", [5., 1., 1.])]
        ]
        first, last = extract_segments(scored, language="zh")
        self.assertEqual((first.start, first.end, last.start, last.end), (0, 2, 2, 3))
        self.assertEqual(first.texts, ["我爱", "他爱"])
        self.assertEqual(combine_segments(scored, 0, language="zh"), "我爱狗")

    def test_english_words_keep_source_timing(self):
        self.assertEqual(word_spans(["I", " can't", " be", "lieve"], torch.eye(4)),
                         [WordSpan(0, 1, "I"), WordSpan(1, 2, "can't"), WordSpan(2, 4, "believe")])
