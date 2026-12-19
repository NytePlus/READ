import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from eval import homophones
from eval.homophones import local_frame_span, local_read, make_homophone_pairs, paired_test, read_cv


class HomophoneTests(unittest.TestCase):
    def test_one_equal_length_replacement_and_context_tones(self):
        candidates = [dict(word=w, pinyin_tone='hai3 bao4', zipf_frequency=4., tongyin_frequency=.5)
                      for w in ('海豹', '海包', '小海豹')]
        with patch('eval.homophones.get_tongyinci', return_value=candidates):
            pairs = make_homophone_pairs('墙上贴着海报。', 4, 6)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].incorrect_text, '墙上贴着海豹。')
        self.assertEqual(len(pairs[0].correct_text), len(pairs[0].incorrect_text))

    def test_frequency_denominator_includes_original(self):
        with patch('eval.homophones._frequency_group', return_value=('海报', '海豹')):
            homophones._group_total_frequency.cache_clear()
            total = homophones.tongyin_freq('海报') + homophones.tongyin_freq('海豹')
            self.assertAlmostEqual(total, 1.)
            candidates = homophones.get_tongyinci('海报', 1.)
            self.assertEqual([x['word'] for x in candidates], ['海豹'])
        homophones._group_total_frequency.cache_clear()

    def test_enumeration_rechecks_phrase_pronunciation(self):
        values = homophones.get_tongyinci('股价', 1., version=2, include_origin=True)
        self.assertGreater(len(values), 1)
        self.assertTrue(all(homophones._tone_key(v['word']) == homophones._tone_key('股价') for v in values))

    def test_invalid_coverage(self):
        for value in (0, -1, 101, math.nan, math.inf):
            with self.assertRaises(ValueError):
                homophones.get_tongyinci('海报', value)

    def test_local_alignment_includes_empty_byte_pieces(self):
        pieces = ['甲', '', '海', '报', '', '乙']
        interval = local_frame_span(pieces, torch.eye(6), 1, 3)
        self.assertEqual(interval, (2, 5))
        scored = local_read([1000, 1000, 1, 2, 3, 1000], *interval)
        self.assertEqual(scored['read'], 6)
        self.assertAlmostEqual(scored['probability'], math.exp(-6))
        self.assertAlmostEqual(scored['geometric_probability'], math.exp(-2))

    def test_cv_uses_read_scores(self):
        self.assertEqual(read_cv([10., 10.]), 0.)
        self.assertLess(read_cv([10., 10.5]), .1)
        self.assertGreater(read_cv([5., 15.]), .1)

    def test_paired_direction_and_zero_difference(self):
        self.assertEqual(paired_test([0, 0, 0])['p_correct_greater'], 1.)
        test = paired_test([.1, .2, .3, .4, .5])
        self.assertLess(test['p_correct_greater'], .05)
        self.assertGreater(test['probability_ratio'], 1.)
        self.assertIsNone(paired_test([.1])['p_correct_greater'])


if __name__ == '__main__':
    unittest.main()
