import unittest

from model.probability.cosyvoice import CosyVoice2AudioGivenText
from model.backends.whisper import _unique_ranked
from utils import normalizer
from utils.normalizer import CosyVoiceTextFrontend, identity_normalizer


class TextNormalizeTest(unittest.TestCase):
    def test_stage_specific_english_rules(self):
        text = "I've got 3 books!"
        self.assertEqual(CosyVoiceTextFrontend.pre_normalize(text), "i have got three books")
        self.assertEqual(normalizer.lm(text), "i've got 3 books")
        self.assertEqual(normalizer.wer(text), ("i", "have", "got", "3", "books"))

    def test_percent_sign(self):
        text = "I paid 20% today."
        self.assertEqual(CosyVoiceTextFrontend.pre_normalize(text), "i paid twenty percent today")
        self.assertEqual(normalizer.lm(text), "i paid 20 today")
        self.assertEqual(normalizer.wer(text), ("i", "paid", "20%", "today"))

    def test_mixed_language_rules(self):
        text = "你好   Apple, OK?"
        self.assertEqual(CosyVoiceTextFrontend.pre_normalize(text, "zh-en"), "你好 Apple, OK?")
        self.assertEqual(normalizer.lm(text, "zh-en"), "你好 apple ok")
        self.assertEqual(normalizer.wer(text, "zh-en"), ("你", "好", "apple", "ok"))

    def test_empty_candidate_fallback_is_specific_to_read(self):
        self.assertEqual(CosyVoiceTextFrontend.pre_normalize(""), "<UNK>")
        self.assertEqual(normalizer.lm(""), "")
        self.assertEqual(normalizer.wer(""), ())

    def test_whisper_key_preserves_original_winner(self):
        text = "<|0.00|>Ｈello,   WORLD!"
        self.assertEqual(normalizer.nbest_candidates(text), "hello world")
        self.assertEqual(_unique_ranked([(1, "hello world"), (2, text)], 2), [(2, text)])

    def test_identity_normalizer(self):
        self.assertEqual(identity_normalizer("Hello, World!"), "Hello, World!")

    def test_frontend_english_adds_terminal_period_without_stripping_case(self):
        fe = CosyVoiceTextFrontend()
        self.assertEqual(fe.normalize("Hello, World"), "Hello, World.")
        self.assertEqual(fe.normalize("Hello, World!"), "Hello, World!")
        self.assertEqual(fe.normalize("   "), "")

    def test_frontend_chinese_rules(self):
        fe = CosyVoiceTextFrontend()
        self.assertEqual(fe.normalize("你好 世界，"), "你好世界。")
        self.assertEqual(fe.normalize("面积 5m²"), "面积5m平方。")

    def test_prepare_text_applies_hook_then_frontend(self):
        dummy = object.__new__(CosyVoice2AudioGivenText)
        dummy.text_frontend = True
        dummy.text_normalizer = lambda s: s.replace("<unk>", "").strip()
        dummy._text_frontend = CosyVoiceTextFrontend()
        self.assertEqual(dummy.prepare_text(" <unk> Hello world "), "Hello world.")

        dummy.text_frontend = False
        self.assertEqual(dummy.prepare_text(" <unk> Hello world "), "Hello world")


if __name__ == "__main__":
    unittest.main()
