import unittest

from model.probability.cosyvoice import CosyVoice2AudioGivenText
from model.backends.whisper import _unique_ranked
from utils.normalizer import (
    CosyVoiceTextFrontend,
    candidate_key,
    identity_normalizer,
    normalize_candidate,
    normalize_for_lm,
    words,
)


class TextNormalizeTest(unittest.TestCase):
    def test_stage_specific_english_rules(self):
        text = "I've got 3 books!"
        self.assertEqual(normalize_candidate(text), "i have got three books")
        self.assertEqual(normalize_for_lm(text), "i've got 3 books")
        self.assertEqual(words(text), ("i", "have", "got", "3", "books"))

    def test_percent_sign(self):
        text = "I paid 20% today."
        self.assertEqual(normalize_candidate(text), "i paid twenty percent today")
        self.assertEqual(normalize_for_lm(text), "i paid 20 today")
        self.assertEqual(words(text), ("i", "paid", "20%", "today"))

    def test_mixed_language_rules(self):
        text = "你好   Apple, OK?"
        self.assertEqual(normalize_candidate(text, "zh-en"), "你好 Apple, OK?")
        self.assertEqual(normalize_for_lm(text, "zh-en"), "你好 apple ok")
        self.assertEqual(words(text, "zh-en"), ("你", "好", "apple", "ok"))

    def test_empty_candidate_fallback_is_specific_to_read(self):
        self.assertEqual(normalize_candidate(""), "<UNK>")
        self.assertEqual(normalize_for_lm(""), "")
        self.assertEqual(words(""), ())

    def test_whisper_key_preserves_original_winner(self):
        text = "<|0.00|>Ｈello,   WORLD!"
        self.assertEqual(candidate_key(text), "hello world")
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
