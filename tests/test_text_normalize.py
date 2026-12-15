import unittest

from model.probability.cosyvoice import CosyVoice2AudioGivenText
from model.text_normalize import CosyVoiceTextFrontend, identity_normalizer


class TextNormalizeTest(unittest.TestCase):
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
