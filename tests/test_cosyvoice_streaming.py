"""Fixed chunk scheduling and streaming CosyVoice conditioning."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn
from transformers import Qwen2Config, Qwen2Model

from model.probability.cosyvoice import CosyVoice2NextFrameGivenText


class StreamingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        config = Qwen2Config(
            vocab_size=20, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        )
        backbone = Qwen2Model(config).eval()
        self.llm = SimpleNamespace(
            llm=SimpleNamespace(model=SimpleNamespace(model=backbone)),
            sos_eos=0, task_id=1, speech_token_size=5, mix_ratio=[2, 3],
            llm_embedding=nn.Embedding(2, 16), speech_embedding=nn.Embedding(8, 16),
            llm_decoder=nn.Linear(16, 8),
        )
        self.tts = SimpleNamespace(llm=self.llm, tokenizer=SimpleNamespace(eos_token_id=19))
        self.step = CosyVoice2NextFrameGivenText(self.tts)
        self.audio = torch.tensor([2, 1, 4, 0, 3, 5])
        self.text = torch.tensor([7, 8, 9, 19])

    def test_interleaving_matches_native_bistream_layout(self):
        context, ended = self.step._context(self.audio[:4], self.text)
        embed = self.llm.llm.model.model.embed_tokens
        expected = torch.cat((
            self.llm.llm_embedding.weight[0].view(1, 1, -1),
            embed(self.text[:2].unsqueeze(0)),
            self.llm.speech_embedding(self.audio[:3].unsqueeze(0)),
            embed(self.text[2:3].unsqueeze(0)),
            self.llm.llm_embedding.weight[1].view(1, 1, -1),
            self.llm.speech_embedding(self.audio[3:4].unsqueeze(0)),
        ), dim=1)
        self.assertTrue(ended)
        torch.testing.assert_close(context, expected)

    def test_chunks_hide_future_text_and_audio(self):
        before = self.step.log_probs(self.audio, text=self.text)
        text = self.text.clone()
        text[2] = 10
        after = self.step.log_probs(self.audio, text=text)
        torch.testing.assert_close(before[:3], after[:3])
        self.assertFalse(torch.allclose(before[3:], after[3:]))
        audio = self.audio.clone()
        audio[4] = 2
        changed = self.step.log_probs(audio, text=self.text)
        torch.testing.assert_close(before[:4], changed[:4])
        expected = torch.stack([
            self.step.log_prob(value, audio_prefix=self.audio[:t], text_prefix=self.text[:(t // 3 + 1) * 2])
            for t, value in enumerate(self.audio)
        ])
        torch.testing.assert_close(before, expected)

    def test_probabilities_normalize_and_eos_requires_text_end(self):
        for count, text in ((0, self.text[:2]), (3, self.text)):
            probabilities = torch.stack([
                self.step.log_prob(torch.tensor(i), audio_prefix=self.audio[:count], text_prefix=text).exp()
                for i in range(6)
            ])
            torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
            if count == 0:
                self.assertEqual(probabilities[-1].item(), 0)
            else:
                self.assertGreater(probabilities[-1].item(), 0)

    def test_invalid_context_and_chunk_sizes(self):
        for n, m in ((0, 3), (2, 0), (True, 3), (1.5, 3)):
            with self.assertRaises(ValueError):
                CosyVoice2NextFrameGivenText(self.tts, text_chunk_size=n, audio_chunk_size=m)
        for text in (self.text, self.text[:1]):
            with self.assertRaises(ValueError):
                self.step.log_prob(torch.tensor(0), audio_prefix=self.audio[:0], text_prefix=text)
        with self.assertRaises(ValueError):
            self.step.log_probs(torch.tensor([5, 0]), text=self.text)


if __name__ == '__main__':
    unittest.main()
