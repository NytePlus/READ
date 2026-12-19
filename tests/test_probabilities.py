"""Probability contracts, checked without downloading model weights."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from transformers import Qwen2Config, Qwen2Model

from eval.scoring import READScore, REFLECTScore
from utils.normalizer import identity_normalizer
from model.audio import audio_16k
from model.probability.cosyvoice import CosyVoice2AudioGivenText
from model.audio import Audio


class AudioTests(unittest.TestCase):
    def test_resampling_preserves_duration(self):
        audio = Audio(torch.zeros(800, dtype=torch.float64), 8000)
        waveform = audio_16k(audio)
        self.assertEqual(waveform.shape, (1600,))
        self.assertEqual(waveform.dtype, torch.float32)

    def test_invalid_audio(self):
        for waveform, rate in [
            (torch.empty(0), 16000), (torch.zeros(2, 10), 16000),
            (torch.zeros(10), 0), (torch.zeros(10), True),
            (torch.zeros(10), 16000.5),
        ]:
            with self.subTest(shape=waveform.shape, rate=rate):
                with self.assertRaises(ValueError):
                    Audio(waveform, rate)


class CosyVoiceProbabilityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = Qwen2Config(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            attention_dropout=0.0,
        )
        config._attn_implementation = 'eager'
        self.backbone = Qwen2Model(config).eval()
        self.model = CosyVoice2AudioGivenText.__new__(CosyVoice2AudioGivenText)
        self.model.device = torch.device('cpu')
        self.model.text_normalizer = identity_normalizer
        self.model.text_frontend = False
        self.model.alignment_heads = ()
        self.model.llm = SimpleNamespace(
            llm=SimpleNamespace(model=SimpleNamespace(model=self.backbone)),
            sos_eos=0, task_id=1, speech_token_size=5,
            llm_embedding=nn.Embedding(2, 16),
            speech_embedding=nn.Embedding(8, 16),
            llm_decoder=nn.Linear(16, 8, bias=False),
        )
        self.speech = torch.tensor([[2, 1, 4]])
        self.text = torch.tensor([[3, 6]])
        self.model._speech_tokens = lambda audio: self.speech
        self.model.tokenizer = lambda text, **kwargs: SimpleNamespace(
            input_ids=self.text if text else self.text[:, :0],
            offset_mapping=torch.tensor([[[0, 2], [2, 3]]]),
        )
        self.audio = Audio(torch.zeros(1600), 16000)

    def stepwise_reference(self):
        llm = self.model.llm
        prefix = torch.cat((
            llm.llm_embedding.weight[llm.sos_eos].view(1, 1, -1),
            self.backbone.embed_tokens(self.text),
            llm.llm_embedding.weight[llm.task_id].view(1, 1, -1),
        ), dim=1)
        scores = []
        for target in [*self.speech[0], torch.tensor(llm.speech_token_size)]:
            hidden = self.backbone(inputs_embeds=prefix).last_hidden_state[:, -1]
            distribution = torch.distributions.Categorical(logits=llm.llm_decoder(hidden))
            scores.append(distribution.log_prob(target).squeeze(0))
            prefix = torch.cat((prefix, llm.speech_embedding(target).view(1, 1, -1)), dim=1)
        return torch.stack(scores)

    def test_sentence_matches_stepwise_probability_including_eos(self):
        expected = self.stepwise_reference()
        actual = self.model.log_probs(self.audio, text='a b')
        torch.testing.assert_close(actual, expected)
        total = self.model.log_prob(self.audio, text='a b')
        self.assertEqual(total.ndim, 0)
        torch.testing.assert_close(total, expected.sum())

    def test_reflect_uses_aligned_speech_without_eos(self):
        scorer = REFLECTScore(audio_given_text=READScore(self.model))
        frames, attention, pieces = scorer.acoustic_frames(self.audio, text="a b")
        torch.testing.assert_close(frames, -self.stepwise_reference()[:-1])
        self.assertEqual(attention.shape, (3, 2))
        self.assertEqual("".join(pieces), "a b")

    def test_read_excludes_only_eos(self):
        expected = -self.stepwise_reference()[:-1]
        frames, attention, pieces = READScore(self.model).frame_scores(self.audio, text='a b', align=True)
        torch.testing.assert_close(frames, expected)
        self.assertEqual(attention.shape, (3, 2))
        self.assertEqual(''.join(pieces), 'a b')
        torch.testing.assert_close(READScore(self.model).score(self.audio, text='a b'), expected.sum())

    def test_future_audio_does_not_change_earlier_scores(self):
        before = self.model.log_probs(self.audio, text='a b')
        self.speech[0, -1] = 0
        after = self.model.log_probs(self.audio, text='a b')
        torch.testing.assert_close(before[:2], after[:2])
        self.assertFalse(torch.allclose(before[2:], after[2:]))

    def test_empty_text_keeps_eos_and_audio_alignment(self):
        scores = self.model.log_probs(self.audio, text='')
        frames, attention, pieces = READScore(self.model).frame_scores(self.audio, text='', align=True)
        self.assertEqual(scores.shape, (4,))
        self.assertEqual(attention.shape, (3, 0))
        self.assertEqual(pieces, [])
        torch.testing.assert_close(frames, -scores[:-1])


if __name__ == '__main__':
    unittest.main()
