"""ASR probabilities come from Whisper logits, including the end event."""

from types import SimpleNamespace
import unittest

import torch
from whisper.model import ModelDimensions, Whisper

from model.backends.whisper_probability import WhisperNextTokenGivenAudio, WhisperTextGivenAudio
from model.models import Audio


class WhisperProbabilityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        model = Whisper(ModelDimensions(
            n_mels=4, n_audio_ctx=4, n_audio_state=16, n_audio_head=2, n_audio_layer=1,
            n_vocab=51865, n_text_ctx=32, n_text_state=16, n_text_head=2, n_text_layer=1,
        )).eval()
        nn = torch.nn
        nn.init.normal_(model.decoder.positional_embedding, std=0.02)
        self.step = WhisperNextTokenGivenAudio(SimpleNamespace(model=model, language='en'))
        self.step._audio_features = lambda audio: audio.waveform.reshape(1, 4, 16)
        self.sentence = WhisperTextGivenAudio(self.step)
        self.audio = Audio(torch.linspace(-1, 1, 64), 16000)

    def test_sentence_equals_autoregressive_steps_including_eot(self):
        for text in ('', 'Hello world.', '你好'):
            with self.subTest(text=text):
                ids = torch.tensor(self.step.tokenizer.encode(text), dtype=torch.long)
                values = [*ids.tolist(), self.step.eos_id]
                expected = torch.stack([
                    self.step.log_prob(value, text_prefix=ids[:i], audio=self.audio)
                    for i, value in enumerate(values)
                ])
                torch.testing.assert_close(self.sentence.log_probs(text, audio=self.audio), expected)
                torch.testing.assert_close(self.sentence.log_prob(text, audio=self.audio), expected.sum())

    def test_next_probability_matches_native_decoder(self):
        ids = torch.tensor(self.step.tokenizer.encode('Hello'), dtype=torch.long)
        inputs = torch.tensor([[*self.step.prompt, *ids.tolist()]])
        logits = self.step.model.logits(inputs, self.step._audio_features(self.audio))[0, -1]
        expected = torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(self.step.eos_id))
        torch.testing.assert_close(
            self.step.log_prob(self.step.eos_id, text_prefix=ids, audio=self.audio), expected
        )

    def test_probability_uses_audio_and_not_future_text(self):
        before = self.sentence.log_probs('Hello world.', audio=self.audio)
        after = self.sentence.log_probs('Hello there.', audio=self.audio)
        torch.testing.assert_close(before[0], after[0])
        other_audio = Audio(torch.randn(64), 16000)
        changed = self.sentence.log_probs('Hello world.', audio=other_audio)
        self.assertFalse(torch.allclose(before, changed))

    def test_context_limits_do_not_silently_truncate(self):
        with self.assertRaisesRegex(ValueError, 'context'):
            self.step.log_prob(1, text_prefix=torch.zeros(32, dtype=torch.long), audio=self.audio)
        with self.assertRaisesRegex(ValueError, '30 seconds'):
            WhisperNextTokenGivenAudio._audio_features(self.step, Audio(torch.zeros(480001), 16000))
        with self.assertRaisesRegex(ValueError, 'EOT'):
            self.step.log_prob(1, text_prefix=torch.tensor([self.step.eos_id]), audio=self.audio)


if __name__ == '__main__':
    unittest.main()
