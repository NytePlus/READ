"""Text priors use the text head, fixed BOS, and CosyVoice tokenizer EOS."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from model.probability.cosyvoice import CosyVoice2NextTokenPrior, CosyVoice2TextPrior


class Tokenizer:
    eos_token_id = 2

    def __call__(self, text, *, add_special_tokens, return_tensors):
        assert not add_special_tokens and return_tensors == 'pt'
        vocabulary = {'a': 3, 'b': 4, ' ': 5, '中': 6, '文': 7, '%': 2}
        return SimpleNamespace(input_ids=torch.tensor([[vocabulary[c] for c in text]]))


class TextPriorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        config = Qwen2Config(
            vocab_size=13, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            bos_token_id=0, eos_token_id=1, tie_word_embeddings=False,
        )
        self.model = Qwen2ForCausalLM(config).eval()
        self.tokenizer = Tokenizer()
        self.next_prior = CosyVoice2NextTokenPrior.__new__(CosyVoice2NextTokenPrior)
        self.next_prior._bind(self.model, self.tokenizer)
        self.prior = CosyVoice2TextPrior(self.next_prior)

    def test_sentence_equals_next_steps_with_eos(self):
        for text in ('', 'ab', 'a b', '中文'):
            with self.subTest(text=text):
                ids = self.tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids[0]
                targets = [*ids.tolist(), self.tokenizer.eos_token_id]
                expected = torch.stack([
                    self.next_prior.log_prob(value, text_prefix=ids[:i])
                    for i, value in enumerate(targets)
                ])
                actual = self.prior.log_probs(text)
                self.assertEqual(len(actual), len(ids) + 1)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(self.prior.log_prob(text), expected.sum())
                self.assertEqual(self.prior.log_prob(text).ndim, 0)
                self.assertFalse(actual.requires_grad)

    def test_empty_prefix_accepts_tokenizer_float_dtype(self):
        # Hugging Face represents an empty encoded input as a float tensor.
        actual = self.next_prior.log_prob(3, text_prefix=torch.empty(0))
        expected = self.next_prior.log_prob(3, text_prefix=torch.empty(0, dtype=torch.long))
        torch.testing.assert_close(actual, expected)

    def test_uses_text_head_and_tokenizer_eos(self):
        # Full Qwen forward is independent of the adapter's hidden-state path.
        logits = self.model(torch.tensor([[0, 3, 4]]), use_cache=False).logits[0]
        expected = torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([3, 4, 2]))
        torch.testing.assert_close(self.prior.log_probs('ab'), expected)
        self.assertNotEqual(self.model.config.eos_token_id, self.next_prior.eos_id)

    def test_next_distribution_is_normalized(self):
        for prefix in ([], [3, 4]):
            scores = torch.stack([
                self.next_prior.log_prob(i, text_prefix=torch.tensor(prefix, dtype=torch.long))
                for i in range(self.model.config.vocab_size)
            ])
            torch.testing.assert_close(scores.logsumexp(0), torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_future_text_does_not_affect_previous_probability(self):
        before = self.prior.log_probs('ab')
        after = self.prior.log_probs('a中')
        torch.testing.assert_close(before[0], after[0])
        self.assertFalse(torch.allclose(before[1:], after[1:]))

    def test_reuses_loaded_tts_weights(self):
        tts = SimpleNamespace(llm=SimpleNamespace(llm=SimpleNamespace(model=self.model)), tokenizer=self.tokenizer)
        shared = CosyVoice2NextTokenPrior.from_audio_given_text(tts)
        self.assertIs(shared.model, self.model)
        self.assertIs(shared.tokenizer, self.tokenizer)
        torch.testing.assert_close(CosyVoice2TextPrior(shared).log_prob('ab'), self.prior.log_prob('ab'))

    def test_rejects_invalid_or_terminated_history(self):
        for prefix in (torch.tensor([2]), torch.tensor([-1]), torch.tensor([13]),
                       torch.tensor([3.0]), torch.tensor([[3]])):
            with self.subTest(prefix=prefix):
                with self.assertRaises(ValueError):
                    self.next_prior.log_prob(3, text_prefix=prefix)
        for value in (-1, 13, True, 1.5):
            with self.assertRaises(ValueError):
                self.next_prior.log_prob(value, text_prefix=torch.empty(0, dtype=torch.long))
        with self.assertRaises(ValueError):
            self.prior.log_prob('a%b')

    def test_loads_only_qwen_checkpoint_parameters(self):
        tokenizer_module = ModuleType('cosyvoice.tokenizer.tokenizer')
        tokenizer_module.get_qwen_tokenizer = lambda *args: SimpleNamespace(tokenizer=self.tokenizer)
        with TemporaryDirectory(dir='.') as temporary:
            root = Path(temporary)
            self.model.config.save_pretrained(root / 'CosyVoice-BlankEN')
            weights = {'llm.model.' + key: value for key, value in self.model.state_dict().items()}
            weights['llm_decoder.weight'] = torch.ones(8, 16)
            torch.save(weights, root / 'llm.pt')
            with patch.dict('sys.modules', {'cosyvoice.tokenizer.tokenizer': tokenizer_module}):
                loaded = CosyVoice2NextTokenPrior(root, device='cpu')
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(loaded.model.state_dict()[key], value)
            self.assertFalse(any(t.is_meta for t in loaded.model.buffers()))
            torch.testing.assert_close(CosyVoice2TextPrior(loaded).log_probs('ab'), self.prior.log_probs('ab'))
            # Release mmap-backed weights before deleting the checkpoint on NFS.
            del loaded
            gc.collect()


if __name__ == '__main__':
    unittest.main()
