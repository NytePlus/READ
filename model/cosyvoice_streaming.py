"""CosyVoice2 next-frame probabilities under a fixed N/M chunk schedule."""

import torch
from torch import Tensor

from model.cosyvoice_backend import CosyVoice2AudioGivenText
from model.models import NextFrameGivenText


class CosyVoice2NextFrameGivenText(NextFrameGivenText):
    """p(y_t | y_<t, x_<=kN), (k-1)M < t <= kM.

    Uses CosyVoice2's interleaved text/speech input layout. Chunk changes
    are scheduled, so fill/control symbols are not random audio outcomes.
    EOS is allowed only after the explicit text end marker is visible.
    """

    def __init__(
        self,
        audio_given_text: CosyVoice2AudioGivenText,
        *,
        text_chunk_size: int | None = None,
        audio_chunk_size: int | None = None,
    ):
        self.llm = audio_given_text.llm
        self.tokenizer = audio_given_text.tokenizer
        self.text_chunk_size = self.llm.mix_ratio[0] if text_chunk_size is None else text_chunk_size
        self.audio_chunk_size = self.llm.mix_ratio[1] if audio_chunk_size is None else audio_chunk_size
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
               for n in (self.text_chunk_size, self.audio_chunk_size)):
            raise ValueError('Chunk lengths N and M must be positive integers')
        self.text_end_id = self.tokenizer.eos_token_id
        self.eos_id = self.llm.speech_token_size
        if self.text_end_id is None:
            raise ValueError('The tokenizer must define an explicit text end marker')

    @staticmethod
    def _check_ids(ids: Tensor, size: int):
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError('Expected 1-D integer IDs')
        if torch.any((ids < 0) | (ids >= size)):
            raise ValueError('ID is outside the vocabulary')

    def _context(self, audio_prefix: Tensor, text_prefix: Tensor) -> tuple[Tensor, bool]:
        backbone = self.llm.llm.model.model
        n, m = self.text_chunk_size, self.audio_chunk_size
        self._check_ids(audio_prefix, self.eos_id)
        k = len(audio_prefix) // m + 1
        self._check_ids(text_prefix, backbone.embed_tokens.num_embeddings)
        ended = len(text_prefix) > 0 and int(text_prefix[-1]) == self.text_end_id
        if torch.any(text_prefix[:-1] == self.text_end_id):
            raise ValueError('Text end marker must be last')
        if len(text_prefix) > k * n or (not ended and len(text_prefix) != k * n):
            raise ValueError('Supply exactly k*N text IDs, or a shorter explicitly ended text')
        device = backbone.embed_tokens.weight.device
        text = text_prefix.to(device=device, dtype=torch.long)
        audio = audio_prefix.to(device=device, dtype=torch.long)
        special = self.llm.llm_embedding.weight
        pieces = [special[self.llm.sos_eos].view(1, 1, -1)]
        for block in range(k):
            chunk = text[block * n:(block + 1) * n]
            if len(chunk) and int(chunk[-1]) == self.text_end_id:
                pieces.append(backbone.embed_tokens(chunk[:-1].unsqueeze(0)))
                pieces.append(special[self.llm.task_id].view(1, 1, -1))
                pieces.append(self.llm.speech_embedding(audio[block * m:].unsqueeze(0)))
                break
            pieces.append(backbone.embed_tokens(chunk.unsqueeze(0)))
            pieces.append(self.llm.speech_embedding(audio[block * m:(block + 1) * m].unsqueeze(0)))
        return torch.cat(pieces, dim=1), ended

    @torch.inference_mode()
    def log_prob(
        self, value: Tensor, *, audio_prefix: Tensor, text_prefix: Tensor
    ) -> Tensor:
        """log p(y_t | y_<t, x_<=kN), over speech IDs and audio EOS."""
        if value.ndim != 0 or value.dtype not in (torch.int32, torch.int64):
            raise ValueError('Expected a scalar integer audio observation')
        index = int(value)
        if not 0 <= index <= self.eos_id:
            raise ValueError('Expected a speech ID or audio EOS')
        inputs, ended = self._context(audio_prefix, text_prefix)
        hidden = self.llm.llm.model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        # Condition on the fixed schedule: no spontaneous fill/control event.
        logits = self.llm.llm_decoder(hidden)[:, :self.eos_id + 1].float()
        if not ended:
            logits[:, self.eos_id] = -torch.inf
        return logits.log_softmax(dim=-1)[0, index].cpu()

    def log_probs(self, audio: Tensor, *, text: Tensor) -> Tensor:
        """One conditional term per supplied audio ID; append EOS explicitly."""
        self._check_ids(audio, self.eos_id + 1)
        self._check_ids(text, self.llm.llm.model.model.embed_tokens.num_embeddings)
        if torch.any(text[:-1] == self.text_end_id):
            raise ValueError('Text end marker must be last')
        if len(audio) == 0:
            raise ValueError('Expected a nonempty audio sequence')
        if torch.any(audio[:-1] == self.eos_id):
            raise ValueError('Audio EOS must be last')
        n, m = self.text_chunk_size, self.audio_chunk_size
        return torch.stack([
            self.log_prob(
                audio[t], audio_prefix=audio[:t], text_prefix=text[:(t // m + 1) * n]
            )
            for t in range(len(audio))
        ])
