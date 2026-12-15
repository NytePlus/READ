"""Qwen Omni transcription backend."""

import torch

from model.audio import Audio, audio_16k
from model.backends.models import ASRModel

OMNI_ASR_SYSTEM_PROMPT = "You are a speech recognition model."
OMNI_ENGLISH_ASR_PROMPT = "Transcribe the English audio into text without any punctuation marks."
OMNI_CHINESE_ASR_PROMPT = "请将这段中文语音转换为纯文本，去掉标点符号。"


class QwenOmniASR(ASRModel):
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Omni-3B",
        *,
        device: str = "cuda",
        revision: str | None = None,
        system_prompt: str = OMNI_ASR_SYSTEM_PROMPT,
        prompt: str = OMNI_ENGLISH_ASR_PROMPT,
        max_new_tokens: int = 512,
    ):
        super().__init__()
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        automatic = device == "auto"
        audio_only_cuda = device == "cuda-audio"
        cuda_devices = torch.cuda.device_count() if automatic else 0
        if automatic:
            target = torch.device("cuda" if cuda_devices else "cpu")
        else:
            target = torch.device("cuda" if audio_only_cuda else device)
        dtype = torch.float16 if target.type == "cuda" else torch.float32
        load_device = "cpu" if audio_only_cuda else str(target)
        model_placement = {"device_map": {"": load_device}}
        if cuda_devices:
            available = {
                index: max(0, torch.cuda.mem_get_info(index)[0] - 768 * 1024**2)
                for index in range(cuda_devices)
            }
            model_placement = {"device_map": "auto", "max_memory": {**available, "cpu": "24GiB"}}
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_name,
            revision=revision,
            torch_dtype=dtype,
            enable_audio_output=False,
            **model_placement,
        ).eval()
        if audio_only_cuda:
            from accelerate import cpu_offload

            # Keep the text decoder resident. Copy the audio encoder layers
            # to the GPU as they run, and leave the unused vision tower on CPU.
            self.model.thinker.model.to(target)
            self.model.thinker.lm_head.to(target)
            cpu_offload(self.model.thinker.audio_tower, execution_device=target)
        if cuda_devices and set(self.model.hf_device_map.values()) == {"cpu"}:
            # When no encoder shard fits the automatic placement budget, run one
            # layer at a time on a GPU with room for weights and activations.
            if torch.cuda.mem_get_info(0)[0] >= 2 * 1024**3:
                from accelerate import cpu_offload

                cpu_offload(self.model.thinker, execution_device=target)
        embedding_device = self.model.thinker.get_input_embeddings().weight.device
        self.input_device = target if embedding_device.type == "meta" else embedding_device
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name, revision=revision)
        self.system_prompt = system_prompt
        self.prompt = prompt
        self._build_template()
        self.max_new_tokens = max_new_tokens

    def _build_template(self):
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": (
                        self.system_prompt
                )}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": self.prompt},
                ],
            },
        ]
        self.template = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )

    def set_prompt(self, prompt: str):
        self.prompt = prompt
        self._build_template()

    @torch.inference_mode()
    def asr(self, audio: Audio, *, n_best: int = 1) -> list[str]:
        if n_best != 1:
            raise ValueError("The Qwen2.5-Omni adapter supports one transcript per utterance")
        waveform = audio_16k(audio).numpy()
        inputs = self.processor(
            text=self.template,
            audio=[waveform],
            audio_kwargs={
                "sampling_rate": 16000,
                "truncation": False,
                "max_length": len(waveform) + self.processor.feature_extractor.n_fft,
            },
            padding=True,
            return_tensors="pt",
        ).to(self.input_device).to(self.model.dtype)
        ids = self.model.generate(
            **inputs,
            return_audio=False,
            thinker_do_sample=False,
            thinker_max_new_tokens=self.max_new_tokens,
        )
        output = ids[:, inputs.input_ids.shape[1]:]
        transcript = self.processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return [transcript.strip()]
