"""NeMo transcription backend."""

from pathlib import Path

import torch

from model.audio import Audio, audio_16k
from model.backends.models import ASRModel


class NeMoASR(ASRModel):
    def __init__(
        self, model_name: str = "nvidia/parakeet-tdt-0.6b-v2", *, device: str = "cuda"
    ):
        super().__init__()
        from nemo.collections.asr.models import ASRModel as NeMoModel

        if Path(model_name).suffix == ".nemo":
            self.model = NeMoModel.restore_from(model_name, map_location="cpu")
        else:
            self.model = NeMoModel.from_pretrained(model_name=model_name, map_location="cpu")
        self.fp16_encoder = device == "cuda-fp16"
        if self.fp16_encoder:
            # TDT decoding runs the transducer joint in FP32. Limit half precision
            # weights to the encoder, where most of the model memory is used.
            self.model.encoder.half()
        self.model.to("cuda" if self.fp16_encoder else device).eval()

    @torch.inference_mode()
    def asr(self, audio: Audio, *, n_best: int = 1) -> list[str]:
        if n_best != 1:
            raise ValueError("The NeMo adapter supports one transcript per utterance")
        waveform = audio_16k(audio).numpy()
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16_encoder):
            transcript = self.model.transcribe(
                [waveform], batch_size=1, num_workers=0, verbose=False
            )[0]
        return [(transcript if isinstance(transcript, str) else transcript.text).strip()]
