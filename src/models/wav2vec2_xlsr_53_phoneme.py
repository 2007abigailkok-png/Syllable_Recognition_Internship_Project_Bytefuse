
"""Multilingual Wav2Vec2 model fine-tuned to recognise IPA phonetic labels."""

import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForCTC

from .base import PhonemeModel

DEFAULT_CHECKPOINT = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


class Wav2Vec2XLSRPhoneme(PhonemeModel):

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        self.name = checkpoint.split("/")[-1]
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForCTC.from_pretrained(checkpoint).to(self.device).eval()

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:

        inputs = self.processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt"
        )

        input_values = inputs.input_values.to(self.device)

        logits = self.model(input_values).logits

        predicted_ids = torch.argmax(logits, dim=-1)

        transcription = self.processor.batch_decode(predicted_ids)[0]

        return transcription.split()
