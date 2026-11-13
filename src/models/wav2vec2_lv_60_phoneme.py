"""wav2vec2 fine-tuned to output IPA phonemes (espeak phoneme set)."""

import numpy as np
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2PhonemeCTCTokenizer

from .base import PhonemeModel

DEFAULT_CHECKPOINT = "facebook/wav2vec2-lv-60-espeak-cv-ft"


class Wav2Vec2Phoneme(PhonemeModel):
    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        self.name = checkpoint.split("/")[-1]
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(checkpoint)
        # do_phonemize=False: we only *decode* model output, so the espeak
        # system library (used to phonemize text) isn't needed here.
        self.tokenizer = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(checkpoint, do_phonemize=False)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(self.device).eval()

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:
        inputs = self.feature_extractor(audio, sampling_rate=sr, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits
        ids = logits.argmax(dim=-1)[0].cpu()
        text = self.tokenizer.decode(ids)  # phonemes separated by spaces
        return text.split()
