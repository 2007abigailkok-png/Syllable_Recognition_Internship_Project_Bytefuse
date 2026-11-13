
"""Vitouphy XLS-R model fine-tuned for TIMIT phoneme recognition."""

import numpy as np
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

from .base import PhonemeModel

DEFAULT_CHECKPOINT = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"


# TIMIT phoneme labels -> IPA.
# TIMIT includes some silence and closure labels, which we discard.
TIMIT_TO_IPA = {
    "aa": "ɑ", "ae": "æ", "ah": "ʌ", "ao": "ɔ",
    "aw": "aʊ", "ax": "ə", "ax-h": "ə",
    "ay": "aɪ", "b": "b", "ch": "tʃ",
    "d": "d", "dh": "ð", "dx": "ɾ",
    "eh": "ɛ", "er": "ɝ", "ey": "eɪ",
    "f": "f", "g": "ɡ", "hh": "h",
    "hv": "ɦ", "ih": "ɪ", "ix": "ɨ",
    "iy": "i", "jh": "dʒ", "k": "k",
    "l": "l", "m": "m", "n": "n",
    "ng": "ŋ", "ow": "oʊ", "oy": "ɔɪ",
    "p": "p", "r": "ɹ", "s": "s",
    "sh": "ʃ", "t": "t", "th": "θ",
    "uh": "ʊ", "uw": "u", "ux": "ʉ",
    "v": "v", "w": "w", "y": "j",
    "z": "z", "zh": "ʒ",
}

SILENCE = {
    "bcl", "dcl", "gcl", "kcl", "pcl",
    "tcl", "epi", "pau", "sil", "q",
}


class Vitouphy(PhonemeModel):

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        self.name = checkpoint.split("/")[-1]
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(self.device).eval()

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:

        inputs = self.processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)

        transcription = self.processor.batch_decode(predicted_ids)[0]

        phones = []
        for token in transcription.lower().split():
            if token in SILENCE:
                continue
            if token not in TIMIT_TO_IPA:
                raise ValueError(f"Unrecognised TIMIT phoneme: {token!r}")
            phones.append(TIMIT_TO_IPA[token])

        return phones
