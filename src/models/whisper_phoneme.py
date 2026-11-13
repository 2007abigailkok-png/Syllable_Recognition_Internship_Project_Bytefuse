
"""Whisper speech-to-text followed by CMUdict phoneme conversion.

This is an ASR + G2P baseline, not a direct phoneme recogniser.
"""

import re

import numpy as np
import whisper

from .base import PhonemeModel
from ..phonemes import pronunciations, to_ipa


DEFAULT_MODEL = "base"


class WhisperG2P(PhonemeModel):
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.name = f"whisper-{model_name}"
        self.model = whisper.load_model(model_name)

    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:
        if sr != 16_000:
            raise ValueError(
                f"Expected 16 kHz audio, received {sr} Hz. "
                "Use load_audio() first."
            )

        result = self.model.transcribe(
            audio.astype(np.float32),
            language="en",
            fp16=False,
            verbose=False,
        )

        words = re.findall(r"[a-z]+(?:'[a-z]+)?", result["text"].lower())

        phones = []
        unknown_words = []

        for word in words:
            try:
                arpabet = pronunciations(word)[0]
            except KeyError:
                unknown_words.append(word)
                continue

            phones.extend(to_ipa(phone) for phone in arpabet)

        if unknown_words:
            # Don't crash a whole evaluation run: a mispronounced word often comes
            # back as a non-word (e.g. "bamana"). Its sounds are simply missing,
            # so the checker will flag it - which is the honest outcome.
            unknown = ", ".join(sorted(set(unknown_words)))
            print(f"  [whisper] not in CMUdict, skipped: {unknown}")

        return phones
