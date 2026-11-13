"""Allosaurus universal phone recogniser (https://github.com/xinjli/allosaurus).

Allosaurus recognises *phones* from ~2000 languages. Passing lang_id="eng"
restricts its output to the English phone inventory. It only accepts a file
path, so we write the audio to a temporary wav first.
"""

import os
import tempfile

import numpy as np
import soundfile as sf
from allosaurus.app import read_recognizer

from .base import PhonemeModel


class Allosaurus(PhonemeModel):
    def __init__(self, lang: str = "eng"):
        self.name = f"allosaurus-{lang}"
        self.lang = lang
        self.model = read_recognizer()   # first run downloads the model (~20 MB)

    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:
        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(temp_path, audio.astype(np.float32), sr)
            # NB: the argument is lang_id, not lang (lang= raises a TypeError)
            transcription = self.model.recognize(temp_path, lang_id=self.lang)
            return transcription.split()
        finally:
            os.unlink(temp_path)
