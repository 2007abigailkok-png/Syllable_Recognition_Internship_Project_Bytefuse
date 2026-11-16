"""Audio loading helpers shared by all models."""

from math import gcd
from typing import BinaryIO

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16_000  # every model we evaluate expects 16 kHz mono audio
PAD_SECONDS = 0.3   # silence added before and after each clip (see note below)


def load_audio(path: str | BinaryIO, target_sr: int = TARGET_SR, pad_seconds: float = PAD_SECONDS) -> np.ndarray:
    """Load a WAV/FLAC file as float32 mono at `target_sr` Hz, padded with silence.

    `path` can also be an open binary file (e.g. BytesIO), so training can read
    clips straight out of the NCHLT zip without extracting them.

    Why pad: tested 2026-11-12 on synthetic clips. When speech starts or ends
    right at the edge of the file, the wav2vec2 model often drops the first or
    last sound (e.g. "banana" heard without its "b"). Adding 0.3 s of silence
    at each end recovered many of these. Applied to every model, so the
    comparison stays fair. Set pad_seconds=0 to turn it off.
    """
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # stereo -> mono
    if sr != target_sr:
        g = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    silence = np.zeros(int(pad_seconds * target_sr), dtype=np.float32)
    return np.concatenate([silence, audio, silence])
