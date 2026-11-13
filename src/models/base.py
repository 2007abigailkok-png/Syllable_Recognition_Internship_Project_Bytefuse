"""Common interface every phoneme model wrapper implements.

Keeping one interface means evaluate.py can loop over models without caring
which library each one comes from.
"""

from abc import ABC, abstractmethod

import numpy as np


class PhonemeModel(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:
        """Return the phonemes heard in `audio`, as a list of IPA symbols."""
