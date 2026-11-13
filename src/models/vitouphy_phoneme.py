"""XLS-R (300M) fine-tuned on TIMIT for phoneme recognition.

https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-timit-phoneme

Despite the name, the model does NOT output TIMIT labels like "aa"/"hh": the
author already converted them to IPA tokens (vocab.json has "ɑ", "aɪ", "ʧ", ...).
Decoding glues the tokens together with no spaces ("bɑmɑnɑ"), so we split the
string back up by longest match against the model's own vocabulary, which keeps
two-character tokens like "aɪ" and "oʊ" in one piece.
"""

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .base import PhonemeModel

DEFAULT_CHECKPOINT = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"

# This model's spellings -> the symbols our dictionary/checker use
SYMBOL_FIXES = {"ʧ": "tʃ", "ʤ": "dʒ", "g": "ɡ"}


def split_by_vocab(text: str, tokens: set[str]) -> list[str]:
    """Split 'bɑmaɪ' into ['b', 'ɑ', 'm', 'aɪ'] using the longest known token at each step."""
    longest = max(map(len, tokens))
    phones, i = [], 0
    while i < len(text):
        if text[i].isspace() or text[i] == "|":
            i += 1
            continue
        for size in range(longest, 0, -1):
            piece = text[i:i + size]
            if piece in tokens:
                phones.append(piece)
                i += size
                break
        else:   # character not in vocab (shouldn't happen): keep it, the checker will flag it
            phones.append(text[i])
            i += 1
    return [SYMBOL_FIXES.get(p, p) for p in phones]


class Vitouphy(PhonemeModel):
    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        self.name = checkpoint.split("/")[-1]
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(self.device).eval()
        special = set(self.processor.tokenizer.all_special_tokens) | {"|", " "}
        self.tokens = {t for t in self.processor.tokenizer.get_vocab() if t not in special}

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits
        ids = logits.argmax(dim=-1)[0].cpu()
        text = self.processor.decode(ids)   # e.g. "bɑmɑnɑ"
        return split_by_vocab(text, self.tokens)
