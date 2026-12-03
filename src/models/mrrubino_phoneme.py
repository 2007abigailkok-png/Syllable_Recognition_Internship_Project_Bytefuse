"""XLSR-53 fine-tuned on L2-ARCTIC (non-native English speakers), IPA output.

https://huggingface.co/mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme

Unlike the other wav2vec2 models, this one predicts IPA *characters*, not
phonemes, and uses a space only between WORDS. So "banana" comes out as one
string like "bʌnænʌ", and "chair" as "t͡ʃɛɹ". We have to split that string
back into phonemes ourselves:
  - tie bar  t͡ʃ -> "tʃ", d͡ʒ -> "dʒ"   (two letters, one sound)
  - diphthongs a+ɪ -> "aɪ", e+ɪ -> "eɪ", ...  (two letters, one vowel)
  - drop the secondary-stress mark ˌ
Known limitation: two vowels that really are separate sounds and happen to look
like a diphthong (e.g. "drawing" ɔ+ɪ) get merged. This is rare in our word list.

The training labels came from ARPAbet, so this model never outputs schwa "ə":
unstressed vowels come out as "ʌ" (ARPAbet AH). The checker's lenient vowel
mode treats ə/ʌ as the same, so use lenient mode for fair comparisons.
"""

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .base import PhonemeModel

DEFAULT_CHECKPOINT = "mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme"

TIE_BAR = "͡"            # the arc in t͡ʃ
DROP = {"ˌ", "ˈ"}             # stress marks: not sounds
DIPHTHONGS = {"aɪ", "aʊ", "eɪ", "oʊ", "ɔɪ"}


def split_ipa_spans(text: list[str] | str) -> list[tuple[str, int, int]]:
    """Like split_ipa, but also say which input characters each phoneme came from.

    Returns (phoneme, first_index, last_index) triples, where the indices point into the
    ORIGINAL `text` (before stress marks and spaces are dropped), both inclusive. Used by
    src/confidence.py to map phonemes back to CTC frames.
    """
    kept = [(i, c) for i, c in enumerate(text) if c not in DROP and not c.isspace()]
    chars = [c for _, c in kept]
    spans: list[tuple[str, int, int]] = []
    i = 0
    while i < len(chars):
        c = chars[i]
        if i + 2 < len(chars) and chars[i + 1] == TIE_BAR:   # t͡ʃ, d͡ʒ
            spans.append((c + chars[i + 2], kept[i][0], kept[i + 2][0]))
            i += 3
        elif i + 1 < len(chars) and c + chars[i + 1] in DIPHTHONGS:
            spans.append((c + chars[i + 1], kept[i][0], kept[i + 1][0]))
            i += 2
        elif c == TIE_BAR:                                    # stray tie bar at the end
            i += 1
        else:
            spans.append((c, kept[i][0], kept[i][0]))
            i += 1
    return spans


def split_ipa(text: str) -> list[str]:
    """Split a run of IPA characters into phonemes, e.g. 't͡ʃeɪs' -> ['tʃ', 'eɪ', 's']."""
    return [phone for phone, _, _ in split_ipa_spans(text)]


class MrRubino(PhonemeModel):
    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        self.name = checkpoint.split("/")[-1]
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(self.device).eval()

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sr: int = 16_000) -> list[str]:
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits
        ids = logits.argmax(dim=-1)[0].cpu()
        text = self.processor.decode(ids)   # e.g. "bʌnænʌ"
        return split_ipa(text)

    @torch.inference_mode()
    def transcribe_with_confidence(self, audio: np.ndarray, sr: int = 16_000,
                                   time_offset: float = 0.0) -> list[dict]:
        """Same greedy phonemes as transcribe(), plus timestamps and confidence for each.

        `time_offset` is the seconds of silence load_audio() added at the start, subtracted
        from the timestamps so they refer to the original recording. See src/confidence.py
        for exactly what the numbers mean (and don't mean).
        """
        from ..confidence import ctc_phoneme_confidence   # lazy: confidence.py imports this module
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits[0]   # (frames, vocab)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        id_to_char = {i: t for t, i in self.processor.tokenizer.get_vocab().items()}
        seconds_per_frame = self.model.config.inputs_to_logits_ratio / sr    # 320 / 16000 = 20 ms
        return ctc_phoneme_confidence(probs, id_to_char, self.processor.tokenizer.pad_token_id,
                                      seconds_per_frame, time_offset)
