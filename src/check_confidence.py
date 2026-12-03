"""Sanity checks for src/confidence.py.

    uv run python -m src.check_confidence                       # synthetic tests + 3 sample clips
    uv run python -m src.check_confidence data/recordings/a_rakow/*.wav   # + your own clips
"""

import sys
from pathlib import Path

import numpy as np

from src.confidence import ctc_phoneme_confidence

BLANK, SPF = 0, 0.02
CHARS = {0: "[PAD]", 1: "b", 2: "t", 3: "͡", 4: "ʃ", 5: "a", 6: "ɪ", 7: " ", 8: "ˌ"}


def fake_probs(frame_ids: list[int], p: float = 0.9) -> np.ndarray:
    """One row per frame: probability p on the given token, the rest shared out evenly."""
    probs = np.full((len(frame_ids), len(CHARS)), (1 - p) / (len(CHARS) - 1))
    probs[np.arange(len(frame_ids)), frame_ids] = p
    return probs


def phones(frame_ids: list[int]) -> list[str]:
    return [r["phoneme"] for r in ctc_phoneme_confidence(fake_probs(frame_ids), CHARS, BLANK, SPF)]


def synthetic_tests() -> None:
    # same token on neighbouring frames = ONE phoneme spanning both frames
    rows = ctc_phoneme_confidence(fake_probs([0, 1, 1, 1, 0]), CHARS, BLANK, SPF)
    assert [r["phoneme"] for r in rows] == ["b"]
    assert (rows[0]["start_frame"], rows[0]["end_frame"]) == (1, 4)
    assert abs(rows[0]["start"] - 0.02) < 1e-9 and abs(rows[0]["end"] - 0.08) < 1e-9
    # same token separated by a blank = TWO phonemes (the CTC double-letter rule)
    assert phones([1, 1, 0, 1]) == ["b", "b"]
    # no blank between them and no gap = merged, as in normal CTC decoding
    assert phones([1, 1, 1]) == ["b"]
    # blanks alone -> nothing
    assert phones([0, 0, 0]) == []
    # tie bar: t ͡ ʃ is ONE phoneme "tʃ" whose frames cover all three character tokens
    rows = ctc_phoneme_confidence(fake_probs([0, 2, 0, 3, 0, 4, 0]), CHARS, BLANK, SPF)
    assert [r["phoneme"] for r in rows] == ["tʃ"] and (rows[0]["start_frame"], rows[0]["end_frame"]) == (1, 6)
    # diphthong a + ɪ -> "aɪ"; stress mark and word space are not phonemes
    assert phones([5, 0, 6]) == ["aɪ"]
    assert phones([1, 0, 8, 0, 7, 0, 2]) == ["b", "t"]
    # confidence arithmetic: p = 0.9 everywhere, second best is 0.1/8 = 0.0125 -> margin 0.8875
    r = ctc_phoneme_confidence(fake_probs([1, 1]), CHARS, BLANK, SPF)[0]
    assert abs(r["confidence"] - 0.9) < 1e-9 and abs(r["margin"] - 0.8875) < 1e-9
    # time offset is subtracted and clamped at 0
    # token at frame 2 = [0.04, 0.06); minus 0.05 -> start clamped to 0, end 0.01
    r = ctc_phoneme_confidence(fake_probs([0, 0, 1]), CHARS, BLANK, SPF, time_offset=0.05)[0]
    assert abs(r["start"] - 0.0) < 1e-9 and abs(r["end"] - 0.01) < 1e-9
    print("synthetic tests: OK")


def split_ipa_unchanged() -> None:
    """The refactored split_ipa must behave like the original implementation."""
    from src.models.mrrubino_phoneme import DIPHTHONGS, DROP, TIE_BAR, split_ipa

    def original(text):
        chars = [c for c in text if c not in DROP and not c.isspace()]
        phones, i = [], 0
        while i < len(chars):
            c = chars[i]
            if i + 2 < len(chars) and chars[i + 1] == TIE_BAR:
                phones.append(c + chars[i + 2]); i += 3
            elif i + 1 < len(chars) and c + chars[i + 1] in DIPHTHONGS:
                phones.append(c + chars[i + 1]); i += 2
            elif c == TIE_BAR:
                i += 1
            else:
                phones.append(c); i += 1
        return phones

    rng = np.random.default_rng(0)
    alphabet = list("btʃaɪoʊeɔdʒ") + [TIE_BAR, " ", "ˌ"]
    for _ in range(20_000):
        s = "".join(rng.choice(alphabet, size=rng.integers(0, 12)))
        assert split_ipa(s) == original(s), s
    print("split_ipa unchanged vs original on 20,000 random strings: OK")


def real_clip_tests(files: list[str]) -> None:
    from src.audio import PAD_SECONDS, load_audio
    from src.models import load_model

    model = load_model("exp_hlr_lv60_base_full")
    n_phones = 0
    for path in files:
        audio = load_audio(path)
        dur = len(audio) / 16_000 - 2 * PAD_SECONDS
        rows = model.transcribe_with_confidence(audio, time_offset=PAD_SECONDS)
        assert [r["phoneme"] for r in rows] == model.transcribe(audio), f"{path}: differs from transcribe()"
        assert all(r["phoneme"].strip() and r["phoneme"] != "[PAD]" for r in rows), "blank/space leaked"
        for r in rows:
            assert 0 <= r["start"] < r["end"] <= dur + PAD_SECONDS, (path, r)
            assert 0 <= r["min_confidence"] <= r["confidence"] <= 1, (path, r)
            assert 0 <= r["margin"] <= 1, (path, r)
        for a, b in zip(rows, rows[1:]):
            assert a["end_frame"] <= b["start_frame"], f"{path}: overlapping/out-of-order phonemes"
        n_phones += len(rows)
    print(f"real clips: OK ({len(files)} files, {n_phones} phonemes; matches transcribe(), "
          f"timestamps ordered, probabilities in [0,1], no blanks)")


if __name__ == "__main__":
    synthetic_tests()
    split_ipa_unchanged()
    real_clip_tests(sys.argv[1:] or sorted(str(p) for p in Path("data/samples").glob("*.wav")))
