"""Work out the CORRECT sounds of a word, split into syllables.

    banana -> B AH0 N AE1 N AH0          (dictionary lookup, ARPAbet symbols)
           -> [B AH0] [N AE1] [N AH0]    (split into syllables)
           -> [b ə] [n æ] [n ə]          (converted to IPA, the symbols the model outputs)

Run from the project root to process the whole word list:
    uv run python -m src.phonemes
"""

import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cmudict

WORDS_PATH = Path("data/words.txt")
OUTPUT_PATH = Path("data/word_syllables.csv")

# ARPAbet -> IPA. Vowels (the symbols that carry a stress digit) are the
# centre of every syllable, so counting vowels = counting syllables.
VOWELS = {
    "AA": "ɑ", "AE": "æ", "AH": "ə", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "EH": "ɛ", "ER": "ɚ", "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ",
    "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
}
CONSONANTS = {
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}

# Consonant clusters that English allows at the START of a syllable.
# Used to decide where to split consonants between two vowels.
LEGAL_ONSETS = {
    *[(c,) for c in CONSONANTS if c != "NG"],  # any single consonant except "ng"
    ("P", "R"), ("P", "L"), ("B", "R"), ("B", "L"), ("T", "R"), ("D", "R"),
    ("K", "R"), ("K", "L"), ("G", "R"), ("G", "L"), ("F", "R"), ("F", "L"),
    ("TH", "R"), ("SH", "R"), ("S", "P"), ("S", "T"), ("S", "K"), ("S", "M"),
    ("S", "N"), ("S", "L"), ("S", "W"), ("T", "W"), ("D", "W"), ("K", "W"),
    ("G", "W"), ("P", "Y"), ("B", "Y"), ("K", "Y"), ("F", "Y"), ("M", "Y"),
    ("HH", "Y"), ("V", "Y"),
    ("S", "P", "R"), ("S", "P", "L"), ("S", "T", "R"), ("S", "K", "R"),
    ("S", "K", "W"), ("S", "K", "Y"), ("S", "P", "Y"),
}


@dataclass
class Syllable:
    arpabet: list[str]  # e.g. ["N", "AE1"]
    stressed: bool      # True for the strong syllable(s) of the word

    @property
    def ipa(self) -> list[str]:
        return [to_ipa(p) for p in self.arpabet]


def is_vowel(phone: str) -> bool:
    return phone[-1].isdigit()


def to_ipa(phone: str) -> str:
    base = phone.rstrip("012")
    if base in VOWELS:
        # Stressed "AH" is the vowel in "up" (ʌ), unstressed is the weak "uh" (ə).
        if base == "AH" and phone.endswith("1"):
            return "ʌ"
        return VOWELS[base]
    return CONSONANTS[base]


@cache
def _dictionary() -> dict:
    return cmudict.dict()


def pronunciations(word: str) -> list[list[str]]:
    """All dictionary pronunciations of `word` (some words have more than one)."""
    prons = _dictionary().get(word.lower())
    if not prons:
        raise KeyError(f"'{word}' is not in the pronunciation dictionary (check the spelling)")
    return prons


def syllabify(phones: list[str]) -> list[Syllable]:
    """Split a list of ARPAbet phones into syllables.

    Rule ("maximal onset"): consonants between two vowels go to the NEXT
    syllable, as many as English allows at the start of a syllable;
    the rest stay with the previous syllable.
    """
    vowel_positions = [i for i, p in enumerate(phones) if is_vowel(p)]
    # Each syllable boundary falls somewhere in the consonants between two vowels.
    starts = [0]
    for prev_v, next_v in zip(vowel_positions, vowel_positions[1:]):
        cluster = phones[prev_v + 1 : next_v]
        split = len(cluster)  # default: all consonants stay with the previous syllable
        for k in range(len(cluster) + 1):  # try giving the next syllable as many as possible
            onset = tuple(p.rstrip("012") for p in cluster[k:])
            if not onset or onset in LEGAL_ONSETS:
                split = k
                break
        starts.append(prev_v + 1 + split)
    ends = starts[1:] + [len(phones)]
    return [
        Syllable(phones[s:e], stressed=any(p.endswith(("1", '2')) for p in phones[s:e]))
        for s, e in zip(starts, ends)
    ]

def all_word_syllables(word: str) -> list[list[Syllable]]:
    """Every dictionary pronunciation of `word`, each split into syllables."""
    return [syllabify(p) for p in pronunciations(word)]

def word_syllables(word: str) -> list[Syllable]:
    """Correct syllables for `word`, using its first (most common) dictionary pronunciation."""
    return syllabify(pronunciations(word)[0])


def load_words(path: Path = WORDS_PATH) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip().lower() for line in lines if line.strip() and not line.startswith("#")]


def main() -> None:
    rows = []
    for word in load_words():
        sylls = word_syllables(word)
        ipa = " · ".join(" ".join(s.ipa) for s in sylls)
        print(f"{word:<12} {len(sylls)}  {ipa}")
        rows.append({
            "word": word,
            "n_syllables": len(sylls),
            "syllables_ipa": " | ".join(" ".join(s.ipa) for s in sylls),
            "syllables_arpabet": " | ".join(" ".join(s.arpabet) for s in sylls),
            "other_pronunciations": len(pronunciations(word)) - 1,
        })
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} words to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
