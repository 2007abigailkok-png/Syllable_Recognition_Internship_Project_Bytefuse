"""Correct sounds of a word according to the Lwazi South African English dictionary.

    Lwazi entry  ->  "banana   b @ n A n @"      (Lwazi phone symbols, no stress marks)
                 ->  b ə n ɑ n ə                  (mapped to the same IPA symbols the checker uses)
                 ->  [b ə] [n ɑ] [n ə]            (split into syllables)

The dictionary needs a (free) login to download, so it is NOT in the repo:
    https://taalmaterialen.ivdnt.org/download/tstc-lwazi-english-pronunciation-dictionary/
Put the zip (or the unzipped dictionary file) at LWAZI_PATH below.

FIRST RUN THIS to see the real file format and which symbols still need mapping:
    uv run python -m src.lwazi
"""

import re
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from src.phonemes import CONSONANTS, LEGAL_ONSETS, all_word_syllables

LWAZI_PATH = Path("data/Lwazi_English_Pronunciation_Dictionary_1.2/dict/english.dict")

# =====================================================================
# 1. SYMBOL MAP: Lwazi phone symbols -> the IPA symbols used by src.checker
# =====================================================================
# Exactly the 41 phones in dict/english.pho (plus "E", which the dictionary uses
# but english.pho omits). Lwazi uses X-SAMPA-style symbols.
SAMPA_TO_IPA = {
    # consonants
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ",
    "f": "f", "v": "v", "T": "θ", "D": "ð", "s": "s", "z": "z",
    "S": "ʃ", "Z": "ʒ", "h\\": "h",            # h\ = voiced glottal fricative -> plain h
    "m": "m", "n": "n", "N": "ŋ", "l": "l", "r\\": "ɹ", "j": "j", "w": "w",
    "tS": "tʃ", "d_0Z": "dʒ", "d0_Z": "dʒ",    # both spellings occur (dict vs .pho)
    # monophthongs
    "i": "ɪ",       # KIT  (e.g. "twixt")     -- short vowel
    "i:": "i",      # FLEECE
    "E": "ɛ",       # DRESS
    "{": "æ",       # TRAP
    "a": "ʌ",       # STRUT (e.g. "shun")
    "A:": "ɑ",      # BATH / PALM
    "Q": "ɒ",       # LOT
    "O:": "ɔ",      # THOUGHT
    "U": "ʊ",       # FOOT
    "u:": "u",      # GOOSE
    "3:": "ɜ",      # NURSE
    "@": "ə",       # schwa
    # diphthongs
    "@i": "eɪ",     # FACE (e.g. "a's", "aaron")
    "@u": "oʊ",     # GOAT
    "ai": "aɪ",     # PRICE
    "au": "aʊ",     # MOUTH
    "Oi": "ɔɪ",     # CHOICE
    "i@": "ɪə",     # NEAR
    "e@": "ɛə",     # SQUARE
    "u@": "ʊə",     # CURE
}
IPA_KNOWN = set(SAMPA_TO_IPA.values())
IGNORE_TOKENS = {"-", ".", "'", "ˈ", "ˌ"}      # stress/syllable markers, if the file has any

VOWEL_START = set("aeiouæɑɐɒɔəɛɜɪʊʌʉɨᵻɚɝ")   # keep in sync with src.checker


def is_vowel(symbol: str) -> bool:
    return bool(symbol) and symbol[0] in VOWEL_START


def to_ipa_symbol(token: str, unmapped: Counter | None = None) -> str:
    """One Lwazi symbol -> one IPA symbol. Unknown symbols are kept as they are
    (and counted in `unmapped`) so the checker treats them as 'other' rather than crashing."""
    for t in (token, token.rstrip(":")):               # "i:" -> "i" (length mark)
        if t in SAMPA_TO_IPA:
            return SAMPA_TO_IPA[t]
        if t in IPA_KNOWN:
            return t
    if unmapped is not None:
        unmapped[token] += 1
    return token


# =====================================================================
# 2. LOADING THE DICTIONARY FILE
# =====================================================================

def _parse_line(line: str) -> tuple[str, list[str]] | None:
    """'word<TAB>ph ph ph<TAB>1<TAB>0' -> (word, phones). The extra columns are ignored."""
    line = line.strip("\r\n")
    if not line.strip() or line.lstrip()[0] in "#;/":
        return None
    if "\t" in line:
        fields = line.split("\t")
        word, phone_str = fields[0], fields[1]     # fields[2:] = the "1 0" columns
    else:
        parts = line.split(None, 1)
        if len(parts) < 2:
            return None
        word, phone_str = parts
    word = re.sub(r"\(\d+\)$", "", word.strip()).lower()
    phones = [p for p in phone_str.split() if p not in IGNORE_TOKENS]
    return (word, phones) if word and phones else None


def _read_text(path: Path) -> tuple[str, str]:
    """Return (file name, text). Accepts the zip or an unzipped dictionary file."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            members = [i for i in z.infolist()
                       if not i.is_dir() and not i.filename.lower().endswith((".pdf", ".doc", ".docx", ".md"))
                       and "readme" not in i.filename.lower() and "licen" not in i.filename.lower()]
            if not members:
                raise FileNotFoundError(f"No dictionary file found inside {path}")
            main = [i for i in members if i.filename.endswith("english.dict")]
            biggest = main[0] if main else max(members, key=lambda i: i.file_size)
            raw = z.read(biggest)
            name = biggest.filename
    else:
        raw, name = path.read_bytes(), path.name
    try:
        return name, raw.decode("utf-8")
    except UnicodeDecodeError:
        return name, raw.decode("latin-1")


@cache
def load_lwazi(path: Path = LWAZI_PATH) -> dict[str, list[tuple[str, ...]]]:
    """word -> list of pronunciations (each a tuple of RAW Lwazi symbols)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Lwazi dictionary not found at {path}. Download it (login needed) from "
            "https://taalmaterialen.ivdnt.org/download/tstc-lwazi-english-pronunciation-dictionary/ "
            "and set LWAZI_PATH in src/lwazi.py")
    _, text = _read_text(path)
    entries: dict[str, list[tuple[str, ...]]] = {}
    for line in text.splitlines():
        parsed = _parse_line(line)
        if parsed:
            word, phones = parsed
            variants = entries.setdefault(word, [])
            if tuple(phones) not in variants:
                variants.append(tuple(phones))
    return entries


# =====================================================================
# 3. SYLLABLES (same "maximal onset" rule as src.phonemes, but on IPA symbols)
# =====================================================================

IPA_ONSETS = {tuple(CONSONANTS[p] for p in onset) for onset in LEGAL_ONSETS}


@dataclass
class LwaziSyllable:
    ipa: list[str]
    # Lwazi has no stress marks. lwazi_syllables() copies the stress pattern from CMU when it can;
    # otherwise syllabify_ipa() falls back to: weak = the vowel is schwa.
    stressed: bool


def syllabify_ipa(phones: list[str]) -> list[LwaziSyllable]:
    vowel_positions = [i for i, p in enumerate(phones) if is_vowel(p)]
    if not vowel_positions:
        return [LwaziSyllable(phones, True)]
    starts = [0]
    for prev_v, next_v in zip(vowel_positions, vowel_positions[1:]):
        cluster = phones[prev_v + 1 : next_v]
        split = len(cluster)
        for k in range(len(cluster) + 1):
            onset = tuple(cluster[k:])
            if not onset or onset in IPA_ONSETS:
                split = k
                break
        starts.append(prev_v + 1 + split)
    ends = starts[1:] + [len(phones)]
    out = []
    for s, e in zip(starts, ends):
        syl = phones[s:e]
        nucleus = next(p for p in syl if is_vowel(p))
        out.append(LwaziSyllable(syl, stressed=nucleus != "ə"))
    return out


def _cmu_stress_patterns(word: str) -> list[list[bool]]:
    """Stress pattern (one True/False per syllable) of every CMU pronunciation; [] if not in CMU."""
    try:
        return [[syl.stressed for syl in syls] for syls in all_word_syllables(word)]
    except KeyError:
        return []


def lwazi_syllables(word: str, path: Path = LWAZI_PATH,
                    borrow_stress: bool = True) -> list[list[LwaziSyllable]]:
    """Every Lwazi pronunciation of `word`, each split into syllables.

    Stress is borrowed from CMU: the first CMU pronunciation with the SAME number of
    syllables as the Lwazi one supplies the stressed/unstressed pattern. If the word is not
    in CMU or no CMU pronunciation has the same syllable count, the schwa rule is kept.
    """
    prons = load_lwazi(path).get(word.lower())
    if not prons:
        raise KeyError(f"'{word}' is not in the Lwazi dictionary")
    cmu_patterns = _cmu_stress_patterns(word) if borrow_stress else []
    out = []
    for pron in prons:
        syllables = syllabify_ipa([to_ipa_symbol(t) for t in pron])
        for pattern in cmu_patterns:
            if len(pattern) == len(syllables):
                for syl, stressed in zip(syllables, pattern):
                    syl.stressed = stressed
                break
        out.append(syllables)
    return out


# =====================================================================
# Inspect the file:  uv run python -m src.lwazi
# =====================================================================

def main() -> None:
    name, text = _read_text(LWAZI_PATH)
    print(f"File used: {name}\nFirst 8 raw lines:")
    for line in text.splitlines()[:8]:
        print(f"  {line!r}")

    entries = load_lwazi()
    print(f"\nParsed {len(entries)} words ({sum(len(v) for v in entries.values())} pronunciations)")
    for w in list(entries)[:5]:
        print(f"  {w:<12} {entries[w]}")

    freq = Counter(p for prons in entries.values() for pron in prons for p in pron)
    unmapped = Counter()
    print("\nSYMBOL  COUNT  -> IPA")
    for sym, n in freq.most_common():
        print(f"  {sym:<6} {n:>6}  -> {to_ipa_symbol(sym, unmapped)}")
    if unmapped:
        print("\nUNMAPPED (add these to SAMPA_TO_IPA):", ", ".join(unmapped))
    else:
        print("\nAll symbols mapped.")

    if len(sys.argv) > 1:
        for w in sys.argv[1:]:
            print(w, [[" ".join(s.ipa) for s in pron] for pron in lwazi_syllables(w)])


if __name__ == "__main__":
    main()
