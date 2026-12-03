"""The checker: compare what a model HEARD with what the word SHOULD sound like,
find the differences, say which syllables are wrong, and name the error types.

    heard ─► 1. CLEAN ─► 2. LINE UP ─► 3. NAME ─► wrong syllables + error types
    correct ┘

Which pronunciations count as "correct" is chosen with `dictionary`:
    "both"  : CMU (American) OR Lwazi (South African) is accepted  [default]
    "cmu"   : only CMU pronunciations are accepted
    "lwazi" : only Lwazi pronunciations are accepted
The heard sounds are compared with every accepted pronunciation and the CLOSEST one wins.

Usage from other code:
    from src.checker import check
    result = check("banana", ["n", "æ", "n", "ə"], dictionary="lwazi")
    result.wrong_syllables   # [1]
    result.error_types       # {"weak_syllable_deletion"}
    result.matching_sources  # which dictionary(ies) the closest pronunciation came from

Run directly to print the cleaning rules and a few worked examples:
    uv run python -m src.checker
"""

import re
from dataclasses import dataclass, field

from src.lwazi import lwazi_syllables
from src.phonemes import all_word_syllables

DICTIONARIES = ("both", "cmu", "lwazi")

# =====================================================================
# 1. CLEANING (applied to BOTH the correct and the heard sounds)
# =====================================================================

# Symbols to translate into our shared set. A list means "split into several".
SYMBOL_MAP = {
    # plain-letter spellings of English sounds
    "g": "ɡ", "r": "ɹ", "ɫ": "l",
    "ɾ": "t",                              # US "flap" t, as in butter/water
    # Mandarin-style sounds the multilingual model sometimes outputs -> closest English
    "th": "t", "kh": "k", "ph": "p",       # aspirated stops
    "ts.h": "tʃ", "ts.": "tʃ", "tɕh": "tʃ", "tɕ": "tʃ", "dʑ": "dʒ",
    "ɕ": "ʃ", "s.": "ʃ", "ʂ": "ʃ", "z.": "ʒ", "ʐ": "ʒ",
    "ts": ["t", "s"], "tsh": ["t", "s"], "dz": ["d", "z"],
    # "syllabic" consonants written as one symbol, e.g. pencil = p ɛ n s əl
    "əl": ["ə", "l"], "ən": ["ə", "n"], "əm": ["ə", "m"],
    # two-letter vowel (diphthong) spellings -> one symbol each
    "ai": "aɪ", "ɑɪ": "aɪ", "au": "aʊ", "ɑu": "aʊ", "ɑʊ": "aʊ",
    "ei": "eɪ", "ou": "oʊ", "əʊ": "oʊ", "ɔu": "oʊ", "oi": "ɔɪ",
    # r-coloured vowels and non-rhotic (no "r") vowel spellings
    "ɚ": "ə", "ɝ": "ə", "əɜ": "ə",
    "ɪə": "i", "iə": "i",                  # non-rhotic "ear"
    "eə": "ɛ", "ɛə": "ɛ",                  # non-rhotic "air"
}

DROP = {"ʔ", ""}                           # glottal stop: not a separate English sound

# Lenient mode: vowels that differ mainly by ACCENT count as the same.
VOWEL_GROUPS = {
    "a": ["æ", "a", "ɑ"],
    "ə": ["ə", "ʌ", "ɜ", "ɐ"],
    "ɛ": ["ɛ", "e"],
    "ɪ": ["ɪ", "ɨ", "ᵻ"],
    "ɔ": ["ɔ", "ɒ"],
    "u": ["u", "ʉ"],
    "oʊ": ["oʊ", "o"],
}
GROUP_OF = {v: name for name, members in VOWEL_GROUPS.items() for v in members}

VOWEL_START = set("aeiouæɑɐɒɔəɛɜɪʊʌʉɨᵻɚɝ")


def is_vowel(symbol: str) -> bool:
    return bool(symbol) and symbol[0] in VOWEL_START


def clean_symbol(token: str) -> list[str]:
    """Clean one symbol from a model or the dictionary. May return 0, 1 or 2 symbols."""
    t = re.sub(r"\d+$", "", token)                         # tone marks: a5 -> a
    t = t.replace("ː", "").replace("ˑ", "").replace("ʰ", "")  # length/aspiration marks
    if t in DROP:
        return []
    t = SYMBOL_MAP.get(t, t)
    return t if isinstance(t, list) else [t]


def drop_coda_r(symbols: list[str]) -> list[int]:
    """Non-rhotic accents: an 'r' NOT followed by a vowel is silent.
    Returns the positions to KEEP."""
    keep = []
    for i, s in enumerate(symbols):
        next_is_vowel = i + 1 < len(symbols) and is_vowel(symbols[i + 1])
        if s == "ɹ" and not next_is_vowel:
            continue
        keep.append(i)
    return keep


# =====================================================================
# 2. LINING UP (edit distance)
# =====================================================================

def substitution_cost(a: str, b: str) -> float:
    if a == b:
        return 0
    if is_vowel(a) != is_vowel(b):
        return 3   # swapping a vowel for a consonant: so expensive it's never chosen
    return 1


def align(expected: list[str], heard: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Cheapest way to turn `expected` into `heard`.
    Returns steps: ("match"|"sub", i, j), ("del", i, None) or ("ins", None, j)."""
    n, m = len(expected), len(heard)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + substitution_cost(expected[i - 1], heard[j - 1]),
                cost[i - 1][j] + 1,   # delete expected[i-1]
                cost[i][j - 1] + 1,   # insert heard[j-1]
            )
    # Walk back from the end to recover the steps (prefer match/sub, then delete, then insert)
    steps, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + substitution_cost(expected[i - 1], heard[j - 1]):
            steps.append(("match" if expected[i - 1] == heard[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            steps.append(("del", i - 1, None))
            i -= 1
        else:
            steps.append(("ins", None, j - 1))
            j -= 1
    return steps[::-1]


# =====================================================================
# 3. NAMING (sound features -> error types)
# =====================================================================

# consonant: (place, manner, voiced)
CONSONANTS = {
    "p": ("labial", "stop", False), "b": ("labial", "stop", True), "m": ("labial", "nasal", True),
    "f": ("labial", "fricative", False), "v": ("labial", "fricative", True), "w": ("labial", "glide", True),
    "θ": ("dental", "fricative", False), "ð": ("dental", "fricative", True),
    "t": ("alveolar", "stop", False), "d": ("alveolar", "stop", True), "n": ("alveolar", "nasal", True),
    "s": ("alveolar", "fricative", False), "z": ("alveolar", "fricative", True),
    "l": ("alveolar", "liquid", True), "ɹ": ("alveolar", "liquid", True),
    "ʃ": ("palatal", "fricative", False), "ʒ": ("palatal", "fricative", True),
    "tʃ": ("palatal", "affricate", False), "dʒ": ("palatal", "affricate", True), "j": ("palatal", "glide", True),
    "k": ("velar", "stop", False), "ɡ": ("velar", "stop", True), "ŋ": ("velar", "nasal", True),
    "h": ("glottal", "fricative", False),
}
FRONT = {"labial", "dental", "alveolar"}

# Differences that don't fit any of the 18 error types
OTHER_TYPES = {"other_substitution", "other_deletion", "insertion"}


def name_substitution(x: str, y: str, other_consonants: list[str]) -> list[str]:
    """Error types for 'expected x was heard as y'.
    other_consonants = the word's other consonants (for the assimilation rules)."""
    if is_vowel(x) and is_vowel(y):
        return ["vowel_error"]
    if x not in CONSONANTS or y not in CONSONANTS:
        return ["other_substitution"]
    (px, mx, vx), (py, my, vy) = CONSONANTS[x], CONSONANTS[y]
    others = [CONSONANTS[c] for c in other_consonants if c in CONSONANTS]
    types = []
    if px in FRONT and py == "velar":
        types.append("backing")
    if px == "velar" and py in FRONT:
        types.append("fronting")
    if py == "velar" and px != "velar" and any(o[0] == "velar" for o in others):
        types.append("velar_assimilation")
    if my == "nasal" and mx != "nasal" and any(o[1] == "nasal" for o in others):
        types.append("nasal_assimilation")
    if mx in ("fricative", "affricate") and my == "stop":
        types.append("stopping")
    if my == "affricate" and mx != "affricate":
        types.append("affrication")
    if mx == "affricate" and my != "affricate":
        types.append("deaffrication")
    if mx == "liquid" and my == "glide":
        types.append("gliding")
    if py == "alveolar" and px != "alveolar":
        types.append("alveolarization")
    if px == "palatal" and py != "palatal":
        types.append("depalatalization")
    if py == "labial" and px != "labial":
        types.append("labialization")
    if px == py and mx == my and vx != vy:
        types.append("voicing_error")
    return types or ["other_substitution"]


def name_deletion(i: int, expected: list[str]) -> list[str]:
    """Error types for 'expected[i] was left out' (weak syllables handled separately)."""
    x = expected[i]
    if is_vowel(x):
        return ["other_deletion"]
    prev_is_consonant = i > 0 and not is_vowel(expected[i - 1])
    next_is_consonant = i + 1 < len(expected) and not is_vowel(expected[i + 1])
    if prev_is_consonant or next_is_consonant:
        return ["cluster_reduction"]
    if i == len(expected) - 1:
        return ["final_consonant_deletion"]
    return ["other_deletion"]


# =====================================================================
# 4. WHICH PRONUNCIATIONS ARE ACCEPTED
# =====================================================================

def accepted_pronunciations(word: str, dictionary: str = "both") -> list[tuple[str, list]]:
    """All accepted pronunciations of `word` as (source, syllables) pairs.
    In "both" mode a word missing from one dictionary is still checked against the other;
    it is only an error if no accepted dictionary knows the word."""
    if dictionary not in DICTIONARIES:
        raise ValueError(f"dictionary must be one of {DICTIONARIES}, not {dictionary!r}")
    accepted, problems = [], []
    if dictionary in ("both", "cmu"):
        try:
            accepted += [("cmu", syl) for syl in all_word_syllables(word)]
        except KeyError as e:
            problems.append(str(e))
    if dictionary in ("both", "lwazi"):
        try:
            accepted += [("lwazi", syl) for syl in lwazi_syllables(word)]
        except KeyError as e:
            problems.append(str(e))
    if not accepted:
        raise KeyError("; ".join(problems))
    return accepted


# =====================================================================
# Putting it together
# =====================================================================

@dataclass
class Difference:
    kind: str                # "sub", "del" or "ins"
    expected: str | None     # the correct sound (None for insertions)
    heard: str | None        # what was heard (None for deletions)
    syllable: int            # which syllable of the target word (1 = first)
    error_types: list[str]

    def __str__(self) -> str:
        change = {"sub": f"{self.expected}→{self.heard}", "del": f"{self.expected}→∅",
                  "ins": f"∅→{self.heard}"}[self.kind]
        return f"syl{self.syllable} {change} [{','.join(self.error_types)}]"


@dataclass
class CheckResult:
    expected: list[str]                     # cleaned correct sounds (of the closest accepted pronunciation)
    heard: list[str]                        # cleaned heard sounds
    syllable_count: int
    differences: list[Difference] = field(default_factory=list)
    source: str = ""                        # dictionary of the closest pronunciation: "cmu" or "lwazi"
    matching_sources: list[str] = field(default_factory=list)  # every dictionary that is equally close
    expected_syllables: list[int] = field(default_factory=list)

    @property
    def wrong_syllables(self) -> list[int]:
        return sorted({d.syllable for d in self.differences})

    @property
    def error_types(self) -> set[str]:
        return {t for d in self.differences for t in d.error_types}


def _compare(syllables: list, heard_tokens: list[str], strict: bool) -> CheckResult:
    """Compare the heard sounds with ONE pronunciation (a list of syllables)."""
    # --- 1. clean both sides ---
    exp_raw, exp_syl = [], []
    for k, syl in enumerate(syllables, start=1):
        for p in syl.ipa:
            for c in clean_symbol(p):
                exp_raw.append(c)
                exp_syl.append(k)
    keep = drop_coda_r(exp_raw)
    expected = [exp_raw[i] for i in keep]
    expected_syl = [exp_syl[i] for i in keep]

    heard_raw = [c for tok in heard_tokens for c in clean_symbol(tok)]
    heard = [heard_raw[i] for i in drop_coda_r(heard_raw)]

    def compare_form(s: str) -> str:
        return s if strict else GROUP_OF.get(s, s)

    # --- 2. line up (using the lenient/strict comparison form) ---
    steps = align([compare_form(s) for s in expected], [compare_form(s) for s in heard])

    # Weak syllable deletion: an UNSTRESSED syllable whose vowel was deleted
    deleted = {i for kind, i, _ in steps if kind == "del"}
    weak_deleted = {
        expected_syl[i] for i in deleted
        if is_vowel(expected[i]) and len(syllables) > 1 and not syllables[expected_syl[i] - 1].stressed
    }

    # --- 3. name each difference ---
    result = CheckResult(
        expected=expected,
        heard=heard,
        syllable_count=len(syllables),
        expected_syllables=expected_syl,
    )
    last_syl = 1
    for kind, i, j in steps:
        if i is not None:
            last_syl = expected_syl[i]
        if kind == "match":
            continue
        if kind == "sub":
            others = [c for k, c in enumerate(expected) if k != i and not is_vowel(c)]
            types = name_substitution(expected[i], heard[j], others)
            result.differences.append(Difference("sub", expected[i], heard[j], expected_syl[i], types))
        elif kind == "del":
            syl = expected_syl[i]
            types = ["weak_syllable_deletion"] if syl in weak_deleted else name_deletion(i, expected)
            result.differences.append(Difference("del", expected[i], None, syl, types))
        else:  # insertion: belongs to the syllable we were in
            result.differences.append(Difference("ins", None, heard[j], last_syl, ["insertion"]))
    return result


def _score(r: CheckResult) -> tuple[int, int]:
    """Lower is closer: fewest differences, then fewest wrong syllables."""
    return (len(r.differences), len(r.wrong_syllables))


def check(word: str, heard_tokens: list[str], strict: bool = False,
          dictionary: str = "both") -> CheckResult:
    """Compare the heard sounds with the accepted pronunciations of `word`.

    strict=False: vowels differing only by accent count as the same (default).
    strict=True:  every vowel symbol must match exactly.
    dictionary:   "both" (CMU or Lwazi accepted), "cmu" (CMU only), "lwazi" (Lwazi only).

    The result describes the CLOSEST accepted pronunciation; `source` says which
    dictionary it came from and `matching_sources` lists every dictionary that is
    equally close (e.g. both, when the speaker matched a pronunciation they share).
    """
    results = [(src, _compare(syls, heard_tokens, strict))
               for src, syls in accepted_pronunciations(word, dictionary)]
    best_score = min(_score(r) for _, r in results)
    best = next(r for _, r in results if _score(r) == best_score)
    best.source = next(src for src, r in results if r is best)
    best.matching_sources = list(dict.fromkeys(src for src, r in results if _score(r) == best_score))
    return best


# =====================================================================
# 5. PHONEME ERROR RATE (how well the MODEL transcribed what was SAID)
# =====================================================================
#
# check() above compares the heard sounds with the CORRECT word. That is right for finding
# wrong syllables, but it is the wrong yardstick for the phoneme error rate (PER): when a
# speaker makes a mistake on purpose, a perfect model reports the mistake, and check()
# counts it as a difference. PER therefore measures against the sounds the speaker was
# MEANT to say (the recording plan, `said_ipa`):
#   - mistake recordings: the planned (deliberately wrong) sounds
#   - correct recordings: the closest accepted pronunciation of the word (as in check())
# A perfect model (see `evaluate --oracle`) then scores a PER of exactly 0.

@dataclass
class PhonemeErrors:
    reference: list[str]     # cleaned sounds the speaker was meant to say
    heard: list[str]         # cleaned heard sounds
    steps: list              # alignment steps, as returned by align()
    reference_syllables: list[int] = field(default_factory=list)  # syllable (1 = first) of each reference sound

    def _count(self, kind: str) -> int:
        return sum(s[0] == kind for s in self.steps)

    @property
    def phonemes(self) -> int:
        return len(self.reference)

    @property
    def substitutions(self) -> int:
        return self._count("sub")

    @property
    def deletions(self) -> int:
        return self._count("del")

    @property
    def insertions(self) -> int:
        return self._count("ins")

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def changes(self) -> list[str]:
        """Every difference as 'planned→heard' ('t→k'), 'planned→∅' (left out) or '∅→heard' (extra sound)."""
        out = []
        for kind, i, j in self.steps:
            if kind == "sub":
                out.append(f"{self.reference[i]}→{self.heard[j]}")
            elif kind == "del":
                out.append(f"{self.reference[i]}→∅")
            elif kind == "ins":
                out.append(f"∅→{self.heard[j]}")
        return out


def clean_sounds(tokens: list[str]) -> list[str]:
    """Clean a list of sounds exactly as _compare() does (symbol cleaning, then silent coda 'r')."""
    raw = [c for tok in tokens for c in clean_symbol(tok)]
    return [raw[i] for i in drop_coda_r(raw)]


def planned_sounds_with_syllables(said_ipa: str) -> tuple[list[str], list[int]]:
    """The cleaned sounds of a recording plan's `said_ipa` and the syllable (1 = first) each belongs to.
    Syllables are separated by '|' in the plan, so a planned weak-syllable deletion has one syllable fewer
    than the word. Cleaned exactly as _compare() cleans the expected sounds."""
    raw, syl_of = [], []
    for k, syl in enumerate(said_ipa.split("|"), start=1):
        for tok in syl.split():
            for c in clean_symbol(tok):
                raw.append(c)
                syl_of.append(k)
    keep = drop_coda_r(raw)
    return [raw[i] for i in keep], [syl_of[i] for i in keep]


def planned_sounds(said_ipa: str) -> list[str]:
    """The cleaned sounds of a recording plan's `said_ipa` (syllables are separated by '|')."""
    return planned_sounds_with_syllables(said_ipa)[0]


def phoneme_errors(word: str, kind: str, said_ipa: str, heard_tokens: list[str], strict: bool = False,
                   dictionary: str = "both", checked: CheckResult | None = None) -> PhonemeErrors:
    """Substitutions, deletions and insertions of the heard sounds against the PLANNED sounds.

    kind == "mistake": the reference is `said_ipa`, the deliberately wrong sounds the speaker was asked to say.
    anything else ("correct"): the reference is the closest accepted pronunciation of `word`; pass the
    result of check() as `checked` to avoid running it twice.
    """
    if kind == "mistake":
        if not said_ipa.strip():
            raise ValueError(f"mistake recording of {word!r} has no planned sounds (said_ipa)")
        reference, reference_syllables = planned_sounds_with_syllables(said_ipa)
    else:
        best = checked or check(word, heard_tokens, strict=strict, dictionary=dictionary)
        reference, reference_syllables = best.expected, best.expected_syllables
    heard = clean_sounds(heard_tokens)
    form = (lambda s: s) if strict else (lambda s: GROUP_OF.get(s, s))
    steps = align([form(s) for s in reference], [form(s) for s in heard])
    return PhonemeErrors(reference=reference, heard=heard, steps=steps, reference_syllables=reference_syllables)


def main() -> None:
    print("CLEANING RULES (applied to both sides)")
    print("  remove: tone digits (a5→a), length ː, aspiration ʰ, glottal stop ʔ")
    print("  'r' not followed by a vowel is dropped (non-rhotic accents)")
    for src, dst in SYMBOL_MAP.items():
        print(f"  {src:>5} → {' '.join(dst) if isinstance(dst, list) else dst}")
    print("\nLENIENT VOWEL GROUPS")
    for name, members in VOWEL_GROUPS.items():
        print(f"  {name:>3}: {', '.join(members)}")

    print("\nWORKED EXAMPLES (CMU only vs Lwazi only vs both)")
    examples = [
        ("banana", "n æ n ə"),            # weak syllable deletion
        ("dog", "ɡ ɔ ɡ"),                 # backing + velar assimilation
        ("speech", "p i tʃ"),             # cluster reduction
        ("cat", "k a5"),                  # final consonant deletion (+ tone mark cleaned)
        ("tiger", "t aɪ ɡ ə"),            # non-rhotic speaker: should be NO error
        ("parrot", "p ɛ ɹ ɑ t"),          # vowel error (schwa said as a full vowel)
    ]
    for word, heard in examples:
        print(f"  {word:<8} heard [{heard}]")
        for mode in DICTIONARIES:
            try:
                r = check(word, heard.split(), dictionary=mode)
            except KeyError as e:
                print(f"    {mode:<6} → {e}")
                continue
            diffs = "; ".join(str(d) for d in r.differences) or "no differences ✓"
            print(f"    {mode:<6} → {diffs}   (closest: {'/'.join(r.matching_sources)})")


if __name__ == "__main__":
    main()
