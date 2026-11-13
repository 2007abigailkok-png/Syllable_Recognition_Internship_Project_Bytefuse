"""The recording plan: what to record for every word.

Each word gets one CORRECT recording, plus 1-3 planned MISTAKES covering the
8 core error types (see src/error_types.py). Each mistake records:
  - say_like:        how the speaker should say it (a respelling to read aloud)
  - said:            the mistaken pronunciation in ARPAbet (checked for typos)
  - error_types:     the true error label(s); one mistake can have several
  - wrong_syllables: which syllable(s) of the CORRECT word are wrong (1 = first)

This becomes the "ground truth" used to score the models.

Run to check the plan and write data/recording_plan.csv:
    uv run python -m src.recording_plan
"""

import csv
from collections import Counter
from pathlib import Path

from src.error_types import ERROR_TYPES_BY_ID
from src.phonemes import CONSONANTS, VOWELS, load_words, syllabify, word_syllables

OUTPUT_PATH = Path("data/recording_plan.csv")

FCD = "final_consonant_deletion"
CR = "cluster_reduction"
WSD = "weak_syllable_deletion"
VA = "velar_assimilation"
NA = "nasal_assimilation"
BK = "backing"
AF = "affrication"
VE = "vowel_error"

# (word, say_like, said in ARPAbet, error types, wrong syllables)
MISTAKES = [
    # --- one syllable ---
    ("cat", "ca", "K AE1", [FCD], [1]),
    ("cat", "kak", "K AE1 K", [VA, BK], [1]),
    ("dog", "do", "D AO1", [FCD], [1]),
    ("dog", "gog", "G AO1 G", [VA, BK], [1]),
    ("up", "uh", "AH1", [FCD], [1]),
    ("up", "oop", "UW1 P", [VE], [1]),
    ("run", "nun", "N AH1 N", [NA], [1]),
    ("run", "ruh", "R AH1", [FCD], [1]),
    ("tab", "kab", "K AE1 B", [BK], [1]),
    ("tab", "ta", "T AE1", [FCD], [1]),
    ("sip", "chip", "CH IH1 P", [AF], [1]),
    ("sip", "seep", "S IY1 P", [VE], [1]),
    ("lit", "lick", "L IH1 K", [BK], [1]),
    ("lit", "leet", "L IY1 T", [VE], [1]),
    ("thin", "chin", "CH IH1 N", [AF], [1]),
    ("bath", "batch", "B AE1 CH", [AF], [1]),
    ("ear", "air", "EH1 R", [VE], [1]),
    ("speech", "peech", "P IY1 CH", [CR], [1]),
    ("speech", "seech", "S IY1 CH", [CR], [1]),
    ("plant", "pant", "P AE1 N T", [CR], [1]),
    ("plant", "plat", "P L AE1 T", [CR], [1]),
    ("make", "may", "M EY1", [FCD], [1]),
    ("leave", "lee", "L IY1", [FCD], [1]),
    ("leave", "liv", "L IH1 V", [VE], [1]),
    ("chief", "chee", "CH IY1", [FCD], [1]),
    ("stuff", "tuff", "T AH1 F", [CR], [1]),
    ("stuff", "suff", "S AH1 F", [CR], [1]),
    ("nice", "nyche (rhymes with 'h-ice' but ending in 'ch')", "N AY1 CH", [AF], [1]),
    ("nice", "nye", "N AY1", [FCD], [1]),
    # --- two syllables ---
    ("any", "AY-nee", "EY1 N IY0", [VE], [1]),
    ("very", "VEE-ree", "V IY1 R IY0", [VE], [1]),
    ("parrot", "par-ROT", "P EH1 R AA1 T", [VE], [2]),
    ("parrot", "parro", "P EH1 R AH0", [FCD], [2]),
    ("monkey", "mon-KAY", "M AH1 NG K EY1", [VE], [2]),
    ("tiger", "kiger", "K AY1 G ER0", [VA, BK], [1]),
    ("apple", "appuh", "AE1 P AH0", [FCD], [2]),
    ("pizza", "pitcha", "P IY1 CH AH0", [AF], [1, 2]),
    ("rabbit", "rabbi", "R AE1 B AH0", [FCD], [2]),
    ("rabbit", "rab-BIT", "R AE1 B IH1 T", [VE], [2]),
    ("trouser", "touser", "T AW1 Z ER0", [CR], [1]),
    ("trouser", "krouser", "K R AW1 Z ER0", [BK], [1]),
    ("laptop", "lapto", "L AE1 P T AA2", [FCD], [2]),
    ("laptop", "lapkop", "L AE1 P K AA2 P", [BK], [2]),
    ("pencil", "penchil", "P EH1 N CH AH0 L", [AF], [2]),
    ("pencil", "mencil", "M EH1 N S AH0 L", [NA], [1]),
    ("pencil", "pen-SILL", "P EH1 N S IH1 L", [VE], [2]),
    ("granny", "gannie", "G AE1 N IY0", [CR], [1]),
    ("granny", "nanny", "N AE1 N IY0", [NA, CR], [1]),
    ("earring", "earri", "IH1 R IH0", [FCD], [2]),
    ("english", "engish", "IH1 NG G IH0 SH", [CR], [2]),
    ("english", "englitch", "IH1 NG G L IH0 CH", [AF], [2]),
    # --- three syllables ---
    ("difficult", "difficul", "D IH1 F AH0 K AH0 L", [CR], [3]),
    ("difficult", "diff-cult", "D IH1 F K AH0 L T", [WSD], [2]),
    ("difficult", "giffikult", "G IH1 F AH0 K AH0 L T", [VA, BK], [1]),
    ("celebrate", "celebate", "S EH1 L AH0 B EY2 T", [CR], [3]),
    ("celebrate", "cel-brate", "S EH1 L B R EY2 T", [WSD], [2]),
    ("kangaroo", "kang-roo", "K AE1 NG G R UW1", [WSD], [2]),
    ("tomato", "mato", "M EY1 T OW2", [WSD], [1]),
    ("tomato", "komato", "K AH0 M EY1 T OW2", [BK], [1]),
    ("tomato", "nomato", "N AH0 M EY1 T OW2", [NA], [1]),
    ("dinosaur", "ninosaur", "N AY1 N AH0 S AO2 R", [NA], [1]),
    ("dinosaur", "ginosaur", "G AY1 N AH0 S AO2 R", [BK], [1]),
    ("potato", "tato", "T EY1 T OW2", [WSD], [1]),
    ("potato", "POH-tato", "P OW1 T EY1 T OW2", [VE], [1]),
    ("potato", "pokato", "P AH0 K EY1 T OW2", [BK], [2]),
    ("alphabet", "al-FAY-bet", "AE1 L F EY1 B EH2 T", [VE], [2]),
    ("alphabet", "alphabe", "AE1 L F AH0 B EH2", [FCD], [3]),
    ("animal", "an-EYE-mal", "AE1 N AY1 M AH0 L", [VE], [2]),
    ("animal", "animan", "AE1 N AH0 M AH0 N", [NA], [3]),
    ("animal", "an-mal", "AE1 N M AH0 L", [WSD], [2]),
    ("elephant", "el-phant", "EH1 L F AH0 N T", [WSD], [2]),
    ("elephant", "elephan", "EH1 L AH0 F AH0 N", [CR], [3]),
    ("elephant", "el-EE-phant", "EH1 L IY1 F AH0 N T", [VE], [2]),
    ("banana", "nana", "N AE1 N AH0", [WSD], [1]),
    ("banana", "manana", "M AH0 N AE1 N AH0", [NA], [1]),
    ("banana", "BAH-nan-AH", "B AA1 N AE1 N AA1", [VE], [1, 3]),
    ("butterfly", "butterfy", "B AH1 T ER0 F AY2", [CR], [3]),
    ("butterfly", "but-fly", "B AH1 T F L AY2", [WSD], [2]),
    # --- four syllables ---
    ("caterpillar", "cackerpillar", "K AE1 K AH0 P IH2 L ER0", [VA, BK], [2]),
    ("caterpillar", "cat-pillar", "K AE1 T P IH2 L ER0", [WSD], [2]),
    ("watermelon", "wa-melon", "W AO1 M EH2 L AH0 N", [WSD], [2]),
    ("watermelon", "wanermelon", "W AO1 N ER0 M EH2 L AH0 N", [NA], [2]),
    ("helicopter", "hel-copter", "HH EH1 L K AA2 P T ER0", [WSD], [2]),
    ("helicopter", "helicotter", "HH EH1 L IH0 K AA2 T ER0", [CR], [3]),
    ("alligator", "al-gator", "AE1 L G EY2 T ER0", [WSD], [2]),
    ("alligator", "alligaker", "AE1 L AH0 G EY2 K ER0", [VA, BK], [4]),
    ("television", "tel-vision", "T EH1 L V IH2 ZH AH0 N", [WSD], [2]),
    ("television", "televijun", "T EH1 L AH0 V IH2 JH AH0 N", [AF], [4]),
    ("television", "nelevision", "N EH1 L AH0 V IH2 ZH AH0 N", [NA], [1]),
    ("avocado", "av-cado", "AE2 V K AA1 D OW0", [WSD], [2]),
    ("avocado", "avocago", "AE2 V AH0 K AA1 G OW0", [VA, BK], [4]),
    ("macaroni", "mac-roni", "M AE2 K R OW1 N IY0", [WSD], [2]),
]


def ipa_string(syllables) -> str:
    return " | ".join(" ".join(s.ipa) for s in syllables)


def check_mistake(word, said_phones, error_types, wrong_syllables, n_syllables) -> None:
    """Raise an error if a planned mistake has a typo or impossible label."""
    for p in said_phones:
        if p.rstrip("012") not in VOWELS and p.rstrip("012") not in CONSONANTS:
            raise ValueError(f"{word}: unknown sound '{p}'")
    for e in error_types:
        if e not in ERROR_TYPES_BY_ID:
            raise ValueError(f"{word}: unknown error type '{e}'")
    for s in wrong_syllables:
        if not 1 <= s <= n_syllables:
            raise ValueError(f"{word}: syllable {s} doesn't exist (word has {n_syllables})")


def build_plan() -> list[dict]:
    words = load_words()
    mistakes_by_word: dict[str, list] = {w: [] for w in words}
    for m in MISTAKES:
        if m[0] not in mistakes_by_word:
            raise ValueError(f"'{m[0]}' is in the plan but not in data/words.txt")
        mistakes_by_word[m[0]].append(m)

    plan = []
    for word in words:
        correct = word_syllables(word)
        plan.append(dict(
            plan_id=f"{word}_00", word=word, kind="correct", say_like=word,
            error_types="", wrong_syllables="",
            correct_ipa=ipa_string(correct), said_ipa=ipa_string(correct),
        ))
        for i, (_, say_like, said, error_types, wrong_sylls) in enumerate(mistakes_by_word[word], start=1):
            said_phones = said.split()
            check_mistake(word, said_phones, error_types, wrong_sylls, len(correct))
            plan.append(dict(
                plan_id=f"{word}_{i:02d}", word=word, kind="mistake", say_like=say_like,
                error_types=";".join(error_types), wrong_syllables=";".join(map(str, wrong_sylls)),
                correct_ipa=ipa_string(correct), said_ipa=ipa_string(syllabify(said_phones)),
            ))
    return plan


def main() -> None:
    plan = build_plan()
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=plan[0].keys())
        writer.writeheader()
        writer.writerows(plan)

    n_correct = sum(p["kind"] == "correct" for p in plan)
    print(f"Saved {len(plan)} recordings to {OUTPUT_PATH} ({n_correct} correct, {len(plan) - n_correct} mistakes)\n")
    counts = Counter(e for p in plan for e in p["error_types"].split(";") if e)
    print("Recordings per error type:")
    for e, n in counts.most_common():
        print(f"  {ERROR_TYPES_BY_ID[e]['name']:<26} {ERROR_TYPES_BY_ID[e]['priority']:<7} {n}")


if __name__ == "__main__":
    main()
