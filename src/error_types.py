"""The pronunciation error types used in this project, with their priorities.

Groups 1-3 and their definitions come from:
https://therapyworks.com/wp-content/uploads/2022/12/Phonological_Processes.pdf
Group 4 was added for this project (reading-specific errors).

Priority is based on the age by which children are expected to have outgrown
the error: age 3 = High, age 4 = Medium, age 5-6 = Low. A child still making
an error they should have outgrown is more concerning, so earlier = higher.
Backing is High despite resolving by age 4 because it is considered atypical.

`tested=True` marks the 8 core types deliberately covered by the test recordings.
The checker can still detect all types.

Run to write a spreadsheet-friendly copy to data/error_types.csv:
    uv run python -m src.error_types
"""

import csv
from pathlib import Path

OUTPUT_PATH = Path("data/error_types.csv")

ERROR_TYPES = [
    # --- 1. Syllable structure ---
    dict(id="cluster_reduction", name="Cluster reduction", group="Syllable structure", priority="Medium", tested=True,
         definition="A cluster of consonants is simplified to a single sound or easier combination",
         example="'poon' for 'spoon'"),
    dict(id="final_consonant_deletion", name="Final consonant deletion", group="Syllable structure", priority="High", tested=True,
         definition="The final consonant of a word is left off",
         example="'cuh' for 'cup'"),
    dict(id="weak_syllable_deletion", name="Weak syllable deletion", group="Syllable structure", priority="Medium", tested=True,
         definition="An unstressed (weak) syllable is left out",
         example="'nana' for 'banana'"),
    # --- 2. Assimilation ---
    dict(id="velar_assimilation", name="Velar assimilation", group="Assimilation", priority="High", tested=True,
         definition="A consonant changes to a back-of-mouth (velar) sound to match a velar elsewhere in the word",
         example="'guck' for 'duck'"),
    dict(id="nasal_assimilation", name="Nasal assimilation", group="Assimilation", priority="High", tested=True,
         definition="A non-nasal sound becomes nasal (m, n, ng) to match a nasal elsewhere in the word",
         example="'nanny' for 'candy'"),
    dict(id="coalescence", name="Coalescence", group="Assimilation", priority="Low", tested=False,
         definition="Two sounds are replaced by one different sound sharing features of both",
         example="'foon' for 'spoon'"),
    # --- 3. Substitution ---
    dict(id="backing", name="Backing", group="Substitution", priority="High", tested=True,
         definition="A front-of-mouth sound is replaced by a back-of-mouth sound (atypical, red flag)",
         example="'gog' for 'dog'"),
    dict(id="fronting", name="Fronting", group="Substitution", priority="Medium", tested=False,
         definition="A back-of-mouth sound is replaced by a front-of-mouth sound",
         example="'tey' for 'key'"),
    dict(id="gliding", name="Gliding", group="Substitution", priority="Low", tested=False,
         definition="A liquid (l, r) is replaced by a glide (w, y)",
         example="'wug' for 'rug'"),
    dict(id="stopping", name="Stopping", group="Substitution", priority="Medium", tested=False,
         definition="A fricative or affricate is replaced by a stop (b, p, t, d, k, g)",
         example="'toap' for 'soap'"),
    dict(id="vowelization", name="Vowelization", group="Substitution", priority="Low", tested=False,
         definition="A liquid (l, r) is replaced by a vowel",
         example="'bay-uh' for 'bear'"),
    dict(id="affrication", name="Affrication", group="Substitution", priority="High", tested=True,
         definition="A non-affricate is replaced by an affricate (ch, j)",
         example="'choe' for 'shoe'"),
    dict(id="deaffrication", name="Deaffrication", group="Substitution", priority="Medium", tested=False,
         definition="An affricate (ch, j) is replaced by a non-affricate",
         example="'ship' for 'chip'"),
    dict(id="alveolarization", name="Alveolarization", group="Substitution", priority="Medium", tested=False,
         definition="A non-alveolar sound is replaced by an alveolar sound (t, d, s, z, n, l)",
         example="'tum' for 'thumb'"),
    dict(id="depalatalization", name="Depalatalization", group="Substitution", priority="Medium", tested=False,
         definition="A palatal sound (sh, zh, ch, j, y) is replaced by a non-palatal sound",
         example="'fit' for 'fish'"),
    dict(id="labialization", name="Labialization", group="Substitution", priority="Medium", tested=False,
         definition="A non-labial sound is replaced by a lip sound (p, b, m, f, v, w)",
         example="'mouf' for 'mouth'"),
    # --- 4. Reading-specific (added for this project) ---
    dict(id="vowel_error", name="Vowel error", group="Reading-specific", priority="Medium", tested=True,
         definition="A vowel is over- or under-pronounced, e.g. sounding out the spelling instead of a schwa",
         example="'ba-NAN-ah' for 'banana'"),
    dict(id="voicing_error", name="Voicing error", group="Reading-specific", priority="Medium", tested=False,
         definition="A sound is swapped for its voiced/voiceless partner (also a speech-development process)",
         example="'pat' for 'bat'"),
]

ERROR_TYPES_BY_ID = {e["id"]: e for e in ERROR_TYPES}


def main() -> None:
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ERROR_TYPES[0].keys())
        writer.writeheader()
        writer.writerows(ERROR_TYPES)
    tested = [e["name"] for e in ERROR_TYPES if e["tested"]]
    print(f"Saved {len(ERROR_TYPES)} error types to {OUTPUT_PATH}")
    print(f"Tested in recordings ({len(tested)}): {', '.join(tested)}")


if __name__ == "__main__":
    main()
