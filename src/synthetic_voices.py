"""Generate SYNTHETIC test recordings with the Mac's built-in voices.

For every item in data/recording_plan.csv and every voice in VOICES, this
makes a WAV file with macOS `say` and adds a row to labels.csv with
source="tts", so synthetic and human recordings can always be told apart.

These are for building/testing the checker and for a side experiment
(synthetic vs human, different accents). They are NOT the main evaluation:
the voice decides exactly how to pronounce the text, so a few clips may not
match their label. Listen to a sample before trusting them.

Run from the project root:
    uv run python -m src.synthetic_voices            # all voices
    uv run python -m src.synthetic_voices Tessa      # one voice
"""

import csv
import subprocess
import sys
from pathlib import Path

from src.labels import RECORDINGS_DIR, append_label, read_labels

PLAN_PATH = Path("data/recording_plan.csv")

# Mac voice name -> accent (speaker IDs become tts_tessa, tts_daniel, ...)
VOICES = {
    "Tessa": "South African English",
    "Daniel": "British English",
    "Karen": "Australian English",
    "Samantha": "American English",
}

# The recording plan's `say_like` spellings are written for PEOPLE
# (capitals for stress, hyphens, explanations in brackets). A voice reads
# those literally, so these items get a respelling the voice can read.
# Items not listed here use `say_like` as it is (e.g. "nana", "gog").
TTS_TEXT = {
    "nice_01": "nytch",              # nyche: N AY CH
    "any_01": "aynee",               # AY-nee
    "very_01": "veeree",             # VEE-ree
    "parrot_01": "pair rot",         # par-ROT
    "monkey_01": "mun kay",          # mon-KAY
    "rabbit_02": "rab bit",          # rab-BIT
    "pencil_03": "pen sill",         # pen-SILL
    "difficult_02": "diffcult",      # diff-cult
    "celebrate_02": "selbrate",      # cel-brate
    "kangaroo_01": "kangroo",        # kang-roo
    "potato_02": "poe tato",         # POH-tato
    "alphabet_01": "al fay bet",     # al-FAY-bet
    "animal_01": "an eye mal",       # an-EYE-mal
    "animal_03": "anmal",            # an-mal
    "elephant_01": "elfant",         # el-phant
    "elephant_03": "elleefant",      # el-EE-phant ("el ee fant" was read as letters E-E)
    "banana_03": "bah nan ah",       # BAH-nan-AH
    "butterfly_02": "butfly",        # but-fly
    "caterpillar_02": "catpillar",   # cat-pillar
    "watermelon_01": "wamelon",      # wa-melon
    "helicopter_01": "helcopter",    # hel-copter
    "alligator_01": "algator",       # al-gator
    "television_01": "telvision",    # tel-vision
    "avocado_01": "avcado",          # av-cado
    "macaroni_01": "macroni",        # mac-roni
}


def text_for(item: dict) -> str:
    return TTS_TEXT.get(item["plan_id"], item["say_like"])


def generate(voice: str, plan: list[dict]) -> int:
    """Make one clip per plan item for `voice`. Skips clips that already exist."""
    speaker = f"tts_{voice.lower()}"
    out_dir = RECORDINGS_DIR / speaker
    out_dir.mkdir(parents=True, exist_ok=True)
    already = {r["plan_id"] for r in read_labels() if r["speaker"] == speaker}

    made = 0
    for item in plan:
        if item["plan_id"] in already:
            continue
        path = out_dir / f"{item['plan_id']}_take1.wav"
        subprocess.run(
            ["say", "-v", voice, "-o", str(path), "--data-format=LEI16@16000", text_for(item)],
            check=True,
        )
        append_label(item, source="tts", speaker=speaker, file=path, take=1)
        made += 1
    return made


def main() -> None:
    plan = list(csv.DictReader(PLAN_PATH.open(encoding="utf-8")))
    unknown = set(TTS_TEXT) - {p["plan_id"] for p in plan}
    if unknown:
        raise ValueError(f"TTS_TEXT has entries not in the plan: {sorted(unknown)}")

    voices = sys.argv[1:] or list(VOICES)
    for voice in voices:
        made = generate(voice, plan)
        print(f"{voice:<9} ({VOICES.get(voice, '?')}): made {made} new clips")


if __name__ == "__main__":
    main()
