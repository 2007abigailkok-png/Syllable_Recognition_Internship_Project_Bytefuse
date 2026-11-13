"""Add a sample of the NCHLT South African English Speech Corpus to the test set.

NCHLT speakers read the words correctly, so these recordings are labelled
"correct": every syllable the checker flags is a FALSE ALARM. They measure
false alarms on many real South African voices (they can't measure catch rate).

Sample (fixed random seed, so it's repeatable):
  - SINGLE-WORD recordings only (matches the game and the word-level checker)
  - word must be in the pronunciation dictionary, with 1-4 syllables
  - N_SPEAKERS random speakers x WORDS_PER_SPEAKER random words each

Only the sampled audio files are extracted from the zip.

    uv run python -m src.nchlt

Corpus: NCHLT English Speech Corpus, CC BY 3.0, https://hdl.handle.net/20.500.12185/274
Cite: Barnard et al. (2014), "The NCHLT Speech Corpus of the South African languages", SLTU.
"""

import csv
import random
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from src.labels import append_label, read_labels
from src.phonemes import _dictionary, word_syllables
from src.recording_plan import ipa_string

NCHLT_DIR = Path("data/raw/nchlt")
ZIP_PATH = NCHLT_DIR / "nchlt.speech.corpus.eng_1.zip"
XML_PATHS = [NCHLT_DIR / f"nchlt_eng/transcriptions/nchlt_eng.{s}.xml" for s in ("trn", "tst")]
SAMPLE_INFO_PATH = Path("data/nchlt_sample.csv")

SEED = 42
N_SPEAKERS = 20
WORDS_PER_SPEAKER = 10


def load_recordings() -> list[dict]:
    """Every recording in the corpus, with its speaker's details."""
    recs = []
    for xml_path in XML_PATHS:
        for spk in ET.parse(xml_path).getroot().iter("speaker"):
            for rec in spk.iter("recording"):
                recs.append({
                    "speaker_id": spk.get("id"), "age": spk.get("age"), "gender": spk.get("gender"),
                    "location": spk.get("location"), "audio": rec.get("audio"),
                    "text": rec.findtext("orth").strip().lower(), "duration": rec.get("duration"),
                    "pdp_score": rec.get("pdp_score"),
                })
    return recs


def eligible(rec: dict) -> bool:
    words = rec["text"].split()
    if len(words) != 1 or words[0] not in _dictionary():
        return False
    return 1 <= len(word_syllables(words[0])) <= 4


def choose_sample(recs: list[dict]) -> list[dict]:
    by_speaker: dict[str, list[dict]] = {}
    for r in recs:
        if eligible(r):
            by_speaker.setdefault(r["speaker_id"], []).append(r)
    candidates = sorted(s for s, rs in by_speaker.items() if len(rs) >= WORDS_PER_SPEAKER)
    rng = random.Random(SEED)
    speakers = rng.sample(candidates, N_SPEAKERS)
    return [r for s in speakers for r in rng.sample(by_speaker[s], WORDS_PER_SPEAKER)]


def main() -> None:
    recs = load_recordings()
    sample = choose_sample(recs)
    print(f"Corpus: {len(recs)} recordings. Sample: {len(sample)} recordings "
          f"from {len({r['speaker_id'] for r in sample})} speakers")

    already = {r["file"] for r in read_labels() if r["source"] == "nchlt"}
    added = 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        for r in sample:
            path = NCHLT_DIR / r["audio"]
            if not path.exists():
                z.extract(r["audio"], NCHLT_DIR)
            if str(path) in already:
                continue
            ipa = ipa_string(word_syllables(r["text"]))
            item = {"plan_id": f"nchlt_{Path(r['audio']).stem}", "word": r["text"], "kind": "correct",
                    "say_like": r["text"], "error_types": "", "wrong_syllables": "",
                    "correct_ipa": ipa, "said_ipa": ipa}
            append_label(item, source="nchlt", speaker=f"nchlt_{r['speaker_id']}", file=path, take=1)
            added += 1

    with SAMPLE_INFO_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sample[0].keys())
        writer.writeheader()
        writer.writerows(sample)
    print(f"Added {added} new rows to labels.csv; speaker details saved to {SAMPLE_INFO_PATH}")


if __name__ == "__main__":
    main()
