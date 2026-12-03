"""Saving recordings' true labels to data/recordings/labels.csv.

Shared by the browser recorder (human speakers) and the synthetic voice
generator (TTS speakers), so both write exactly the same columns.
"""

import csv
from datetime import datetime
from pathlib import Path

RECORDINGS_DIR = Path("data/recordings")
LABELS_PATH = RECORDINGS_DIR / "labels.csv"
LABEL_COLUMNS = [
    "timestamp", "source", "speaker", "file", "plan_id", "word", "kind", "say_like",
    "error_types", "wrong_syllables", "correct_ipa", "said_ipa", "take",
]
# Columns copied straight from a row of data/recording_plan.csv
PLAN_COLUMNS = ["plan_id", "word", "kind", "say_like", "error_types",
                "wrong_syllables", "correct_ipa", "said_ipa"]


def read_labels() -> list[dict]:
    if not LABELS_PATH.exists():
        return []
    return list(csv.DictReader(LABELS_PATH.open(encoding="utf-8")))


def said_ipa_by_plan_id() -> dict[str, str]:
    """plan_id -> the sounds the speaker was planned to say (said_ipa).
    Every recording of one plan item has the same plan, so results files (which keep plan_id
    but not said_ipa) can look their planned sounds up here."""
    return {r["plan_id"]: r["said_ipa"] for r in read_labels()}


def append_label(plan_item: dict, *, source: str, speaker: str, file: Path, take: int) -> None:
    """Add one row to labels.csv, writing the header first if the file is new.

    source is "human" (recorded with a microphone) or "tts" (synthetic voice).
    """
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    is_new = not LABELS_PATH.exists()
    with LABELS_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source": source, "speaker": speaker, "file": str(file), "take": take,
            **{k: plan_item[k] for k in PLAN_COLUMNS},
        })
