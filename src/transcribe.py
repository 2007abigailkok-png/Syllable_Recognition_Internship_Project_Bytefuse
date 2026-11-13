"""Print the phonemes a model hears in one or more audio files,
and save every result to results/test_log.csv.

Usage (from the project root):
    uv run python -m src.transcribe data/samples/banana.wav
    uv run python -m src.transcribe data/samples/bamana.wav --note "robot voice, n->m mistake"
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from src.audio import load_audio
from src.models.wav2vec2_lv_60_phoneme import DEFAULT_CHECKPOINT, Wav2Vec2Phoneme

LOG_PATH = Path("results/test_log.csv")
LOG_COLUMNS = ["timestamp", "model", "file", "heard", "note"]


def append_to_log(rows: list[dict]) -> None:
    """Add rows to the CSV log, writing the header row if the file is new."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="audio files (wav/flac)")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Hugging Face model id")
    parser.add_argument("--note", default="", help="a short note saved with each result in the log")
    args = parser.parse_args()

    model = Wav2Vec2Phoneme(args.checkpoint)
    print(f"model: {model.name} on {model.device}\n")

    timestamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for path in args.files:
        heard = " ".join(model.transcribe(load_audio(path)))
        print(f"{path}: {heard}")
        rows.append({"timestamp": timestamp, "model": model.name, "file": path, "heard": heard, "note": args.note})

    append_to_log(rows)
    print(f"\nSaved {len(rows)} result(s) to {LOG_PATH}")


if __name__ == "__main__":
    main()
