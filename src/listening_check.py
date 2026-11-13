"""Spot-check synthetic clips by ear: does each one sound like its label?

Plays a fixed random sample of synthetic (tts) clips one at a time. For each,
you answer y (sounds right) / n (doesn't) / r (replay). Answers are saved
to data/recordings/listening_check.csv, so you can stop and resume.

Sample (fixed random seed, so it's repeatable):
  - every item that uses a special TTS spelling, in the Tessa voice (riskiest)
  - plus 5 random other items per voice (overall check)

Run in Terminal (it needs your keyboard), from the project root:
    uv run python -m src.listening_check
"""

import csv
import random
import subprocess
from pathlib import Path

from src.labels import RECORDINGS_DIR, read_labels
from src.synthetic_voices import TTS_TEXT, text_for

CHECK_PATH = RECORDINGS_DIR / "listening_check.csv"
SEED = 42
RANDOM_PER_VOICE = 5


def build_sample(rows: list[dict]) -> list[dict]:
    tts = [r for r in rows if r["source"] == "tts"]
    respelled = [r for r in tts if r["speaker"] == "tts_tessa" and r["plan_id"] in TTS_TEXT]
    rng = random.Random(SEED)
    sample = list(respelled)
    for speaker in sorted({r["speaker"] for r in tts}):
        others = [r for r in tts if r["speaker"] == speaker and r["plan_id"] not in TTS_TEXT]
        sample += rng.sample(others, RANDOM_PER_VOICE)
    return sample


def already_checked() -> set[tuple[str, str]]:
    if not CHECK_PATH.exists():
        return set()
    return {(r["speaker"], r["plan_id"]) for r in csv.DictReader(CHECK_PATH.open(encoding="utf-8"))}


def save(row: dict, verdict: str, note: str) -> None:
    is_new = not CHECK_PATH.exists()
    with CHECK_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["speaker", "plan_id", "kind", "say_like", "tts_text", "verdict", "note"])
        if is_new:
            writer.writeheader()
        writer.writerow({
            "speaker": row["speaker"], "plan_id": row["plan_id"], "kind": row["kind"],
            "say_like": row["say_like"], "tts_text": text_for(row), "verdict": verdict, "note": note,
        })


def main() -> None:
    sample = build_sample(read_labels())
    done = already_checked()
    todo = [r for r in sample if (r["speaker"], r["plan_id"]) not in done]
    print(f"Sample: {len(sample)} clips · already checked: {len(sample) - len(todo)} · to go: {len(todo)}")
    print("For each clip: y = sounds like the target · n = doesn't · r = replay · q = quit\n")

    for i, row in enumerate(todo, start=1):
        target = "the normal word" if row["kind"] == "correct" else f"“{row['say_like']}”"
        print(f"[{i}/{len(todo)}] {row['speaker']} · {row['word']} → should sound like {target}")
        while True:
            subprocess.run(["afplay", row["file"]])
            answer = input("   y / n / r / q > ").strip().lower()
            if answer in ("y", "n", "q"):
                break
        if answer == "q":
            print("Stopped. Run again to continue where you left off.")
            return
        note = input("   what did it sound like? > ").strip() if answer == "n" else ""
        save(row, "ok" if answer == "y" else "wrong", note)

    rows = list(csv.DictReader(CHECK_PATH.open(encoding="utf-8")))
    ok = sum(r["verdict"] == "ok" for r in rows)
    print(f"\nDone: {ok} of {len(rows)} clips sounded right ({ok / len(rows):.0%}). Saved to {CHECK_PATH}")


if __name__ == "__main__":
    main()
