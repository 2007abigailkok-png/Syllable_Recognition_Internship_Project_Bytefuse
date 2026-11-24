"""Run src.add_real_noise on every speaker in data/recordings (human and synthetic).

Every folder in data/recordings that contains WAV files is treated as a speaker,
so the tts_* folders are included automatically.

    uv run python -m src.add_all_real_noise                  # all speakers
    uv run python -m src.add_all_real_noise --skip-existing  # skip speakers that already have noisy output
    uv run python -m src.add_all_real_noise --seed 7         # different random noise sections
    uv run python -m src.add_all_real_noise --only jon tts_karen   # just these speakers

Output (unchanged from add_real_noise):
    data/recordings_noisy/real/<speaker>/<noise file name>/snr_<level>/<recording>.wav
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Find the project root (the directory above src/)
ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = ROOT / "data" / "recordings"
OUTPUT_DIR = ROOT / "data" / "recordings_noisy" / "real"
BACKGROUND_NOISE_DIR = ROOT / "data" / "background_noise"


def find_speakers() -> list[str]:
    """Every sub-folder of data/recordings that holds at least one WAV file."""
    return sorted(
        d.name for d in RECORDINGS_DIR.iterdir()
        if d.is_dir() and any(d.glob("*.wav"))
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add real background noise to every speaker's recordings."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip speakers that already have a folder in data/recordings_noisy/real")
    parser.add_argument("--only", nargs="+", metavar="SPEAKER",
                        help="process only these speaker folders")
    args = parser.parse_args()

    if not RECORDINGS_DIR.is_dir():
        raise FileNotFoundError(f"Recordings directory not found: {RECORDINGS_DIR}")

    noise_files = sorted(BACKGROUND_NOISE_DIR.glob("*.wav"))
    if not noise_files:
        raise FileNotFoundError(f"No .wav background noise files in {BACKGROUND_NOISE_DIR}")

    speakers = find_speakers()
    if args.only:
        unknown = [s for s in args.only if s not in speakers]
        if unknown:
            raise ValueError(f"Not a speaker folder with WAV files: {', '.join(unknown)}")
        speakers = [s for s in speakers if s in args.only]

    print(f"Found {len(speakers)} speakers: {', '.join(speakers)}")
    print(f"Found {len(noise_files)} background noise files.\n")

    successful, skipped, failed = [], [], []

    for i, speaker in enumerate(speakers, start=1):
        print(f"\n{'=' * 70}")
        print(f"[{i}/{len(speakers)}] Adding real noise to {speaker}")
        print("=" * 70)

        if args.skip_existing and (OUTPUT_DIR / speaker).is_dir():
            print(f"Skipping {speaker}: {OUTPUT_DIR / speaker} already exists.")
            skipped.append(speaker)
            continue

        result = subprocess.run(
            [sys.executable, "-m", "src.add_real_noise",
             "--speaker", speaker, "--seed", str(args.seed)],
            cwd=ROOT,
        )

        if result.returncode == 0:
            successful.append(speaker)
        else:
            failed.append(speaker)
            print(f"\nFAILED: {speaker} (exit code {result.returncode})")

    # Final summary
    print("\n" + "=" * 70)
    print("BATCH NOISE SUMMARY")
    print("=" * 70)

    print(f"\nTotal speakers: {len(speakers)}")
    print(f"Successful:     {len(successful)}")
    print(f"Skipped:        {len(skipped)}")
    print(f"Failed:         {len(failed)}")

    if successful:
        print("\nSUCCESSFUL SPEAKERS:")
        for name in successful:
            print(f"  ✓ {name}")

    if skipped:
        print("\nSKIPPED SPEAKERS (already processed):")
        for name in skipped:
            print(f"  - {name}")

    if failed:
        print("\nFAILED SPEAKERS:")
        for name in failed:
            print(f"  ✗ {name}")

    print("\nBatch noise generation complete.")


if __name__ == "__main__":
    main()
