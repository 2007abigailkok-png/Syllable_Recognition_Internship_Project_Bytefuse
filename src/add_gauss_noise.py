
"""
Add controlled background noise to a speaker's recordings.

Creates three noisy versions of every WAV file:
    20 dB SNR: mild noise
    10 dB SNR: moderate noise
     5 dB SNR: strong noise

Original recordings and labels are never modified.
To run: uv run python -m src.add_noise --speaker SPEAKER_ID
"""

from pathlib import Path
import argparse

import numpy as np
import soundfile as sf


# Project directories
RECORDINGS_DIR = Path("data/recordings")
OUTPUT_DIR = Path("data/recordings_noisy/gaussian")

# Noise conditions (signal-to-noise ratio in dB)
SNR_LEVELS = [20, 10, 5]


def add_gaussian_noise(audio, snr_db, rng):
    """
    Add Gaussian noise at a specified signal-to-noise ratio.

    Works with mono and stereo audio.
    """

    # Calculate the RMS (root mean square) of the original audio
    signal_rms = np.sqrt(np.mean(audio ** 2))

    # Avoid division by zero for silent recordings
    if signal_rms < 1e-10:
        raise ValueError("Recording is effectively silent.")

    # Calculate the required noise RMS
    noise_rms = signal_rms / (10 ** (snr_db / 20))

    # Generate random Gaussian noise
    noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=audio.shape
    )

    # Normalise noise to the desired RMS
    current_noise_rms = np.sqrt(np.mean(noise ** 2))
    noise = noise * (noise_rms / current_noise_rms)

    # Combine original audio and noise
    noisy_audio = audio + noise

    # Prevent clipping while preserving the SNR
    peak = np.max(np.abs(noisy_audio))

    if peak > 0.999:
        noisy_audio = noisy_audio * (0.999 / peak)

    return noisy_audio


def process_speaker(speaker, seed=42):

    speaker_dir = RECORDINGS_DIR / speaker

    if not speaker_dir.exists():
        raise FileNotFoundError(
            f"Speaker directory not found: {speaker_dir}"
        )

    recordings = sorted(speaker_dir.glob("*.wav"))

    if not recordings:
        raise ValueError("No WAV recordings found.")

    print(f"\nSpeaker: {speaker}")
    print(f"Found {len(recordings)} recordings.")

    rng = np.random.default_rng(seed)

    processed = 0
    skipped = 0

    for recording in recordings:

        # Load original audio
        audio, sample_rate = sf.read(
            recording,
            dtype="float32",
            always_2d=True
        )

        for snr in SNR_LEVELS:

            try:
                noisy_audio = add_gaussian_noise(
                    audio,
                    snr,
                    rng
                )

                # Create separate output directory
                output_folder = (
                    OUTPUT_DIR / speaker / f"snr_{snr}"
                )

                output_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                output_path = output_folder / recording.name

                # Save noisy audio
                sf.write(
                    output_path,
                    noisy_audio,
                    sample_rate,
                    subtype="PCM_16"
                )

                processed += 1

            except ValueError as error:
                print(f"Skipping {recording.name}: {error}")
                skipped += 1

    print("\nProcessing complete!")
    print(f"Original recordings: {len(recordings)}")
    print(f"Noisy recordings created: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Output directory: {OUTPUT_DIR / speaker}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Add noise to a speaker's recordings."
    )

    parser.add_argument(
        "--speaker",
        required=True,
        help="Speaker folder name inside data/recordings"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    process_speaker(args.speaker, args.seed)
