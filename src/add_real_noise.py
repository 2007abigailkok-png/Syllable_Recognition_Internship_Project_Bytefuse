'''
Add background noise downloaded from freesound.org to a speaker's recordings.

Creates three noisy versions of every WAV file:
    20 dB SNR: mild noise
    10 dB SNR: moderate noise
     5 dB SNR: strong noise

Original recordings and labels are never modified.
To run: uv run python -m src.add_real_noise --speaker SPEAKER_ID
'''

from pathlib import Path
import argparse
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# Project directories
RECORDINGS_DIR = Path("data/recordings")
OUTPUT_DIR = Path("data/recordings_noisy/real")
BACKGROUND_NOISE_DIR = Path("data/background_noise")

# Noise conditions (signal-to-noise ratio in dB)
SNR_LEVELS = [20, 10, 5]

from math import gcd
from scipy.signal import resample_poly

def prepare_noise(noise, noise_sample_rate, target_sample_rate,
                  target_length, target_channels, rng):
    """
    Prepare a background recording for mixing.

    - Resample if necessary.
    - Match the number of channels.
    - Crop or repeat to match the target audio length.
    """

    # Resample if sample rates differ
    if noise_sample_rate != target_sample_rate:
        common = gcd(noise_sample_rate, target_sample_rate)

        noise = resample_poly(
            noise,
            target_sample_rate // common,
            noise_sample_rate // common,
            axis=0
        )

    # Match channels
    if noise.shape[1] != target_channels:
        # Convert background noise to mono
        noise = np.mean(noise, axis=1, keepdims=True)

        # Duplicate mono audio if target is stereo
        if target_channels > 1:
            noise = np.repeat(noise, target_channels, axis=1)

    # Remove DC offset
    noise = noise - np.mean(noise, axis=0, keepdims=True)

    # Repeat noise if it is shorter than the recording
    if len(noise) < target_length:
        repetitions = int(np.ceil(target_length / len(noise)))
        noise = np.tile(noise, (repetitions, 1))

    # Select a random section of the background recording
    max_start = len(noise) - target_length
    start = rng.integers(0, max_start + 1)

    noise = noise[start:start + target_length]

    return noise.astype(np.float32)


def add_background_noise(audio, noise, snr_db):
    """
    Mix real background noise with a speaker recording
    at a specified signal-to-noise ratio.
    """

    signal_rms = np.sqrt(np.mean(audio ** 2))

    if signal_rms < 1e-10:
        raise ValueError("Recording is effectively silent.")

    noise_rms = np.sqrt(np.mean(noise ** 2))

    if noise_rms < 1e-10:
        raise ValueError("Background noise is effectively silent.")

    # Calculate required noise amplitude
    target_noise_rms = signal_rms / (10 ** (snr_db / 20))

    # Scale the real background recording
    scaled_noise = noise * (target_noise_rms / noise_rms)

    # Mix the two recordings
    noisy_audio = audio + scaled_noise

    # Prevent clipping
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
    noise_files = sorted(BACKGROUND_NOISE_DIR.glob("*.wav"))

    if not recordings:
        raise ValueError("No WAV recordings found.")

    if not noise_files:
        raise ValueError("No background noise files found.")

    print(f"\nSpeaker: {speaker}")
    print(f"Found {len(recordings)} recordings.")
    print(f"Found {len(noise_files)} background noise files.")

    rng = np.random.default_rng(seed)

    processed = 0
    skipped = 0

    for recording in recordings:

        audio, sample_rate = sf.read(
            recording,
            dtype="float32",
            always_2d=True
        )

        for noise_file in noise_files:

            # Load the environmental recording
            background, noise_sample_rate = sf.read(
                noise_file,
                dtype="float32",
                always_2d=True
            )

            try:
                background = prepare_noise(
                    background,
                    noise_sample_rate,
                    sample_rate,
                    len(audio),
                    audio.shape[1],
                    rng
                )

                for snr in SNR_LEVELS:

                    noisy_audio = add_background_noise(
                        audio,
                        background,
                        snr
                    )

                    # Organise by noise type and SNR
                    output_folder = (
                        OUTPUT_DIR
                        / speaker
                        / noise_file.stem
                        / f"snr_{snr}"
                    )

                    output_folder.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    output_path = output_folder / recording.name

                    sf.write(
                        output_path,
                        noisy_audio,
                        sample_rate,
                        subtype="PCM_16"
                    )

                    processed += 1

            except ValueError as error:
                print(
                    f"Skipping {recording.name} "
                    f"with {noise_file.name}: {error}"
                )
                skipped += 1

    print("\nProcessing complete!")
    print(f"Original recordings: {len(recordings)}")
    print(f"Background recordings: {len(noise_files)}")
    print(f"Noisy recordings created: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Output directory: {OUTPUT_DIR / speaker}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Add real background noise to recordings."
    )

    parser.add_argument(
        "--speaker",
        required=True,
        help="Speaker folder name inside data/recordings"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    process_speaker(args.speaker, args.seed)
