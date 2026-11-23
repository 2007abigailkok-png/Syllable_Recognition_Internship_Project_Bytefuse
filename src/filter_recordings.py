'''
Adds a Butterworth Band-pass filter to all of a specific speaker's recordings (clean, Guassian, and Real).

Run from project root using:
    uv run python -m src.filter_recordings --speaker SPEAKER
'''


from pathlib import Path
import argparse

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


# Directories
RECORDINGS_DIR = Path("data/recordings")
NOISY_DIR = Path("data/recordings_noisy")
OUTPUT_DIR = Path("data/recordings_filtered")

# Filter settings
LOWCUT = 80
HIGHCUT = 8000
FILTER_ORDER = 4


def bandpass_filter(audio, sample_rate):
    """
    Apply a Butterworth band-pass filter to an audio recording.

    Frequencies below LOWCUT and above HIGHCUT are reduced.
    """

    # Calculate the Nyquist frequency
    nyquist = sample_rate / 2

    # Ensure the upper cutoff is below the Nyquist frequency
    highcut = min(HIGHCUT, nyquist * 0.95)

    if LOWCUT >= highcut:
        raise ValueError(
            f"Invalid filter frequencies for sample rate {sample_rate}"
        )

    # Design the Butterworth band-pass filter
    sos = butter(
        FILTER_ORDER,
        [LOWCUT, highcut],
        btype="bandpass",
        fs=sample_rate,
        output="sos"
    )

    # Apply the filter
    filtered_audio = sosfiltfilt(sos, audio, axis=0)

    return filtered_audio.astype(np.float32)


def process_folder(input_folder, output_folder):

    # Find all WAV recordings
    recordings = list(input_folder.rglob("*.wav"))

    if not recordings:
        print(f"No WAV files found in {input_folder}")
        return

    print(f"\nProcessing {len(recordings)} recordings in {input_folder}")

    for recording in recordings:

        # Load the audio
        audio, sample_rate = sf.read(recording)

        # Apply the Butterworth filter
        filtered_audio = bandpass_filter(audio, sample_rate)

        # Preserve the folder structure
        relative_path = recording.relative_to(input_folder)
        output_path = output_folder / relative_path

        # Create the necessary output folders
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save the filtered recording
        sf.write(
            output_path,
            filtered_audio,
            sample_rate,
            subtype="PCM_16"
        )

        print(f"Filtered: {recording.name}")

    print(f"Finished! Saved recordings to {output_folder}")


def main(speaker):

    # 1. Filter original clean recordings
    process_folder(
        RECORDINGS_DIR / speaker,
        OUTPUT_DIR / "clean" / speaker
    )

    # 2. Filter Gaussian-noisy recordings
    process_folder(
        NOISY_DIR / "gaussian" / speaker,
        OUTPUT_DIR / "gaussian" / speaker
    )

    # 3. Filter real-noisy recordings
    process_folder(
        NOISY_DIR / "real" / speaker,
        OUTPUT_DIR / "real" / speaker
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Apply a Butterworth band-pass filter to audio recordings."
    )

    parser.add_argument(
        "--speaker",
        required=True,
        help="Speaker folder to process, e.g. speaker_1"
    )

    args = parser.parse_args()

    main(args.speaker)
