
from pathlib import Path
import soundfile as sf
import librosa
import numpy as np

NOISE_DIR = Path("data/background_noise")

for file in NOISE_DIR.glob("*.mp3"):

    print(f"Converting: {file.name}")

    audio, sample_rate = librosa.load(
        file,
        sr=44100,
        mono=True
    )

    output_path = file.with_suffix(".wav")

    sf.write(
        output_path,
        audio,
        sample_rate,
        subtype="PCM_16"
    )

    print(f"Saved: {output_path}")

print("Conversion complete!")
