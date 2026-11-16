"""Browser-based recorder for building the labelled test set.

Walks through data/recording_plan.csv one item at a time: shows the word and
how to say it (correctly, or with a planned mistake), records from the
microphone, and saves the audio together with its true label.

Start it from the project root:
    uv run python -m src.recorder.app
then open the link it prints (http://127.0.0.1:7860) in your browser.

Output:
    data/recordings/<speaker>/<plan_id>_take<N>.wav   the audio
    data/recordings/labels.csv                        one row per saved recording
"""

import csv
import re
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

from src.error_types import ERROR_TYPES_BY_ID
from src.labels import RECORDINGS_DIR, append_label, read_labels

PLAN_PATH = Path("data/recording_plan.csv")
PLAN = list(csv.DictReader(PLAN_PATH.open(encoding="utf-8")))


# ---------- helpers ----------

def clean_speaker(name: str) -> str:
    """Turn a typed name into a safe folder name, e.g. 'Speaker 1' -> 'speaker_1'."""
    name = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    # "tts_" is reserved for synthetic voices so they can't be confused with people
    return f"human_{name}" if name.startswith("tts_") else name


def recorded_ids(speaker: str) -> set[str]:
    return {row["plan_id"] for row in read_labels() if row["speaker"] == speaker}


def first_unrecorded(speaker: str) -> int:
    done = recorded_ids(speaker)
    for i, item in enumerate(PLAN):
        if item["plan_id"] not in done:
            return i
    return len(PLAN) - 1


def prompt_markdown(index: int, speaker: str) -> str:
    item = PLAN[index]
    done = recorded_ids(speaker) if speaker else set()
    status = "✅ already recorded (saving again adds another take)" if item["plan_id"] in done else "not recorded yet"
    lines = [
        f"### Item {index + 1} of {len(PLAN)} · {len(done)} recorded so far",
        f"# {item['word']}",
    ]
    if item["kind"] == "correct":
        lines.append("## Say it **normally** ✔️")
    else:
        names = [ERROR_TYPES_BY_ID[e]["name"] for e in item["error_types"].split(";")]
        lines += [
            f"## Say it **wrong**, like: “{item['say_like']}” ❌",
            f"Mistake type: **{', '.join(names)}** · wrong syllable(s): {item['wrong_syllables'].replace(';', ', ')}",
        ]
    lines += [
        f"Correct sounds: `{item['correct_ipa']}`  →  sounds to say: `{item['said_ipa']}`",
        f"*Status: {status}*",
    ]
    return "\n\n".join(lines)


# ---------- button actions ----------

def on_speaker_change(name: str):
    speaker = clean_speaker(name)
    index = first_unrecorded(speaker) if speaker else 0
    return index, prompt_markdown(index, speaker), ""


def go(index: int, step: int, name: str):
    index = max(0, min(len(PLAN) - 1, index + step))
    return index, prompt_markdown(index, clean_speaker(name)), None, ""


def save(index: int, name: str, consent: bool, audio):
    speaker = clean_speaker(name)
    if not speaker:
        return index, prompt_markdown(index, speaker), audio, "⚠️ Type a speaker ID first."
    if not consent:
        return index, prompt_markdown(index, speaker), audio, "⚠️ Tick the consent box first."
    if audio is None:
        return index, prompt_markdown(index, speaker), audio, "⚠️ Record something first (press the microphone)."

    sample_rate, data = audio
    if data.ndim > 1:
        data = data.mean(axis=1).astype(data.dtype)  # stereo -> mono
    if len(data) < sample_rate * 0.2:
        return index, prompt_markdown(index, speaker), audio, "⚠️ That recording is too short. Try again."

    item = PLAN[index]
    speaker_dir = RECORDINGS_DIR / speaker
    speaker_dir.mkdir(parents=True, exist_ok=True)
    take = sum(1 for _ in speaker_dir.glob(f"{item['plan_id']}_take*.wav")) + 1
    path = speaker_dir / f"{item['plan_id']}_take{take}.wav"
    sf.write(path, np.asarray(data), sample_rate)
    append_label(item, source="human", speaker=speaker, file=path, take=take)

    next_index = min(index + 1, len(PLAN) - 1)
    return next_index, prompt_markdown(next_index, speaker), None, f"💾 Saved {path}"


# ---------- page layout ----------

with gr.Blocks(title="Syllable test-set recorder") as app:
    gr.Markdown("# 🎙️ Syllable test-set recorder")
    with gr.Row():
        speaker_box = gr.Textbox(label="Speaker ID (e.g. speaker_1, no real names needed)", scale=3)
        consent_box = gr.Checkbox(label="This speaker has agreed to be recorded", scale=2)
    index_state = gr.State(0)
    prompt = gr.Markdown(prompt_markdown(0, ""))
    mic = gr.Audio(sources=["microphone"], type="numpy", label="Record, listen back, then save")
    with gr.Row():
        back_btn = gr.Button("◀ Back")
        skip_btn = gr.Button("Skip ▶")
        save_btn = gr.Button("💾 Save & next", variant="primary")
    status = gr.Markdown()

    speaker_box.change(on_speaker_change, [speaker_box], [index_state, prompt, status])
    back_btn.click(lambda i, n: go(i, -1, n), [index_state, speaker_box], [index_state, prompt, mic, status])
    skip_btn.click(lambda i, n: go(i, +1, n), [index_state, speaker_box], [index_state, prompt, mic, status])
    save_btn.click(save, [index_state, speaker_box, consent_box, mic], [index_state, prompt, mic, status])


if __name__ == "__main__":
    app.launch(share=True)
