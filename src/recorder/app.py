"""Browser-based recorder for building the labelled test set.

Start from the project root:
 uv run python -m src.recorder.app

Output:
    data/recordings/<speaker>/<plan_id>_take<N>.wav
    data/recordings/labels.csv
"""

import csv
import re
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

from src.error_types import ERROR_TYPES_BY_ID
from src.labels import RECORDINGS_DIR, append_label, read_labels


PLAN_PATH = Path("data/recording_plan.csv")

with PLAN_PATH.open(encoding="utf-8", newline="") as f:
    PLAN = list(csv.DictReader(f))

if not PLAN:
    raise ValueError("The recording plan is empty.")

# Protect file writing from simultaneous submissions within this process.
SAVE_LOCK = threading.Lock()


# ---------- helpers ----------

def clean_speaker(name: str) -> str:
    """Convert a typed speaker ID into a safe folder name."""
    name = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")

    if name.startswith("tts_"):
        return f"human_{name}"

    return name


def recorded_ids(speaker: str) -> set[str]:
    """Return the plan items already recorded by this speaker."""
    return {
        row["plan_id"]
        for row in read_labels()
        if row["speaker"] == speaker and row["source"] == "human"
    }


def first_unrecorded(speaker: str) -> int:
    """Find the first item not yet recorded."""
    done = recorded_ids(speaker)

    for i, item in enumerate(PLAN):
        if item["plan_id"] not in done:
            return i

    # len(PLAN) represents the completed state.
    return len(PLAN)


def prompt_markdown(index: int, speaker: str) -> str:
    """Generate the instructions for the current item."""

    if index >= len(PLAN):
        done = recorded_ids(speaker) if speaker else set()
        missing = sum(1 for it in PLAN if it["plan_id"] not in done)

        if missing > 0:
            return f"""
# You reached the end of the list

**{missing}** item(s) are still unrecorded.
Click **⏭ Jump to first unrecorded** to continue.
"""

        return """
# 🎉 Thank you!

You have completed all the recordings!

Thank you so much for taking the time to participate
and help with this research project.

Your contribution is greatly appreciated.

You may now close this page.
"""
    item = PLAN[index]
    done = recorded_ids(speaker) if speaker else set()

    status = (
        "✅ Already recorded (saving again creates another take)"
        if item["plan_id"] in done
        else "Not recorded yet"
    )

    lines = [
        f"### Item {index + 1} of {len(PLAN)} · {len(done)} recorded",
        f"# {item['word']}",
    ]

    if item["kind"] == "correct":
        lines.append("## Say it **normally** ✔️")
    else:
        names = [
            ERROR_TYPES_BY_ID[e]["name"]
            for e in item["error_types"].split(";")
        ]

        lines += [
            f"## Say it **wrong**, like: “{item['say_like']}” ❌",
            f"Mistake type: **{', '.join(names)}**",
            f"Wrong syllable(s): **{item['wrong_syllables'].replace(';', ', ')}**",
        ]

    lines += [
        f"Correct sounds: `{item['correct_ipa']}`",
        f"Sounds to say: `{item['said_ipa']}`",
        f"*Status: {status}*",
    ]

    return "\n\n".join(lines)


def next_take_number(speaker_dir: Path, plan_id: str) -> int:
    """Find the next available take number without counting missing files."""

    pattern = re.compile(
        rf"^{re.escape(plan_id)}_take(\d+)\.wav$"
    )

    numbers = []

    for path in speaker_dir.iterdir():
        match = pattern.match(path.name)

        if match:
            numbers.append(int(match.group(1)))

    return max(numbers, default=0) + 1


# ---------- button actions ----------

def on_speaker_change(name: str):
    speaker = clean_speaker(name) if name else ""

    index = first_unrecorded(speaker) if speaker else 0

    return (
        index,
        prompt_markdown(index, speaker),
        "",
        None,
    )


def go(index: int, step: int, name: str):
    """Navigate backwards or forwards, including the completion screen."""

    speaker = clean_speaker(name) if name else ""

    index = max(0, min(len(PLAN), int(index) + step))

    return (
        index,
        prompt_markdown(index, speaker),
        None,
        "",
    )

def jump_to_unrecorded(name: str):
    """Jump to the first item this speaker has not recorded yet."""

    speaker = clean_speaker(name) if name else ""
    index = first_unrecorded(speaker) if speaker else 0

    return index, prompt_markdown(index, speaker), None, ""


def clear_take():
    """Discard the current (unsaved) recording so the speaker can redo it."""
    return None, "🔄 Redo recording."


def save(index: int, name: str, consent: bool, audio, last_saved_index):
    """Validate and save a recording, then advance to the next item."""

    speaker = clean_speaker(name) if name else ""

    if not speaker:
        return index, prompt_markdown(index, ""), audio, (
            "⚠️ Please enter a speaker ID."
        ), last_saved_index

    if not consent:
        return index, prompt_markdown(index, speaker), audio, (
            "⚠️ Please confirm that the speaker has given consent."
        ), last_saved_index

    if index >= len(PLAN):
        return index, prompt_markdown(index, speaker), None, (
            "You're at the end of the list. Use “Jump to first unrecorded” if anything is missing."
        ), last_saved_index

    if audio is None:
        return index, prompt_markdown(index, speaker), audio, (
            "⚠️ Please record something first (if you just recorded, wait a moment for it to finish uploading, then press Save again)."
        ), last_saved_index

    try:
        sample_rate, data = audio

        if sample_rate is None or int(sample_rate) <= 0:
            raise ValueError("Invalid audio sample rate.")

        if data is None:
            raise ValueError("No audio data received.")

        original_dtype = data.dtype
        data = np.asarray(data)

        if data.ndim == 2:
            data = data.mean(axis=1)

        if data.ndim != 1 or len(data) == 0:
            raise ValueError("The audio has an invalid shape.")

        # Convert integer audio to normalised floating-point audio.
        if np.issubdtype(original_dtype, np.integer):
            data = data.astype(np.float32) / np.iinfo(original_dtype).max
        else:
            data = data.astype(np.float32)

        if not np.isfinite(data).all():
            raise ValueError("The recording contains invalid audio values.")

        if len(data) < int(sample_rate * 0.2):
            raise ValueError("The recording is too short. Please try again.")

        peak = float(np.abs(data).max())

        if peak < 0.01:
            raise ValueError(
                "The recording seems silent. Check your microphone and try again."
            )

        # More than 1% of samples at full scale means the audio is clipping.
        if np.mean(np.abs(data) >= 0.999) > 0.01:
            raise ValueError(
                "The recording is too loud and distorted. Move back from the "
                "microphone or lower the input volume, then try again."
            )
        item = PLAN[index]

        with SAVE_LOCK:
            speaker_dir = RECORDINGS_DIR / speaker
            speaker_dir.mkdir(parents=True, exist_ok=True)

            take = next_take_number(speaker_dir, item["plan_id"])

            path = speaker_dir / f"{item['plan_id']}_take{take}.wav"
            temp_path = speaker_dir / f".{item['plan_id']}_take{take}.tmp.wav"

            try:
                # Write to a temporary file first.
                sf.write(temp_path, data, int(sample_rate))

                # Only expose the final filename once writing succeeds.
                temp_path.replace(path)

                append_label(
                    item,
                    source="human",
                    speaker=speaker,
                    file=path,
                    take=take,
                )

            except Exception:
                path.unlink(missing_ok=True)
                temp_path.unlink(missing_ok=True)
                raise

        # Move to the next item, or to the completion screen.
        next_index = index + 1

        return (
            next_index,
            prompt_markdown(next_index, speaker),
            None,
            f"💾 Successfully saved take {take}: {path.name}",
            index,
        )

    except Exception as e:
        return (
            index,
            prompt_markdown(index, speaker),
            audio,
            f"❌ Could not save recording: {str(e)}",
            last_saved_index,
        )


# ---------- page layout ----------

with gr.Blocks(title="Syllable test-set recorder") as app:

    gr.Markdown(
        """
        # 🎙️ Syllable test-set recorder

        Thank you for helping with this project!

        Please enter your speaker ID, confirm consent, and follow
        the instructions for each word.
        """
    )

    with gr.Row():
        speaker_box = gr.Textbox(
            label="Speaker ID",
            placeholder="e.g. speaker_01",
            scale=3,
        )

        consent_box = gr.Checkbox(
            label="I agree to participate in this recording task",
            scale=2,
        )

    index_state = gr.State(0)
    last_saved_state = gr.State(None)

    prompt = gr.Markdown(prompt_markdown(0, ""))

    mic = gr.Audio(
        sources=["microphone"],
        type="numpy",
        label="Record and listen back before saving",
    )

    with gr.Row():
        back_btn = gr.Button("◀ Back")
        skip_btn = gr.Button("Skip ▶")
        rerecord_btn = gr.Button("🔄 Redo recording")
        jump_btn = gr.Button("⏭ Jump to first unrecorded")
        save_btn = gr.Button(
            "💾 Save & next",
            variant="primary",
            interactive=False,
        )

    status = gr.Markdown()

    # Change speaker.
    speaker_box.submit(
        on_speaker_change,
        inputs=[speaker_box],
        outputs=[index_state, prompt, status, last_saved_state],
    )

    # Jump button
    jump_btn.click(
        jump_to_unrecorded,
        inputs=[speaker_box],
        outputs=[index_state, prompt, mic, status],
    )

    # Navigation.
    back_btn.click(
        lambda i, n: go(i, -1, n),
        inputs=[index_state, speaker_box],
        outputs=[index_state, prompt, mic, status],
    )

    skip_btn.click(
        lambda i, n: go(i, +1, n),
        inputs=[index_state, speaker_box],
        outputs=[index_state, prompt, mic, status],
    )

    # Discard the current unsaved take (redo recording).
    rerecord_btn.click(
        clear_take,
        inputs=None,
        outputs=[mic, status],
    )

    # Save and advance.
    save_btn.click(
        save,
        inputs=[
            index_state,
            speaker_box,
            consent_box,
            mic,
            last_saved_state,
        ],
        outputs=[
            index_state,
            prompt,
            mic,
            status,
            last_saved_state,
        ],
    )

    # Keep Save disabled until the recording has finished uploading (the public
    # share link is slow, and saving too early finds no audio).
    mic.start_recording(
        lambda: gr.update(interactive=False),
        inputs=None,
        outputs=[save_btn],
    )
    mic.change(
        lambda a: gr.update(interactive=a is not None),
        inputs=[mic],
        outputs=[save_btn],
    )


if __name__ == "__main__":
    app.queue()
    app.launch(share=True)
