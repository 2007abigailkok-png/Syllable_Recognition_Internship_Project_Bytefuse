"""Phoneme-level timestamps and confidence from a wav2vec2 CTC model (greedy decoding).

Usage (from the project root):
    uv run python -m src.confidence data/samples/banana.wav
    uv run python -m src.confidence data/samples/*.wav --model exp_hlr_lv60_base_full

How it works
------------
1. The model gives logits of shape (frames, vocab), one row per 20 ms. Softmax over the vocab
   axis turns each row into probabilities.
2. Greedy CTC decoding = take the argmax token in every frame, merge runs of identical
   neighbouring tokens, then drop blanks. Here we do the same but keep, for each surviving
   token, the frames of its run. A blank frame between two identical tokens keeps them as two
   separate tokens (CTC's rule for double letters), exactly as in normal decoding.
3. Our vocabulary is IPA *characters*, and split_ipa() glues some of them into one phoneme
   (t + tie bar + ʃ -> tʃ, a + ɪ -> aɪ). split_ipa_spans() tells us which character tokens
   formed each phoneme, so the phoneme gets the frames of all its character tokens.
4. For each phoneme, over those frames (only frames where a token of that phoneme was the
   argmax, never blank frames):
     confidence     = mean softmax probability of the predicted token
     min_confidence = lowest such probability
     margin         = mean of (best probability - second-best probability); the second-best
                      is often blank, which is the realistic competitor
     start / end    = first frame's start time / last frame's end time, in seconds

What the numbers are NOT
------------------------
* The confidence is the model's own frame-level softmax probability, averaged. It is an
  approximate, uncalibrated score: 0.9 does not mean "90% of such phonemes are correct".
  CTC models are often over-confident, and nothing here was calibrated against human labels.
* CTC is "peaky": the model usually spikes on a phoneme for only 1-2 frames and says blank
  in between. So start/end cover just those spike frames (often 20-40 ms) and are NOT true
  phoneme boundaries. They tell you roughly WHERE a phoneme was detected, not how long it was.
* Frame t is reported as [t * 0.02, (t + 1) * 0.02) seconds. The model's receptive field is
  wider (25 ms) and the spike can sit slightly off the sound's true centre.
"""

import argparse

import numpy as np

from src.models.mrrubino_phoneme import DROP, split_ipa_spans


def ctc_phoneme_confidence(probs: np.ndarray, id_to_char: dict[int, str], blank_id: int,
                           seconds_per_frame: float, time_offset: float = 0.0) -> list[dict]:
    """Greedy-decode `probs` (frames x vocab, rows sum to 1) into phonemes with confidence.

    Returns one dict per phoneme, in time order:
        phoneme, start, end (seconds), confidence, min_confidence, margin, start_frame, end_frame
    `time_offset` seconds are subtracted from the times (to undo the silence load_audio adds);
    times are clamped at 0. end_frame is exclusive.
    """
    best = probs.argmax(axis=-1)                         # greedy choice per frame

    # Merge runs of identical argmax tokens -> one entry per CTC token (blanks dropped).
    tokens = []                                          # (token id, first frame, last frame + 1)
    t = 0
    while t < len(best):
        end = t
        while end < len(best) and best[end] == best[t]:
            end += 1
        if best[t] != blank_id:
            tokens.append((int(best[t]), t, end))
        t = end

    # Group character tokens into phonemes the same way split_ipa() does for transcribe().
    chars = [id_to_char[token_id] for token_id, _, _ in tokens]
    results = []
    for phone, first, last in split_ipa_spans(chars):
        # skip tokens inside the span that are not sounds (spaces, stress marks)
        runs = [tokens[i] for i in range(first, last + 1)
                if chars[i] not in DROP and not chars[i].isspace()]
        frames = np.concatenate([np.arange(start, end) for _, start, end in runs])

        picked = probs[frames, best[frames]]             # probability of the predicted token
        top2 = np.sort(probs[frames], axis=-1)[:, -2:]   # [second best, best] per frame
        start_frame, end_frame = runs[0][1], runs[-1][2]
        results.append({
            "phoneme": phone,
            "start": max(0.0, start_frame * seconds_per_frame - time_offset),
            "end": max(0.0, end_frame * seconds_per_frame - time_offset),
            "confidence": float(picked.mean()),
            "min_confidence": float(picked.min()),
            "margin": float((top2[:, 1] - top2[:, 0]).mean()),
            "start_frame": start_frame,
            "end_frame": end_frame,
        })
    return results


def main() -> None:
    from src.audio import PAD_SECONDS, load_audio
    from src.models import MODELS, load_model

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="audio files (wav/flac)")
    parser.add_argument("--model", default="exp_hlr_lv60_base_full", choices=list(MODELS))
    args = parser.parse_args()

    model = load_model(args.model)
    if not hasattr(model, "transcribe_with_confidence"):
        raise SystemExit(f"{args.model} does not support confidence (only the CTC experiment/mrrubino models do).")
    print(f"model: {model.name} on {model.device}")

    for path in args.files:
        audio = load_audio(path)                         # padded, exactly as transcribe uses it
        rows = model.transcribe_with_confidence(audio, time_offset=PAD_SECONDS)
        agrees = [r["phoneme"] for r in rows] == model.transcribe(audio)

        print(f"\n{path}   (duration {len(audio) / 16_000 - 2 * PAD_SECONDS:.2f}s, "
              f"matches transcribe(): {'yes' if agrees else 'NO - BUG'})")
        print(f"{'phoneme':<8}{'start':>7}{'end':>7}{'conf':>7}{'min':>7}{'margin':>8}")
        for r in rows:
            print(f"{r['phoneme']:<8}{r['start']:>7.2f}{r['end']:>7.2f}"
                  f"{r['confidence']:>7.2f}{r['min_confidence']:>7.2f}{r['margin']:>8.2f}")


if __name__ == "__main__":
    main()
