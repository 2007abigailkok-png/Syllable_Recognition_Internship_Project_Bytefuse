"""Final evaluation of the selected model on the 8 official NCHLT test speakers (500-507).

    uv run python -m src.final_eval

MODEL      exp-hlr2e-3-lv60-base-full (models/experiments_hlr2e-3/lv60__base_full/final). The
           checkpoint is only loaded for inference; it is never modified or retrained.
SPEAKERS   The 8 speakers in nchlt_eng.tst.xml (IDs 500-507). They are not in the training
           transcript (nchlt_eng.trn.xml, IDs 001-202), so they are in none of the splits in
           data/experiment_splits.json (train / val / the 20 test speakers), were never used to
           choose a checkpoint, and were never evaluated before this script was written.
RECORDINGS The same sampling rule as src/nchlt.py (`eligible`): single-word recordings whose word is
           in the pronunciation dictionary and has 1-4 syllables. Every eligible recording is used
           (no random sampling), so the set is fully determined by the corpus.
SETTINGS   Identical to the report's headline scores: lenient vowels, the CMU dictionary
           (evaluate.py's default), and the unchanged `check()` / `score()` code in src/evaluate.py.

Every recording is said correctly, so every syllable the checker flags is a false alarm. Catch rate,
precision and F1 need wrongly pronounced syllables and are therefore not defined for this set
(they are written as n/a, as for the existing NCHLT-only evaluations).

SAFEGUARDS
  * Refuses to start unless the speakers are exactly 500-507, none is in the training transcript or
    in any split, and none appears in labels.csv, the validation names saved with the checkpoint, or
    data/nchlt_sample.csv.
  * Refuses to run twice (the first run is the final evaluation) unless --allow-rerun is given.
  * Nothing is added to data/recordings/labels.csv, and every output goes to results/final_eval/, so
    the report's existing plots and tables (which read results/checks_*.csv) are unchanged.

OUTPUTS
  data/final_eval/nchlt_tst/                       the extracted audio (only the eligible recordings)
  results/transcriptions/<model>_final_nchlt_tst.csv  cached model output
  results/final_eval/checks_<model>_nchlt_final.csv   per-recording check results (same columns as the others)
  results/final_eval/per_speaker.csv                  per-speaker scores
  results/final_eval/final_eval_summary.json          everything the report's "Final Model Performance" section shows
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from argparse import Namespace
from datetime import datetime
from pathlib import Path

from src import evaluate
from src.labels import read_labels
from src.nchlt import NCHLT_DIR, SAMPLE_INFO_PATH, ZIP_PATH, eligible

MODEL_KEY = "exp_hlr_lv60_base_full"           # key in src/models/__init__.py
MODEL_NAME = "exp-hlr2e-3-lv60-base-full"
CHECKPOINT = Path("models/experiments_hlr2e-3/lv60__base_full/final")
METRICS_PATH = Path("models/experiments_hlr2e-3/lv60__base_full/metrics.json")
TRN_XML = NCHLT_DIR / "nchlt_eng/transcriptions/nchlt_eng.trn.xml"
TST_XML = NCHLT_DIR / "nchlt_eng/transcriptions/nchlt_eng.tst.xml"
SPLIT_PATH = Path("data/experiment_splits.json")
FINAL_SPEAKERS = [str(i) for i in range(500, 508)]

AUDIO_DIR = Path("data/final_eval/nchlt_tst")
OUT_DIR = Path("results/final_eval")
SUMMARY_PATH = OUT_DIR / "final_eval_summary.json"
CACHE_SUFFIX = "_final_nchlt_tst"
SOURCE_TAG = "nchlt_final"

# The settings of the report's headline scores. Do not change them for this evaluation.
STRICT = False
DICTIONARY = "cmu"
BOOTSTRAP_SEED = 0
BOOTSTRAP_SAMPLES = 2000


# ---------- independence checks ----------

def speakers_and_audio(xml_path: Path) -> tuple[set[str], set[str]]:
    root = ET.parse(xml_path).getroot()
    speakers = {s.get("id") for s in root.iter("speaker")}
    audio = {r.get("audio") for r in root.iter("recording")}
    return speakers, audio


def verify_independence() -> dict:
    """Stop (raise) if the final speakers could have been used anywhere. Returns what was checked."""
    problems = []
    tst_speakers, tst_audio = speakers_and_audio(TST_XML)
    trn_speakers, trn_audio = speakers_and_audio(TRN_XML)
    if sorted(tst_speakers) != FINAL_SPEAKERS:
        problems.append(f"{TST_XML.name} has speakers {sorted(tst_speakers)}, expected {FINAL_SPEAKERS}")
    if tst_speakers & trn_speakers:
        problems.append(f"speakers in both transcripts: {sorted(tst_speakers & trn_speakers)}")
    if tst_audio & trn_audio:
        problems.append("recordings in both transcripts")

    splits = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    in_splits = set(FINAL_SPEAKERS) & {s for group in splits.values() for s in group}
    if in_splits:
        problems.append(f"final speakers found in experiment_splits.json: {sorted(in_splits)}")

    sample_speakers = {r["speaker_id"] for r in csv.DictReader(SAMPLE_INFO_PATH.open(encoding="utf-8"))}
    if sample_speakers & set(FINAL_SPEAKERS):
        problems.append(f"final speakers found in {SAMPLE_INFO_PATH}")

    labelled = {r["speaker"] for r in read_labels()}
    if labelled & {f"nchlt_{s}" for s in FINAL_SPEAKERS}:
        problems.append("final speakers found in data/recordings/labels.csv")

    # The recordings the checkpoint was validated on are saved in its metrics.json
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    saved_names = metrics.get("val_ssl_names", []) + metrics.get("val_ctc_names", [])
    if any(f"/audio/{s}/" in name for name in saved_names for s in FINAL_SPEAKERS):
        problems.append("final speakers found among the checkpoint's validation recordings")
    if metrics["speakers"] != {"test": len(splits["test"]), "val": len(splits["val"]), "train": len(splits["train"])}:
        problems.append("the checkpoint's recorded speaker counts do not match experiment_splits.json")

    if problems:
        raise SystemExit("The final-evaluation speakers are not independent; stopping.\n  - " + "\n  - ".join(problems))
    return {"final_speakers": FINAL_SPEAKERS, "train_speakers": len(splits["train"]),
            "val_speakers": len(splits["val"]), "test_speakers": len(splits["test"]),
            "train_transcript_speakers": len(trn_speakers)}


# ---------- recordings ----------

def build_rows() -> list[dict]:
    """One row per eligible recording of the final speakers, in the schema evaluate.py expects."""
    rows = []
    for spk in ET.parse(TST_XML).getroot().iter("speaker"):
        for rec in spk.iter("recording"):
            item = {"text": rec.findtext("orth").strip().lower()}
            if not eligible(item):
                continue
            audio = rec.get("audio")
            rows.append({
                "source": "nchlt", "speaker": f"nchlt_{spk.get('id')}", "plan_id": f"nchlt_{Path(audio).stem}",
                "word": item["text"], "kind": "correct", "wrong_syllables": "", "error_types": "",
                "said_ipa": "", "file": str(AUDIO_DIR / audio), "audio": audio,
            })
    return sorted(rows, key=lambda r: (r["speaker"], r["file"]))


def extract_audio(rows: list[dict]) -> None:
    with zipfile.ZipFile(ZIP_PATH) as z:
        for r in rows:
            if not Path(r["file"]).exists():
                z.extract(r["audio"], AUDIO_DIR)


def training_prompt_overlap(words: list[str]) -> dict:
    """How many of the evaluated words are also whole prompts read by the training speakers (a fact about
    the corpus: NCHLT speakers read overlapping prompt lists, so these speakers are new but the words are not)."""
    train_ids = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["train"])
    prompts = {rec.findtext("orth").strip().lower()
               for spk in ET.parse(TRN_XML).getroot().iter("speaker") if spk.get("id") in train_ids
               for rec in spk.iter("recording")}
    seen = sum(w in prompts for w in words)
    return {"recordings_whose_word_is_a_training_prompt": seen, "share": seen / len(words),
            "training_speakers_used_for_this_check": len(train_ids)}


# ---------- statistics ----------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return centre - half, centre + half


def per_bootstrap(results: list[dict]) -> tuple[float, float]:
    """95% interval for the phoneme error rate, resampling recordings."""
    rng = random.Random(BOOTSTRAP_SEED)
    errors = [int(r["per_substitutions"]) + int(r["per_deletions"]) + int(r["per_insertions"]) for r in results]
    phonemes = [int(r["per_phonemes"]) for r in results]
    values = []
    for _ in range(BOOTSTRAP_SAMPLES):
        idx = [rng.randrange(len(results)) for _ in results]
        values.append(sum(errors[i] for i in idx) / sum(phonemes[i] for i in idx))
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def group_scores(results: list[dict]) -> dict:
    """The report's scores for a group of recordings, plus counts."""
    s = evaluate.score(results)
    syllables = sum(int(r["n_syllables"]) for r in results)
    flagged = sum(len([x for x in r["pred_wrong_syllables"].split(";") if x]) for r in results)
    return {
        "recordings": len(results), "syllables": syllables, "flagged_syllables": flagged,
        "false_alarm_rate": s["false_alarm_rate"], "phoneme_error_rate": s["phoneme_error_rate"],
        # PER counts are against the planned sounds (the per_* columns). Every recording in this set is
        # correct, so these equal the older counts against the correct word.
        "phonemes": sum(int(r["per_phonemes"]) for r in results),
        "phoneme_errors": sum(int(r["per_substitutions"]) + int(r["per_deletions"]) + int(r["per_insertions"])
                              for r in results),
        "substitutions": sum(int(r["per_substitutions"]) for r in results),
        "deletions": sum(int(r["per_deletions"]) for r in results),
        "insertions": sum(int(r["per_insertions"]) for r in results),
        "words_passed_with_no_flags": sum(not r["pred_wrong_syllables"] for r in results) / len(results),
    }


# ---------- provenance ----------

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-rerun", action="store_true",
                        help="run again even though a final evaluation already exists (overwrites its outputs)")
    args = parser.parse_args()

    if SUMMARY_PATH.exists() and not args.allow_rerun:
        sys.exit(f"{SUMMARY_PATH} already exists: the final evaluation has been run. "
                 f"Pass --allow-rerun only to reproduce it with identical settings.")

    independence = verify_independence()
    rows = build_rows()
    print(f"Final evaluation speakers: {', '.join(FINAL_SPEAKERS)} (independence checks passed)")
    print(f"Eligible single-word recordings: {len(rows)} from {len({r['speaker'] for r in rows})} speakers")
    extract_audio(rows)

    heard_for = evaluate.get_transcriptions(rows, MODEL_KEY, refresh=False, cache_suffix=CACHE_SUFFIX)
    missing = [r["file"] for r in rows if r["file"] not in heard_for]
    if missing:
        sys.exit(f"{len(missing)} recordings have no transcription (e.g. {missing[0]}); stopping rather than "
                 f"evaluating a partial set.")

    eval_args = Namespace(strict=STRICT, dictionary=DICTIONARY, source=SOURCE_TAG, noisy=False, filtered=False)
    evaluate.evaluate_one(rows, heard_for, MODEL_NAME, eval_args, results_dir=OUT_DIR)

    checks_path = OUT_DIR / f"checks_{MODEL_NAME}_{SOURCE_TAG}.csv"
    results = list(csv.DictReader(checks_path.open(encoding="utf-8")))
    for r in results:
        r["n_syllables"] = int(r["n_syllables"])  # evaluate.score() expects a number, as when it checks live
    if len(results) != len(rows):
        sys.exit(f"{len(rows) - len(results)} recordings were skipped by the checker; stopping.")

    overall = group_scores(results)
    fa_k = overall["flagged_syllables"]
    overall["false_alarm_ci95_syllable_wilson"] = wilson(fa_k, overall["syllables"])
    overall["phoneme_error_rate_ci95_bootstrap"] = per_bootstrap(results)

    speakers = sorted({r["speaker"] for r in results})
    per_speaker = {s: group_scores([r for r in results if r["speaker"] == s]) for s in speakers}
    by_syllables = {str(n): group_scores([r for r in results if int(r["n_syllables"]) == n])
                    for n in sorted({int(r["n_syllables"]) for r in results})}

    with (OUT_DIR / "per_speaker.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        columns = ["speaker", "recordings", "syllables", "flagged_syllables", "false_alarm_rate",
                   "phonemes", "phoneme_errors", "phoneme_error_rate", "words_passed_with_no_flags"]
        writer.writerow(columns)
        for s, g in per_speaker.items():
            writer.writerow([s] + [g[c] for c in columns[1:]])

    summary = {
        "model": MODEL_NAME, "checkpoint": str(CHECKPOINT),
        "checkpoint_files_sha256": {p.name: sha256_of(p) for p in sorted(CHECKPOINT.iterdir()) if p.is_file()},
        "settings": {"strict_vowels": STRICT, "dictionary": DICTIONARY, "noise": None,
                     "recordings": "every single-word recording in the dictionary with 1-4 syllables (src.nchlt.eligible)"},
        "speakers": speakers, "n_speakers": len(speakers), "n_recordings": len(results),
        "corpus_recordings_of_final_speakers": sum(1 for _ in ET.parse(TST_XML).getroot().iter("recording")),
        "overall": overall, "per_speaker": per_speaker, "by_syllable_count": by_syllables,
        "not_defined": "catch rate, precision and F1: the set has no wrongly pronounced syllables",
        "independence": independence,
        "vocabulary_overlap_with_training_prompts": training_prompt_overlap([r["word"] for r in results]),
        "provenance": {"run_at": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
                       "git": git_state(), "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSpeakers evaluated: {len(speakers)} ({', '.join(s.removeprefix('nchlt_') for s in speakers)})")
    print(f"Recordings evaluated: {len(results)} ({overall['syllables']} syllables, {overall['phonemes']} phonemes)")
    lo, hi = overall["false_alarm_ci95_syllable_wilson"]
    plo, phi = overall["phoneme_error_rate_ci95_bootstrap"]
    print(f"False alarm rate: {overall['false_alarm_rate']:.1%} (95% CI {lo:.1%}-{hi:.1%}, syllables treated as independent)")
    print(f"Phoneme error rate: {overall['phoneme_error_rate']:.1%} (95% bootstrap CI {plo:.1%}-{phi:.1%})")
    print(f"Saved {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
