
"""Score a model: run it on the labelled recordings, check each result,
and compare the checker's verdicts with the true labels.

    uv run python -m src.evaluate                      # wav2vec2 (lv60) on all recordings
    uv run python -m src.evaluate --model vitouphy     # another model (see src/models/__init__.py)
    uv run python -m src.evaluate --model all          # every baseline model, one after another (not experiments)
    uv run python -m src.evaluate --model exp          # every experiment model (only runs when asked for explicitly)
    uv run python -m src.evaluate --model exp_mrrubino_base_head   # one experiment model
    uv run python -m src.evaluate --model exp_gentle_lv60_cpt_head_s300   # one gentle-variant checkpoint
    uv run python -m src.evaluate --source tts         # synthetic recordings only
    uv run python -m src.evaluate --strict             # strict vowel matching
    uv run python -m src.evaluate --oracle             # no model: test the checker itself
    uv run python -m src.evaluate --dictionary lwazi   # accept only Lwazi (South African) pronunciations
    uv run python -m src.evaluate --dictionary both    # accept CMU or Lwazi pronunciations

FILTERED RECORDINGS (only when explicitly requested with --filtered)
    uv run python -m src.evaluate --filtered           # clean recordings in data/recordings_filtered/clean

NOISY RECORDINGS
    uv run python -m src.evaluate --noisy                            # real + gaussian, all SNRs
    uv run python -m src.evaluate --noisy --noise-type real          # every real background noise file
    uv run python -m src.evaluate --noisy --noise-type real --noise-name traffic   # only noise files whose name contains "traffic"
    uv run python -m src.evaluate --noisy --noise-type gaussian --snr 10

Each real noise file (one per file in data/background_noise) is scored as its own
condition, and gaussian noise is one more condition. A summary table of every
condition is printed at the end.

Expected folders:
    real:      data/recordings_noisy/real/<speaker>/<noise file name>/snr_<level>/<recording>.wav
    gaussian:  data/recordings_noisy/guassian/<speaker>/snr_<level>/<recording>.wav

Model outputs are cached in results/transcriptions/, so re-scoring is fast.
Use --refresh to re-run the model (e.g. after changing audio processing).

SCORES (counted per syllable, so a 3-syllable word gives 3 judgements):
  catch rate        = of the syllables that really were wrong, % the checker flagged
  false alarm rate  = of the syllables that were actually fine, % the checker flagged
  precision         = of the syllables the checker flagged, % that really were wrong
  F1 score          = harmonic mean of precision and catch rate (1.0 is perfect)

PHONEME ERROR RATE (counted per phoneme, after the checker's cleaning and alignment):
  (substitutions + deletions + insertions) / number of planned phonemes
  The heard sounds are compared with the sounds the speaker was MEANT to say, so it
  measures the model, not the speaker: a deliberate mistake that the model reports
  correctly is NOT an error. The planned sounds are
    - mistake recordings: the deliberately wrong sounds from the recording plan (said_ipa)
    - correct recordings: the closest accepted pronunciation of the word
  A perfect model (--oracle) therefore scores exactly 0%. Can exceed 100% when the model
  inserts many extra sounds.
  The results files hold these counts in the per_* columns (per_phonemes, per_substitutions,
  per_deletions, per_insertions). The older phonemes / substitutions / deletions / insertions
  columns compare the heard sounds with the CORRECT word instead (deliberate mistakes included);
  they feed the where-do-errors-fall analyses, not the phoneme error rate.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from src.checker import check, phoneme_errors
from src.error_types import ERROR_TYPES_BY_ID
from src.labels import read_labels
from src.models import BASELINE_MODELS, EXPERIMENT_MODELS, MODELS, load_model

RESULTS_DIR = Path("results")
CACHE_DIR = RESULTS_DIR / "transcriptions"

NOISY_DIR = Path("data/recordings_noisy")
FILTERED_DIR = Path("data/recordings_filtered")

NOISE_FOLDERS = {"real": "real", "gaussian": "gaussian"}


# ---------- running the model (with a cache) ----------

_loaded = {"key": None, "model": None}


def get_model(model_key: str):
    """Load a model once and reuse it (only one model is kept in memory at a time)."""
    if _loaded["key"] != model_key:
        _loaded["model"] = None          # free the previous model first
        _loaded["model"] = load_model(model_key)
        _loaded["key"] = model_key
    return _loaded["model"]


def get_transcriptions(rows: list[dict], model_key: str, refresh: bool, cache_suffix='') -> dict[str, str]:
    """file path -> heard sounds (space-separated). Only runs the model on new files."""
    from src.audio import load_audio

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{MODELS[model_key][0]}{cache_suffix}.csv"
    cache = {}
    if cache_path.exists() and not refresh:
        cache = {r["file"]: r["heard"] for r in csv.DictReader(cache_path.open(encoding="utf-8"))}

    todo = [r["file"] for r in rows if r["file"] not in cache]
    if todo:
        print(f"Running model on {len(todo)} new recordings (cached: {len(cache)})...")
        model = get_model(model_key)
        for k, path in enumerate(todo, start=1):
            if not Path(path).is_file():
                print(f' Skipping missing recording: {path}')
                continue

            try:
                audio = load_audio(path)
                cache[path] = " ".join(model.transcribe(audio))
            except (OSError, RuntimeError) as e:
                print(f'Skipping unreadable recording: {path} ({e})')

            if k % 50 == 0:
                print(f"  {k}/{len(todo)}")
        with cache_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "heard"])
            writer.writeheader()
            writer.writerows({"file": k, "heard": v} for k, v in cache.items())
    return cache


# ---------- scoring ----------

def as_set(s: str) -> set[str]:
    return {x for x in s.split(";") if x}


def score(results: list[dict]) -> dict:
    """Syllable-level counts and rates for a group of checked recordings."""
    tp = fp = fn = tn = 0
    for r in results:
        truth = {int(x) for x in as_set(r["true_wrong_syllables"])}
        pred = {int(x) for x in as_set(r["pred_wrong_syllables"])}
        for syl in range(1, r["n_syllables"] + 1):
            if syl in truth and syl in pred: tp += 1
            elif syl in truth: fn += 1
            elif syl in pred: fp += 1
            else: tn += 1

    # Phoneme error rate: heard sounds against the PLANNED sounds (the per_* columns), not the correct word.
    # Results files written before those columns existed have no true PER: report n/a rather than
    # falling back to the old, deliberate-mistakes-included counts.
    if all("per_phonemes" in r for r in results):
        phonemes = sum(int(r["per_phonemes"]) for r in results)
        phoneme_errors = sum(int(r["per_substitutions"]) + int(r["per_deletions"]) + int(r["per_insertions"])
                             for r in results)
    else:
        phonemes = phoneme_errors = 0
    f1_denominator = 2 * tp + fp + fn
    return {
        "recordings": len(results),
        "catch_rate": tp / (tp + fn) if tp + fn else None,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / f1_denominator if f1_denominator else None,
        "phoneme_error_rate": phoneme_errors / phonemes if phonemes else None,
    }


def pct(x) -> str:
    return "  n/a" if x is None else f"{x:5.0%}"


def report(results: list[dict], title: str) -> list[dict]:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    overall = score(results)
    mistakes = [r for r in results if r["kind"] == "mistake"]
    correct = [r for r in results if r["kind"] == "correct"]
    print(f"Recordings: {len(results)} ({len(mistakes)} with mistakes, {len(correct)} said correctly)\n")
    print(f"  Catch rate        {pct(overall['catch_rate'])}   (wrong syllables that were flagged)")
    print(f"  False alarm rate  {pct(overall['false_alarm_rate'])}   (fine syllables that were flagged)")
    print(f"  Precision         {pct(overall['precision'])}   (flagged syllables that really were wrong)")
    f1 = "  n/a" if overall["f1"] is None else f"{overall['f1']:5.2f}"
    print(f"  F1 score          {f1}   (harmonic mean of precision and catch rate)")
    print(f"  Phoneme error rate {pct(overall['phoneme_error_rate'])}   (substituted + deleted + inserted, per planned phoneme)")
    print(f"  Correct words passed with no flags: "
          f"{pct(sum(not r['pred_wrong_syllables'] for r in correct) / len(correct) if correct else None)}")
    print(f"  Mistake words with the error type named: "
          f"{pct(sum(bool(as_set(r['true_error_types']) & as_set(r['pred_error_types'])) for r in mistakes) / len(mistakes) if mistakes else None)}")

    print(f"\n  {'Error type':<26}{'Priority':<9}{'n':>4}  {'Caught':>6}  {'Named':>6}")
    by_type = defaultdict(list)
    for r in mistakes:
        for t in as_set(r["true_error_types"]):
            by_type[t].append(r)
    table = []
    order = {"High": 0, "Medium": 1, "Low": 2}
    for t in sorted(by_type, key=lambda t: (order[ERROR_TYPES_BY_ID[t]["priority"]], t)):
        rs = by_type[t]
        named = sum(t in as_set(r["pred_error_types"]) for r in rs) / len(rs)
        caught = score(rs)["catch_rate"]
        row = {"error_type": t, "priority": ERROR_TYPES_BY_ID[t]["priority"], "n": len(rs),
               "catch_rate": caught, "named_rate": named}
        table.append(row)
        print(f"  {ERROR_TYPES_BY_ID[t]['name']:<26}{row['priority']:<9}{len(rs):>4}  {pct(caught):>6}  {pct(named):>6}")

    speakers = sorted({r["speaker"] for r in results})
    if len(speakers) > 1:
        print(f"\n  {'Speaker':<16}{'Caught':>7}  {'False alarms':>12}")
        for s in speakers:
            sc = score([r for r in results if r["speaker"] == s])
            print(f"  {s:<16}{pct(sc['catch_rate']):>7}  {pct(sc['false_alarm_rate']):>12}")
    return table


# ---------- noisy recordings ----------

def short_label(stem: str) -> str:
    """Readable condition name for a noise file, e.g. '48307__greg-baumont__paris_porte_maillot_traffic'
    -> 'real_48307_paris_porte_maillot_traff'. Keeps the freesound id so labels stay unique."""
    parts = stem.split("__")
    if len(parts) >= 3:
        return f"real_{parts[0]}_{parts[-1][:24]}"
    return f"real_{stem[:32]}"


def noise_conditions(noise_type: str, name_filter: str | None = None) -> list[dict]:
    """The noise conditions to evaluate: one per real noise file found on disk, plus gaussian."""
    conditions = []

    if noise_type in ("real", "all"):
        real_dir = NOISY_DIR / NOISE_FOLDERS["real"]
        stems = sorted({d.name for d in real_dir.glob("*/*") if d.is_dir()}) if real_dir.is_dir() else []
        for stem in stems:
            if name_filter and name_filter.lower() not in stem.lower():
                continue
            conditions.append({"label": short_label(stem), "type": "real", "stem": stem})

    # --noise-name picks real noise files, so it leaves gaussian out
    if noise_type in ("gaussian", "all") and not name_filter:
        conditions.append({"label": "gaussian", "type": "gaussian", "stem": None})

    return conditions


def noisy_path(speaker: str, filename: Path, condition: dict, snr_level: str) -> Path:
    if condition["type"] == "real":
        return NOISY_DIR / NOISE_FOLDERS["real"] / speaker / condition["stem"] / f"snr_{snr_level}" / filename
    return NOISY_DIR / NOISE_FOLDERS["gaussian"] / speaker / f"snr_{snr_level}" / filename


def filtered_suffix(label: str, snr_level=None) -> str:
    """Cache/output name part for one filtered condition, e.g. _filtered_clean or _filtered_<noise>_snr_10."""
    return f"_filtered_{label}" + (f"_snr_{snr_level}" if snr_level else "")


def filtered_jobs(original_rows: list[dict]) -> list[tuple]:
    """(label, snr, rows) for the clean filtered recordings and for each real-noise category
    (one job per noise file and SNR level). Only recordings whose filtered file exists are kept.
    Each row keeps its original label; only the file path changes."""
    jobs = []
    clean = [{**r, "file": str(FILTERED_DIR / "clean" / r["speaker"] / Path(r["file"]).name)}
             for r in original_rows]
    clean = [r for r in clean if Path(r["file"]).is_file()]
    if clean:
        jobs.append(("clean", None, clean))

    real_dir = FILTERED_DIR / "real"
    stems = sorted({d.name for d in real_dir.glob("*/*") if d.is_dir()}) if real_dir.is_dir() else []
    for stem in stems:
        snr_levels = sorted({d.name.removeprefix("snr_") for d in real_dir.glob(f"*/{stem}/snr_*") if d.is_dir()})
        for snr_level in snr_levels:
            rows = []
            for r in original_rows:
                path = real_dir / r["speaker"] / stem / f"snr_{snr_level}" / Path(r["file"]).name
                if path.is_file():
                    rows.append({**r, "file": str(path)})
            if rows:
                jobs.append((short_label(stem), snr_level, rows))

    gauss_dir = FILTERED_DIR / "gaussian"   # change to "guassian" if that's how the folder is spelled
    if gauss_dir.is_dir():
        snr_levels = sorted({d.name.removeprefix("snr_") for d in gauss_dir.glob("*/snr_*") if d.is_dir()})
        for snr_level in snr_levels:
            rows = []
            for r in original_rows:
                path = gauss_dir / r["speaker"] / f"snr_{snr_level}" / Path(r["file"]).name
                if path.is_file():
                    rows.append({**r, "file": str(path)})
            if rows:
                jobs.append(("gaussian", snr_level, rows))

    print(f"Filtered conditions: {len(jobs)} (clean + real-noise categories x SNR)")
    return jobs


def make_noisy_rows(original_rows: list[dict], condition: dict, snr_level: str) -> list[dict]:
    """Point each human/tts row at its noisy copy for this noise condition and SNR level."""
    noisy_rows = []
    example = None

    for r in original_rows:
        if r["source"] not in ("human", "tts"):
            continue

        relative_path = Path(r["file"]).relative_to("data/recordings")
        speaker = relative_path.parts[0]
        filename = Path(*relative_path.parts[1:])

        path = noisy_path(speaker, filename, condition, snr_level)
        example = example or path

        if path.is_file():
            new_row = r.copy()
            new_row["file"] = str(path)
            noisy_rows.append(new_row)

    print(f"  {condition['label']} @ {snr_level} dB: {len(noisy_rows)} matching recordings")
    if not noisy_rows and example:
        print(f"    (looked for e.g. {example})")
    return noisy_rows


def print_summary(summary: list[dict], args) -> None:
    """One line per (model, noise condition, SNR), then save it as a CSV."""
    print(f"\n{'=' * 70}\nNOISY EVALUATION SUMMARY\n{'=' * 70}")
    print(f"{'Model':<14}{'Noise':<40}{'SNR':>4}{'n':>6}  {'Catch':>5}  {'FalseAl':>7}  {'F1':>5}  {'PER':>5}")
    for s in summary:
        f1 = "  n/a" if s["f1"] is None else f"{s['f1']:5.2f}"
        print(f"{s['model']:<14}{s['noise']:<40}{s['snr']:>4}{s['recordings']:>6}  "
              f"{pct(s['catch_rate'])}  {pct(s['false_alarm_rate']):>7}  {f1}  {pct(s['phoneme_error_rate'])}")

    tag = f"{args.model}_{args.noise_type}_{args.source}"
    if args.noise_name:
        tag += f"_{args.noise_name}"
    if args.strict:
        tag += "_strict"
    if args.dictionary != "cmu":
        tag += f"_{args.dictionary}"
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"summary_noisy_{tag}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nSaved {path}")


# ---------- main ----------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["tts", "human", "nchlt", "all"], default="all")
    parser.add_argument("--model", choices=[*MODELS, "all", "exp"], default="lv60",
                        help="which model to score (default: lv60). 'all' = baseline models only; "
                             "'exp' = all experiment models; or name one model")
    parser.add_argument("--strict", action="store_true", help="strict vowel matching")
    parser.add_argument("--oracle", action="store_true", help="use the planned sounds instead of a model")
    parser.add_argument("--refresh", action="store_true", help="re-run the model, ignoring the cache")
    parser.add_argument("--noisy", action="store_true", help="evaluate the noisy recordings.")
    parser.add_argument("--snr", choices=["5", "10", "20", "all"], default=None,
                        help="snr level for noisy recordings.")
    parser.add_argument("--noise-type", choices=[*NOISE_FOLDERS, "all"], default="all",
                        help="which kind of noisy recordings to evaluate (only with --noisy; default: all)")
    parser.add_argument("--noise-name", default=None,
                        help="only real noise files whose name contains this text (only with --noisy)")
    parser.add_argument("--dictionary", choices=["cmu", "lwazi", "both"], default="cmu",
                        help="which pronunciations count as correct (default: cmu)")
    parser.add_argument("--filtered", action="store_true",
                        help="evaluate only the filtered recordings in data/recordings_filtered/clean")

    args = parser.parse_args()

    if args.snr is not None and not args.noisy:
        raise ValueError("Cannot evaluate SNR for non-noisy recordings.")
    if (args.noise_type != "all" or args.noise_name) and not (args.noisy or args.filtered):
        raise ValueError("--noise-type and --noise-name only apply together with --noisy or --filtered.")
    if args.noise_name and args.noise_type == "gaussian":
        raise ValueError("--noise-name selects real noise files; it cannot be used with --noise-type gaussian.")
    if args.oracle and args.noisy:
        raise ValueError("Oracle evaluation does not use noisy recordings.")
    if args.filtered and (args.noisy or args.oracle):
        raise ValueError("--filtered cannot be combined with --noisy or --oracle.")

    original_rows = [
        r for r in read_labels()
        if args.source == "all" or r["source"] == args.source
    ]

    if not original_rows:
        print("No recordings found for that source.")
        return

    if args.oracle:
        heard_for = {r["file"]: r["said_ipa"].replace("|", " ") for r in original_rows}
        evaluate_one(original_rows, heard_for, "oracle", args)
        return

    # Work out what to evaluate: a list of (noise label, snr level, rows).
    jobs = []
    if args.filtered:
        jobs = filtered_jobs(original_rows)
    if args.noise_type == "gaussian":
        jobs = [j for j in jobs if j[0] == "gaussian"]
    elif args.noisy:
        snr =["5", "10", "20"] if args.snr in (None, "all") else [args.snr]
        conditions = noise_conditions(args.noise_type, args.noise_name)
        if not conditions:
            print("No noise conditions found. Check data/recordings_noisy/ and your --noise-type / --noise-name.")
            return

        print(f"\nLooking for noisy recordings ({len(conditions)} noise conditions x {len(snr)} SNR levels):")
        for condition in conditions:
            for snr_level in snr:
                rows = make_noisy_rows(original_rows, condition, snr_level)
                if rows:
                    jobs.append((condition["label"], snr_level, rows))
    else:
        jobs.append((None, None, original_rows))

    if not jobs:
        print("\nNo recordings found to evaluate.")
        return

    models_to_run = {"all": BASELINE_MODELS, "exp": EXPERIMENT_MODELS}.get(args.model, [args.model])
    summary = []
    for key in models_to_run:
        for label, snr_level, rows in jobs:

            if args.noisy:
                print(f"\nEvaluating {MODELS[key][0]} on {label}, SNR {snr_level} dB ({len(rows)} recordings)")
            else:
                print(f"Evaluating {len(rows)} recordings")

            if args.filtered:
                cache_suffix = filtered_suffix(label, snr_level)
            else:
                cache_suffix = f"_noisy_{label}_snr_{snr_level}" if args.noisy else ""
            try:
                heard_for = get_transcriptions(rows, key, args.refresh, cache_suffix)
            except FileNotFoundError as e:
                if args.model not in ("all", "exp"):
                    raise
                print(f"Skipping {key}: {e}")   # e.g. mrrubino_cont before it has been trained
                break                           # no point retrying this model for the other conditions

            # Only evaluate recordings for which we have a transcription.
            valid_rows = [r for r in rows if r["file"] in heard_for]

            if not valid_rows:
                print("No recordings have usable transcriptions.")
                continue

            skipped = len(rows) - len(valid_rows)
            if skipped:
                print(f"Skipped {skipped} recordings without transcriptions.")

            overall = evaluate_one(valid_rows, heard_for, MODELS[key][0], args, snr_level, label)
            if args.noisy and overall:
                summary.append({"model": MODELS[key][0], "noise": label, "snr": snr_level, **overall})

    if summary:
        print_summary(summary, args)


def evaluate_one(rows: list[dict], heard_for: dict[str, str], name: str, args,
                 snr_level=None, noise_label=None, results_dir: Path | None = None) -> dict | None:
    """Check every recording against what the model heard, print and save the scores.
    Results go to `results_dir` (default: results/). Returns the overall scores (or None if nothing could be evaluated)."""
    out_dir = RESULTS_DIR if results_dir is None else results_dir
    if not rows:
        print("No recordings to evaluate.")
        return None

    results, missing = [], set()
    for r in rows:
        heard = heard_for[r["file"]]
        try:
            c = check(r["word"], heard.split(), strict=args.strict, dictionary=args.dictionary)
        except KeyError:
            missing.add(r["word"])      # word not in the chosen dictionary
            continue
        # Phoneme error rate counts: heard sounds against what the speaker was planned to say
        p = phoneme_errors(r["word"], r["kind"], r["said_ipa"], heard.split(),
                           strict=args.strict, dictionary=args.dictionary, checked=c)
        results.append({
            "source": r["source"], "speaker": r["speaker"], "plan_id": r["plan_id"],
            "word": r["word"], "kind": r["kind"], "n_syllables": c.syllable_count,
            "true_wrong_syllables": r["wrong_syllables"], "true_error_types": r["error_types"],
            "heard_raw": heard, "expected_clean": " ".join(c.expected), "heard_clean": " ".join(c.heard),
            "pred_wrong_syllables": ";".join(map(str, c.wrong_syllables)),
            "pred_error_types": ";".join(sorted(c.error_types)),
            "differences": " | ".join(str(d) for d in c.differences),
            "matched_source": c.source,
            "phonemes": len(c.expected),
            "substitutions": sum(d.kind == "sub" for d in c.differences),
            "deletions": sum(d.kind == "del" for d in c.differences),
            "insertions": sum(d.kind == "ins" for d in c.differences),
            # the same counts against the PLANNED sounds: these give the phoneme error rate
            "per_phonemes": p.phonemes,
            "per_substitutions": p.substitutions,
            "per_deletions": p.deletions,
            "per_insertions": p.insertions,
        })

    if missing:
        n_skipped = sum(r["word"] in missing for r in rows)
        print(f"\nSkipped {n_skipped} recordings whose word is not in the "
              f"{args.dictionary} dictionary: {', '.join(sorted(missing))}")
    if not results:
        print("No recordings left to evaluate.")
        return None

    tag = f"{name}_{args.source}{'_strict' if args.strict else ''}"
    if args.dictionary != "cmu":
        tag += f"_{args.dictionary}"          # e.g. ..._lwazi  (cmu names stay unchanged)
    if args.noisy:
        tag += f"_noisy_{noise_label}_snr_{snr_level}"
    if args.filtered:
        tag += filtered_suffix(noise_label, snr_level)   # keeps filtered results apart from the normal ones

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"checks_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    title = f"{name} · source={args.source} · vowels={'strict' if args.strict else 'lenient'}"
    if args.noisy or args.filtered:
        title += f" · {noise_label} · SNR={snr_level} dB" if snr_level else f" · {noise_label}"

    table = report(results, title)

    print(f"\nSaved {out_dir / f'checks_{tag}.csv'}")
    if table:  # empty when every recording is correct (e.g. NCHLT)
        with (out_dir / f"by_error_type_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
        print(f"Saved {out_dir / f'by_error_type_{tag}.csv'}")

    return score(results)


if __name__ == "__main__":
    main()
