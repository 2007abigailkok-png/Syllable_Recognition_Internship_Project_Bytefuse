"""Score a model: run it on the labelled recordings, check each result,
and compare the checker's verdicts with the true labels.

    uv run python -m src.evaluate                      # wav2vec2 (lv60) on all recordings
    uv run python -m src.evaluate --model vitouphy     # another model (see src/models/__init__.py)
    uv run python -m src.evaluate --model all          # every model, one after another
    uv run python -m src.evaluate --source tts         # synthetic recordings only
    uv run python -m src.evaluate --strict             # strict vowel matching
    uv run python -m src.evaluate --oracle             # no model: test the checker itself
    uv run python -m src.evaluate --dictionary lwazi   # accept only Lwazi (South African) pronunciations
    uv run python -m src.evaluate --dictionary both    # accept CMU or Lwazi pronunciations

Model outputs are cached in results/transcriptions/, so re-scoring is fast.
Use --refresh to re-run the model (e.g. after changing audio processing).

SCORES (counted per syllable, so a 3-syllable word gives 3 judgements):
  catch rate        = of the syllables that really were wrong, % the checker flagged
  false alarm rate  = of the syllables that were actually fine, % the checker flagged
  precision         = of the syllables the checker flagged, % that really were wrong
  F1 score          = harmonic mean of precision and catch rate (1.0 is perfect)

PHONEME ERROR RATE (counted per phoneme, after the checker's cleaning and alignment):
  (substitutions + deletions + insertions) / number of correct phonemes
  Can exceed 100% when the model inserts many extra sounds.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from src.checker import check
from src.error_types import ERROR_TYPES_BY_ID
from src.labels import read_labels
from src.models import MODELS, load_model
from src.phonemes import word_syllables

RESULTS_DIR = Path("results")
CACHE_DIR = RESULTS_DIR / "transcriptions"


# ---------- running the model (with a cache) ----------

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
        model = load_model(model_key)
        for k, path in enumerate(todo, start=1):
            if not Path(path).is_file():
                print(f' Skipping missing recording: {path}')
                continue

            try:
                audio = load_audio(path)
                cache[path] = " ".join(model.transcribe(audio))
            except(OSError, RuntimeError) as e:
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

    phonemes = sum(int(r["phonemes"]) for r in results)
    phoneme_errors = sum(int(r["substitutions"]) + int(r["deletions"]) + int(r["insertions"]) for r in results)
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
    print(f"  Phoneme error rate {pct(overall['phoneme_error_rate'])}   (substituted + deleted + inserted, per correct phoneme)")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["tts", "human", "nchlt", "all"], default="all")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="lv60",
                        help="which model to score (default: lv60)")
    parser.add_argument("--strict", action="store_true", help="strict vowel matching")
    parser.add_argument("--oracle", action="store_true", help="use the planned sounds instead of a model")
    parser.add_argument("--refresh", action="store_true", help="re-run the model, ignoring the cache")
    parser.add_argument('--noisy', action='store_true', help='evaluate the noisy recordings.')
    parser.add_argument('--snr', choices=['5', '10', '20', 'all'], default= None, help='snr level for noisy recordings.')
    parser.add_argument("--dictionary", choices=["cmu", "lwazi", "both"], default="cmu",
                        help="which pronunciations count as correct (default: cmu)")

    args = parser.parse_args()

    if args.snr is not None and not args.noisy:
        raise ValueError('Cannot evaluate SNR for non-noisy recordings.')

    if args.noisy:
        if args.snr == 'all' or args.snr is None:
            snr = ['5', '10', '20']
        else:
            snr = [args.snr]
    else:
        snr = [None]


    original_rows = [
        r for r in read_labels()
        if args.source == "all" or r["source"] == args.source
    ]

    if not original_rows:
        print("No recordings found for that source.")
        return

    if args.oracle and args.noisy:
        raise ValueError('Oracle evaluation does not use noisy recordings.')

    elif args.oracle:
        heard_for = {r["file"]: r["said_ipa"].replace("|", " ") for r in original_rows}
        evaluate_one(original_rows, heard_for, "oracle", args)
        return


    for snr_level in snr:

        if args.noisy:
            rows = make_noisy_rows(original_rows, snr_level)
            print(f"\nEvaluating SNR {snr_level} dB")
        else:
            rows = original_rows

        if not rows:
            print(f"No recordings found for SNR {snr_level}")
            continue

        print(f"Evaluating {len(rows)} recordings")

        for key in (MODELS if args.model == "all" else [args.model]):

            cache_suffix = (f'_noisy_snr_{snr_level}' if args.noisy else '')
            try:
                heard_for = get_transcriptions(rows, key, args.refresh, cache_suffix)
            except FileNotFoundError as e:
                if args.model != "all":
                    raise
                print(f"Skipping {key}: {e}")   # e.g. mrrubino_cont before it has been trained
                continue

           # Only evaluate recordings for which we have a transcription.
            valid_rows = [r for r in rows if r['file'] in heard_for]

            if not valid_rows:
                print('No recordings have usable transcriptions.')
                continue

            skipped = len(rows) - len(valid_rows)
            if skipped:
                print(f'Skipped {skipped} recordings without transcriptions.')

            evaluate_one(valid_rows, heard_for, MODELS[key][0], args, snr_level)


def make_noisy_rows(original_rows, snr_level):
    noisy_rows = []


    for r in original_rows:
        if r["source"] != "human" and r['source'] != 'tts':
            continue

        relative_path = Path(r["file"]).relative_to("data/recordings")

        speaker = relative_path.parts[0]
        filename = Path(*relative_path.parts[1:])

        noisy_path = (
            Path("data/recordings_noisy")
            / speaker
            / f"snr_{snr_level}"
            / filename
        )

        if noisy_path.is_file():
            new_row = r.copy()
            new_row["file"] = str(noisy_path)
            noisy_rows.append(new_row)

    print("\nMatching recordings:", len(noisy_rows))
    return noisy_rows

def evaluate_one(rows: list[dict], heard_for: dict[str, str], name: str, args, snr_level=None) -> None:
    """Check every recording against what the model heard, print and save the scores."""
    if not rows:
        print('No recordings to evaluate.')
        return

    results, missing = [], set()
    for r in rows:
        heard = heard_for[r["file"]]
        try:
            c = check(r["word"], heard.split(), strict=args.strict, dictionary=args.dictionary)
        except KeyError:
            missing.add(r["word"])      # word not in the chosen dictionary
            continue
        results.append({
            "source": r["source"], "speaker": r["speaker"], "plan_id": r["plan_id"],
            "word": r["word"], "kind": r["kind"], "n_syllables": len(word_syllables(r["word"])),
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
        })

        if missing:
            n_skipped = sum(r["word"] in missing for r in rows)
            print(f"\nSkipped {n_skipped} recordings whose word is not in the "
                    f"{args.dictionary} dictionary: {', '.join(sorted(missing))}")
        if not results:
            print("No recordings left to evaluate.")
            return

        tag = f"{name}_{args.source}{'_strict' if args.strict else ''}"
        if args.dictionary != "cmu":
            tag += f"_{args.dictionary}"          # e.g. ..._lwazi  (cmu names stay unchanged)
        if args.noisy:
            tag += f'_noisy_snr_{snr_level}'

    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / f"checks_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    title = f"{name} · source={args.source} · vowels={'strict' if args.strict else 'lenient'}"

    if args.noisy:
        title += f" · SNR={snr_level} dB"

    table = report(results, title)

    print(f"\nSaved results/checks_{tag}.csv")
    if table:  # empty when every recording is correct (e.g. NCHLT)
        with (RESULTS_DIR / f"by_error_type_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
        print(f"Saved results/by_error_type_{tag}.csv")


if __name__ == "__main__":
    main()
