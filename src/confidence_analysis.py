"""How do child pronunciation correctness, model recognition correctness and model confidence relate?

    uv run python -m src.confidence_analysis --limit 100     # quick trial (random 100 clips)
    uv run python -m src.confidence_analysis                 # all labelled clips

Every PREDICTED (heard) phoneme gets two yes/no labels:

  child correct?  the phoneme the speaker was asked to say (said_ipa) matches the TARGET word
  model correct?  the phoneme the model heard matches that said_ipa phoneme

giving four cases:
  1  child correct, model correct   the easy case: right sound, recognised
  2  child correct, model wrong     FALSE ALARM risk: a good pronunciation the model mis-heard
  3  child wrong,   model correct   the model correctly heard a real mistake
  4  child wrong,   model wrong     the model mis-heard a phoneme that was also wrong

!! said_ipa is NOT a transcription of what the speaker said. It is the pronunciation the speaker
!! was INSTRUCTED to produce (written by hand in src/recording_plan.py). Only 45 of the TTS clips were
!! checked by ear; no human or NCHLT clip was. So "model wrong" really means "the model disagrees with
!! the intended pronunciation", which also includes speakers who did not say what was planned and
!! accent variation. Also, all speakers are adults, not children.

How the alignments are chained (so the labels do not depend on the model):
  target <-align-> said      gives each said phoneme its child-correct label. The target is the
                             accepted pronunciation (CMU/Lwazi) closest to SAID, not to the model output.
  said   <-align-> heard     gives each heard phoneme its model-correct label and its said partner.
Special cases, reported separately and never forced into a case:
  insertion   heard phoneme with no said partner: model wrong, child correctness undefined
  deleted     said phoneme with no heard partner: no confidence exists (split by child correctness)
  child-omitted  target phonemes the speaker left out never appear in said_ipa at all, so no
                 predicted phoneme can ever represent them; they are counted for context.

Uncertainty: bootstrap with 1,000 resamples, resampling whole CLIPS (the unit asked for) and, more
conservatively, whole SPEAKERS (clips of one speaker share voice, accent and microphone).

Outputs (results/): confidence_phonemes.csv (one row per heard phoneme, all fields needed to rebuild
the analysis), confidence_deleted.csv (one row per deleted said phoneme), and the summary tables
confidence_cases_summary.csv, confidence_cases_thresholds.csv, confidence_cases_auroc.csv,
confidence_cases_by_source.csv, confidence_cases_other.csv (used by report/passion_project.qmd).
"""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from src.audio import PAD_SECONDS, load_audio
from src.checker import GROUP_OF, align, check, clean_symbol, drop_coda_r
from src.models import load_model

MODEL_KEY = "exp_hlr_lv60_base_full"
MODEL_NAME = "exp-hlr2e-3-lv60-base-full"
CHECKPOINT_SUFFIX = "experiments_hlr2e-3/lv60__base_full/final"

LABELS = Path("data/recordings/labels.csv")
RESULTS = Path("results")
PHONEMES_CSV = RESULTS / "confidence_phonemes.csv"
DELETED_CSV = RESULTS / "confidence_deleted.csv"

THRESHOLDS = (0.50, 0.70, 0.80, 0.90, 0.95, 0.97, 0.98)
CASES = (1, 2, 3, 4)
N_BOOT = 1000

PHONEME_FIELDS = [
    "file", "source", "speaker", "kind", "word", "plan_id", "correct_ipa", "said_ipa", "target_used",
    "phoneme_index", "phoneme", "start", "end", "confidence", "min_confidence", "margin",
    "n_symbols", "said_symbol", "target_symbol", "child_correct", "model_correct", "case",
]
DELETED_FIELDS = ["file", "source", "speaker", "kind", "word", "plan_id", "said_symbol",
                  "target_symbol", "child_correct"]


# ---------------------------------------------------------------- alignment helpers

def clean_phonemes(phonemes: list[str]) -> tuple[list[str], list[int]]:
    """Clean phonemes like checker._compare does, remembering which phoneme (row) each cleaned
    symbol came from. One phoneme can become 0 (dropped), 1 or 2 symbols."""
    raw, row_of = [], []
    for row, p in enumerate(phonemes):
        for c in clean_symbol(p):
            raw.append(c)
            row_of.append(row)
    keep = drop_coda_r(raw)
    return [raw[i] for i in keep], [row_of[i] for i in keep]


def align_pairs(reference: list[str], hypothesis: list[str]) -> tuple[dict[int, tuple[int, str]], list[int]]:
    """Align with the checker's own alignment (lenient vowels, like check()).

    Returns ({hypothesis index: (reference index, 'match' | 'sub')}, [deleted reference indices]).
    A hypothesis index that is missing from the dict is an insertion."""
    form = lambda s: GROUP_OF.get(s, s)
    steps = align([form(s) for s in reference], [form(s) for s in hypothesis])
    pairs, deleted = {}, []
    for kind, i, j in steps:
        if kind in ("match", "sub"):
            pairs[j] = (i, kind)
        elif kind == "del":
            deleted.append(i)
    return pairs, deleted


def case_number(child_correct: bool | None, model_correct: bool) -> int | str:
    if child_correct is None:
        return "insertion"
    if child_correct:
        return 1 if model_correct else 2
    return 3 if model_correct else 4


# ---------------------------------------------------------------- running the model

def collect(limit: int | None) -> tuple[list[dict], list[dict], Counter]:
    model = load_model(MODEL_KEY)
    checkpoint = str(model.model.name_or_path)
    assert model.name == MODEL_NAME and checkpoint.endswith(CHECKPOINT_SUFFIX), (model.name, checkpoint)
    print(f"model: {model.name}\ncheckpoint: {checkpoint}")

    labelled = [r for r in csv.DictReader(LABELS.open(encoding="utf-8")) if Path(r["file"]).exists()]
    if limit:   # random (not first N, which would be a single speaker), same sample every run
        keep = set(random.Random(0).sample(range(len(labelled)), limit))
        labelled = [r for i, r in enumerate(labelled) if i in keep]

    phoneme_rows, deleted_rows = [], []
    counts = Counter({k: 0 for k in (        # always present in the output CSV, even when 0
        "clips_analysed", "clips_skipped_word_not_in_dictionaries", "target_phonemes",
        "target_phonemes_omitted_by_child", "said_phonemes", "heard_phonemes_cleaned_away",
        "heard_phonemes_cleaned_into_2_symbols")})
    for n, lab in enumerate(labelled, 1):
        rows = model.transcribe_with_confidence(load_audio(lab["file"]), time_offset=PAD_SECONDS)

        said_raw = lab["said_ipa"].replace("|", " ").split()
        try:
            best = check(lab["word"], said_raw)       # accepted pronunciation closest to SAID (not to the model)
        except KeyError:
            counts["clips_skipped_word_not_in_dictionaries"] += 1
            continue
        said, _ = clean_phonemes(said_raw)
        assert said == best.heard, (lab["file"], said, best.heard)    # same cleaning as the checker
        heard, row_of = clean_phonemes([r["phoneme"] for r in rows])

        # child correctness: align target <- said
        child_pairs, child_omitted = align_pairs(best.expected, said)
        child_ok = [k in child_pairs and child_pairs[k][1] == "match" for k in range(len(said))]
        # model correctness: align said <- heard
        model_pairs, said_deleted = align_pairs(said, heard)

        # one record per cleaned symbol, then merged per phoneme (row)
        per_row: dict[int, list[dict]] = {}
        for j, row in enumerate(row_of):
            if j in model_pairs:
                k, kind = model_pairs[j]
                tgt = child_pairs.get(k)
                per_row.setdefault(row, []).append({
                    "model_ok": kind == "match", "child_ok": child_ok[k], "said": said[k],
                    "target": best.expected[tgt[0]] if tgt else ""})
            else:
                per_row.setdefault(row, []).append({"model_ok": False, "child_ok": None, "said": "", "target": ""})

        counts["clips_analysed"] += 1
        counts["target_phonemes"] += len(best.expected)
        counts["target_phonemes_omitted_by_child"] += len(child_omitted)
        counts["said_phonemes"] += len(said)
        for row_index, r in enumerate(rows):
            if row_index not in per_row:
                counts["heard_phonemes_cleaned_away"] += 1      # e.g. glottal stop, coda r
                continue
            parts = per_row[row_index]
            if len(parts) > 1:
                counts["heard_phonemes_cleaned_into_2_symbols"] += 1
            model_ok = all(p["model_ok"] for p in parts)
            child_vals = [p["child_ok"] for p in parts]
            child = None if None in child_vals else all(child_vals)
            phoneme_rows.append({
                **{k: lab[k] for k in ("file", "source", "speaker", "kind", "word", "plan_id", "correct_ipa", "said_ipa")},
                "target_used": " ".join(best.expected), "phoneme_index": row_index, "phoneme": r["phoneme"],
                "start": round(r["start"], 3), "end": round(r["end"], 3), "confidence": r["confidence"],
                "min_confidence": r["min_confidence"], "margin": r["margin"], "n_symbols": len(parts),
                "said_symbol": "+".join(p["said"] for p in parts if p["said"]),
                "target_symbol": "+".join(p["target"] for p in parts if p["target"]),
                "child_correct": "" if child is None else int(child), "model_correct": int(model_ok),
                "case": case_number(child, model_ok)})
        for k in said_deleted:
            tgt = child_pairs.get(k)
            deleted_rows.append({
                **{c: lab[c] for c in ("file", "source", "speaker", "kind", "word", "plan_id")},
                "said_symbol": said[k], "target_symbol": best.expected[tgt[0]] if tgt else "",
                "child_correct": int(child_ok[k])})
        if n % 100 == 0:
            print(f"  {n}/{len(labelled)} clips", flush=True)
    return phoneme_rows, deleted_rows, counts


# ---------------------------------------------------------------- statistics

def auroc(conf: np.ndarray, good: np.ndarray) -> float:
    """P(a random 'good' phoneme has higher confidence than a random 'bad' one); 0.5 = no information."""
    n_good, n_bad = int(good.sum()), int((~good).sum())
    if n_good == 0 or n_bad == 0:
        return float("nan")
    ranks = rankdata(conf)
    return float((ranks[good].sum() - n_good * (n_good + 1) / 2) / (n_good * n_bad))


def feature_matrix(conf: np.ndarray, case: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per row: for each case [is_case, conf if case, 1 if case and conf < threshold ...].
    Column sums over any set of rows give n, sum of confidence and flagged counts per case."""
    cols, names = [], []
    for c in CASES:
        is_c = (case == c).astype(float)
        cols += [is_c, is_c * conf] + [is_c * (conf < th) for th in THRESHOLDS]
        names += [f"n{c}", f"sum{c}"] + [f"flag{c}_{th}" for th in THRESHOLDS]
    return np.column_stack(cols), names


def bootstrap(cluster: np.ndarray, conf: np.ndarray, case: np.ndarray, questions: dict) -> dict:
    """Resample whole clusters (clips or speakers) N_BOOT times; return per-resample statistics."""
    feats, names = feature_matrix(conf, case)
    ids, inverse = np.unique(cluster, return_inverse=True)
    per_cluster = np.zeros((len(ids), feats.shape[1]))
    np.add.at(per_cluster, inverse, feats)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(0)
    totals, aucs = [], {q: [] for q in questions}
    for _ in range(N_BOOT):
        draw = rng.integers(0, len(ids), len(ids))
        totals.append(np.bincount(draw, minlength=len(ids)) @ per_cluster)
        idx = np.concatenate([rows_of[i] for i in draw])
        for q, (use, good) in questions.items():
            aucs[q].append(auroc(conf[idx][use[idx]], good[idx][use[idx]]))
    return {"totals": np.array(totals), "names": names, "auroc": {q: np.array(v) for q, v in aucs.items()}}


def ci(values: np.ndarray) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


GROUPS = {   # name -> cases pooled
    "case 1": (1,), "case 2": (2,), "case 3": (3,), "case 4": (4,),
    "model right (1+3)": (1, 3), "model wrong (2+4)": (2, 4),
    "child correct (1+2)": (1, 2), "child wrong (3+4)": (3, 4),
}


def pooled(totals: np.ndarray, names: list[str], cases: tuple, what: str) -> np.ndarray:
    """Sum a feature (n, sum, or flag_<th>) over several cases, for every resample at once."""
    return sum(totals[..., names.index(f"{what}{c}")] if what in ("n", "sum")
               else totals[..., names.index(f"flag{c}_{what}")] for c in cases)


def analyse(rows: list[dict]) -> dict:
    four = [r for r in rows if r["case"] in CASES]
    conf = np.array([r["confidence"] for r in four])
    case = np.array([r["case"] for r in four])
    clip = np.array([r["file"] for r in four])
    speaker = np.array([r["speaker"] for r in four])
    all_true = np.ones(len(four), dtype=bool)
    # question -> (rows used, which of them count as the 'good' class)
    questions = {
        "model recognition: right (1+3) vs wrong (2+4)": (all_true, np.isin(case, (1, 3))),
        "child pronunciation: correct (1+2) vs wrong (3+4)": (all_true, np.isin(case, (1, 2))),
        "model right only: child correct (1) vs child wrong (3)": (np.isin(case, (1, 3)), case == 1),
        "child correct only: model right (1) vs model wrong (2)": (np.isin(case, (1, 2)), case == 1),
        "child wrong only: model right (3) vs model wrong (4)": (np.isin(case, (3, 4)), case == 3),
    }
    boots = {"clip": bootstrap(clip, conf, case, questions), "speaker": bootstrap(speaker, conf, case, questions)}
    feats, names = feature_matrix(conf, case)
    point = feats.sum(axis=0)

    summary, thresholds, aurocs = [], [], []
    for name, cs in GROUPS.items():
        sel = np.isin(case, cs)
        n = int(sel.sum())
        row = {"group": name, "n": n, "mean": conf[sel].mean(), "median": float(np.median(conf[sel])),
               "sd": conf[sel].std(ddof=1)}
        for unit, b in boots.items():
            lo, hi = ci(pooled(b["totals"], b["names"], cs, "sum") / pooled(b["totals"], b["names"], cs, "n"))
            row[f"mean_ci_{unit}_lo"], row[f"mean_ci_{unit}_hi"] = lo, hi
        summary.append(row)
        for th in THRESHOLDS:
            flagged = int((conf[sel] < th).sum())
            t = {"group": name, "threshold": th, "n": n, "n_flagged": flagged, "pct_flagged": 100 * flagged / n}
            for unit, b in boots.items():
                lo, hi = ci(100 * pooled(b["totals"], b["names"], cs, th) / pooled(b["totals"], b["names"], cs, "n"))
                t[f"ci_{unit}_lo"], t[f"ci_{unit}_hi"] = lo, hi
            thresholds.append(t)
    for q, (use, good) in questions.items():
        row = {"question": q, "n": int(use.sum()), "auroc": auroc(conf[use], good[use])}
        for unit, b in boots.items():
            row[f"ci_{unit}_lo"], row[f"ci_{unit}_hi"] = ci(b["auroc"][q])
        aurocs.append(row)

    by_source = []
    for src in sorted({r["source"] for r in four}):
        for c in CASES:
            sel = (np.array([r["source"] for r in four]) == src) & (case == c)
            by_source.append({"source": src, "case": c, "n": int(sel.sum()),
                              "mean": float(conf[sel].mean()) if sel.any() else float("nan")})
    return {"summary": summary, "thresholds": thresholds, "auroc": aurocs, "by_source": by_source}


# ---------------------------------------------------------------- output

def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


EXPLAIN = """
WHAT THE FOUR CASES MEAN  (child correct? = said_ipa phoneme matches the target; model correct? = heard phoneme matches said_ipa)
  case 1  child correct, model correct   case 2  child correct, model WRONG  (a good pronunciation mis-heard -> false alarm)
  case 3  child WRONG,   model correct   case 4  child WRONG,   model WRONG
CAUTION: said_ipa is the INSTRUCTED pronunciation, not a verified transcription (see the module docstring), and the
speakers are adults. "Model wrong" therefore also contains speakers who did not say what was planned and accent variation."""


def print_report(rows: list[dict], deleted: list[dict], counts: Counter, res: dict) -> None:
    print(EXPLAIN)
    c = counts
    print(f"\nclips analysed: {c['clips_analysed']} (skipped, word not in dictionaries: "
          f"{c['clips_skipped_word_not_in_dictionaries']}) | speakers: {len({r['speaker'] for r in rows})}")
    insertions = [r for r in rows if r["case"] == "insertion"]
    print(f"heard phonemes: {len(rows)} = {len(rows) - len(insertions)} in the four cases + {len(insertions)} insertions "
          f"(heard but no said partner)")
    print(f"consistency: {c['heard_phonemes_cleaned_into_2_symbols']} heard phonemes cleaned into 2 symbols "
          f"(scored on both), {c['heard_phonemes_cleaned_away']} cleaned away (e.g. glottal stop, coda r; not scored)")

    print("\n--- CONFIDENCE BY CASE (95% CIs: clip bootstrap | speaker bootstrap) ---")
    print(f"{'group':<22}{'n':>6}{'mean':>7}{'median':>8}{'sd':>6}   {'clip CI':<17}{'speaker CI':<17}")
    for s in res["summary"]:
        print(f"{s['group']:<22}{s['n']:>6}{s['mean']:>7.3f}{s['median']:>8.3f}{s['sd']:>6.3f}   "
              f"[{s['mean_ci_clip_lo']:.3f},{s['mean_ci_clip_hi']:.3f}]  [{s['mean_ci_speaker_lo']:.3f},{s['mean_ci_speaker_hi']:.3f}]")

    print("\n--- % FLAGGED AS LOW CONFIDENCE (confidence < threshold) ---")
    print("clip-bootstrap 95% CI in brackets; speaker-bootstrap CIs are in results/confidence_cases_thresholds.csv")
    print(f"{'group':<22}" + "".join(f"{'<' + format(th, '.2f'):>20}" for th in THRESHOLDS))
    for name in GROUPS:
        line = f"{name:<22}"
        for t in (t for t in res["thresholds"] if t["group"] == name):
            line += f"{t['pct_flagged']:>7.1f}% [{t['ci_clip_lo']:.0f},{t['ci_clip_hi']:.0f}]".rjust(20)
        print(line)

    print("\n--- CAN CONFIDENCE TELL THE GROUPS APART?  AUROC (0.5 = no information) ---")
    for a in res["auroc"]:
        print(f"{a['auroc']:.3f}  clip CI [{a['ci_clip_lo']:.3f},{a['ci_clip_hi']:.3f}]  "
              f"speaker CI [{a['ci_speaker_lo']:.3f},{a['ci_speaker_hi']:.3f}]  n={a['n']}  {a['question']}")

    print("\n--- NOT IN THE FOUR CASES (no usable confidence-vs-label pair) ---")
    ins_conf = np.array([r["confidence"] for r in insertions]) if insertions else np.array([np.nan])
    print(f"insertions: {len(insertions)}  (model wrong; mean confidence {np.nanmean(ins_conf):.3f}, "
          f"{100 * np.mean(ins_conf < 0.8):.1f}% below 0.80)")
    d_ok = sum(d["child_correct"] == 1 for d in deleted)
    print(f"deleted by the MODEL: {len(deleted)} said phonemes had no heard partner and therefore have NO confidence "
          f"({d_ok} were child-correct, {len(deleted) - d_ok} child-wrong); {100 * len(deleted) / max(c['said_phonemes'], 1):.1f}% of said phonemes")
    print(f"omitted by the CHILD: {c['target_phonemes_omitted_by_child']} of {c['target_phonemes']} target phonemes "
          f"({100 * c['target_phonemes_omitted_by_child'] / max(c['target_phonemes'], 1):.1f}%) were left out in said_ipa; "
          f"nothing is predicted for them, so confidence can never flag them")

    print("\n--- WHAT THIS MEANS FOR THE GAME ---")
    s = {x["group"]: x for x in res["summary"]}
    q = res["auroc"]
    print(f"* Model recognition: confidence separates right from wrong heard phonemes with AUROC {q[0]['auroc']:.2f} "
          f"(mean {s['model right (1+3)']['mean']:.2f} vs {s['model wrong (2+4)']['mean']:.2f}). Low confidence is a usable "
          f"'the model may be wrong here' signal, not a certain one (see the flagged-% table).")
    print(f"* Child correctness: AUROC only {q[1]['auroc']:.2f} (mean {s['child correct (1+2)']['mean']:.2f} vs "
          f"{s['child wrong (3+4)']['mean']:.2f}). Confidence alone is a weak detector of child mistakes; a mistake the model "
          f"hears confidently (case 3) looks like a correct phoneme.")
    print("* Practical use: low confidence should mean 'unsure, offer another try' rather than 'the child was wrong'. A confident "
          "mismatch against the target is the stronger evidence of a real mistake.")
    print(f"* Limits: said_ipa is intended, not verified; adults not children; only {len({r['speaker'] for r in rows})} speakers, so "
          "the speaker-bootstrap CI is the more honest uncertainty.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="analyse a random sample of N labelled clips (quick trial)")
    args = parser.parse_args()

    rows, deleted, counts = collect(args.limit)
    RESULTS.mkdir(exist_ok=True)
    write_csv(PHONEMES_CSV, rows, PHONEME_FIELDS)
    write_csv(DELETED_CSV, deleted, DELETED_FIELDS)
    print(f"wrote {len(rows)} heard phonemes to {PHONEMES_CSV} and {len(deleted)} deleted phonemes to {DELETED_CSV}")

    with np.errstate(invalid="ignore", divide="ignore"):   # resamples with no phoneme of a rare case give nan; ci() drops them
        res = analyse(rows)
    write_csv(RESULTS / "confidence_cases_summary.csv", res["summary"])
    write_csv(RESULTS / "confidence_cases_thresholds.csv", res["thresholds"])
    write_csv(RESULTS / "confidence_cases_auroc.csv", res["auroc"])
    write_csv(RESULTS / "confidence_cases_by_source.csv", res["by_source"])
    insertions = [r for r in rows if r["case"] == "insertion"]
    d_ok = sum(d["child_correct"] == 1 for d in deleted)
    other = [{"item": k, "n": v} for k, v in counts.items()] + [
        {"item": "insertions_heard_without_said_partner", "n": len(insertions)},
        {"item": "deleted_by_model_child_correct", "n": d_ok},
        {"item": "deleted_by_model_child_wrong", "n": len(deleted) - d_ok}]
    write_csv(RESULTS / "confidence_cases_other.csv", other)
    print_report(rows, deleted, counts, res)


if __name__ == "__main__":
    main()
