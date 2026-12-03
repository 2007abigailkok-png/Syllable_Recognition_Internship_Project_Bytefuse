"""Do phoneme errors increase with word length, and are vowels hit harder than consonants?

Uses CACHED transcriptions only (no model is run). For each recording, the reference is the
sounds the speaker was PLANNED to say (src.checker.phoneme_errors): the deliberately wrong
sounds of the recording plan for mistake recordings, and the closest accepted pronunciation
chosen by src.checker.check() for correct recordings. The syllable count (the word-length
group) is the target word's. The heard phones are aligned with src.checker.align.
A deliberate mistake that the model reports faithfully is therefore NOT an error: these rates
measure the model, not the speaker. (boundary_errors.py still measures against the correct word.)

Measures (per model x condition x syllable count):
    PER      = (substitutions + deletions + insertions) / planned reference phones
    vowel    = (substitutions + deletions on planned VOWELS) / planned vowels
    consonant= (substitutions + deletions on planned CONSONANTS) / planned consonants
Substitutions and deletions are classed by the PLANNED phone. Insertions have no expected
phone, so they only enter PER.

Statistics: recordings are nested in speakers, so every interval and p-value comes from a
SPEAKER-level bootstrap (speakers resampled with replacement; their counts summed).
  - linear trend: weighted least-squares slope of rate on syllable count (points per syllable)
  - curvature:    quadratic coefficient of PER on syllable count (non-linearity)
  - vowel vs consonant: difference of the two slopes
p-values are two-sided bootstrap tests against zero.

Run from the project root:
    uv run python -m src.word_length_errors                 # all conditions
    uv run python -m src.word_length_errors --clean-only    # clean recordings only

Outputs in results/word_length/:
    word_length_by_level.csv      per model x condition x syllable count
    word_length_trends.csv        slopes, curvature, vowel-consonant difference, CIs, p-values
    word_length_<model>_<condition>.png   (clean recordings only)
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.boundary_errors import CACHE_DIR, NOISY_RE
from src.checker import check, is_vowel, phoneme_errors
from src.labels import read_labels

OUT_DIR = Path("results/word_length")
LEVELS = [1, 2, 3, 4]       # syllable counts; 4 means 4 or more
N_BOOT = 2000
# Columns of the per-group count array (rows = LEVELS)
REC, EXP, SUB, DEL, INS, VEXP, VSD, CEXP, CSD = range(9)
NCOL = 9


# =====================================================================
# Per-recording alignment (uses check()'s pronunciation and syllable count)
# =====================================================================

def align_recording(label: dict, heard: str, dictionary: str, strict: bool):
    """Return (check result, planned reference phones, {reference index: 'sub'|'del'}, insertion count),
    or None. `label` is the recording's row of labels.csv (word, kind, said_ipa)."""
    try:
        c = check(label["word"], heard.split(), strict=strict, dictionary=dictionary)
    except KeyError:
        return None
    p = phoneme_errors(label["word"], label["kind"], label["said_ipa"], heard.split(),
                       strict=strict, dictionary=dictionary, checked=c)
    errs, n_ins = {}, 0
    for kind, i, _ in p.steps:
        if kind == "ins":
            n_ins += 1
        elif kind != "match":
            errs[i] = kind
    return c, p.reference, errs, n_ins


# =====================================================================
# Rates and statistics
# =====================================================================

def safe_pct(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, 100 * a / np.maximum(b, 1), np.nan)


def rates(c: np.ndarray):
    """c: (levels, NCOL) counts -> PER, vowel rate, consonant rate (percent per level)."""
    per = safe_pct(c[:, SUB] + c[:, DEL] + c[:, INS], c[:, EXP])
    vow = safe_pct(c[:, VSD], c[:, VEXP])
    con = safe_pct(c[:, CSD], c[:, CEXP])
    return per, vow, con


def weighted_slope(y, w):
    x = np.array(LEVELS, float)
    m = (w > 0) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    x, y, w = x[m], y[m], w[m]
    xm, ym = np.sum(w * x) / np.sum(w), np.sum(w * y) / np.sum(w)
    den = np.sum(w * (x - xm) ** 2)
    return float(np.sum(w * (x - xm) * (y - ym)) / den) if den > 0 else np.nan


def weighted_curvature(y, w):
    x = np.array(LEVELS, float)
    m = (w > 0) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    sw = np.sqrt(w[m])
    X = np.column_stack([np.ones(m.sum()), x[m], x[m] ** 2]) * sw[:, None]
    beta = np.linalg.lstsq(X, y[m] * sw, rcond=None)[0]
    return float(beta[2])


def stat_vector(c: np.ndarray) -> np.ndarray:
    """Everything we report for one set of counts, as one flat vector."""
    per, vow, con = rates(c)
    s_per = weighted_slope(per, c[:, EXP])
    s_vow = weighted_slope(vow, c[:, VEXP])
    s_con = weighted_slope(con, c[:, CEXP])
    return np.concatenate([per, vow, con,
                           [s_per, s_vow, s_con, s_vow - s_con, weighted_curvature(per, c[:, EXP])]])


# Layout of stat_vector
PER_I, VOW_I, CON_I = slice(0, 4), slice(4, 8), slice(8, 12)
S_PER, S_VOW, S_CON, D_VC, CURV = 12, 13, 14, 15, 16


def two_sided_p(draws: np.ndarray) -> float:
    d = draws[np.isfinite(draws)]
    if d.size == 0:
        return np.nan
    return min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))


def speaker_bootstrap(per_speaker: np.ndarray, rng) -> np.ndarray:
    """per_speaker: (speakers, levels, NCOL). Returns (N_BOOT, 17) bootstrap draws."""
    S = per_speaker.shape[0]
    draws = np.empty((N_BOOT, 17))
    for b in range(N_BOOT):
        draws[b] = stat_vector(per_speaker[rng.integers(0, S, S)].sum(axis=0))
    return draws


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dictionary", choices=["cmu", "lwazi", "both"], default="cmu",
                        help="which pronunciations count as correct (default: cmu, as in evaluate.py)")
    parser.add_argument("--strict", action="store_true", help="strict vowel matching")
    parser.add_argument("--clean-only", action="store_true", help="skip noisy-recording caches")
    args = parser.parse_args()

    labels = {r["file"]: r for r in read_labels()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # counts[(model, condition)][speaker] -> (levels, NCOL)
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros((len(LEVELS), NCOL))))
    n_skipped = n_inconsistent = 0

    for cache in sorted(CACHE_DIR.glob("*.csv")):
        stem = cache.stem
        noisy = "_noisy_" in stem
        if noisy and args.clean_only:
            continue
        model = stem.split("_noisy_")[0]
        condition = stem.split("_noisy_")[1] if noisy else "clean"
        for r in csv.DictReader(cache.open(encoding="utf-8")):
            if noisy:
                m = NOISY_RE.search(r["file"])
                key = f"data/recordings/{m.group(1)}/{m.group(2)}" if m else None
            else:
                key = r["file"]
            label = labels.get(key) if key else None
            if label is None:
                n_skipped += 1
                continue
            out = align_recording(label, r["heard"], args.dictionary, args.strict)
            if out is None:
                n_skipped += 1
                continue
            c, reference, errs, n_ins = out
            n_errors = len(errs) + n_ins
            # For correct recordings the reference is check()'s own, so the counts must agree with it
            if label["kind"] == "correct":
                n_inconsistent += n_errors != len(c.differences)

            lvl = min(c.syllable_count, LEVELS[-1]) - 1
            cnt = counts[(model, condition)][label["speaker"]]
            cnt[lvl, REC] += 1
            cnt[lvl, EXP] += len(reference)
            cnt[lvl, INS] += n_ins
            for i, sym in enumerate(reference):
                v = is_vowel(sym)
                cnt[lvl, VEXP if v else CEXP] += 1
                if i in errs:
                    cnt[lvl, SUB if errs[i] == "sub" else DEL] += 1
                    cnt[lvl, VSD if v else CSD] += 1

    if not counts:
        print("No recordings could be analysed.")
        return

    rng = np.random.default_rng(0)
    level_rows, trend_rows = [], []
    print(f"Skipped entries: {n_skipped}; check() vs aligner disagreements (correct recordings): {n_inconsistent}")

    for (model, condition) in sorted(counts):
        per_speaker = np.stack(list(counts[(model, condition)].values()))   # (speakers, levels, NCOL)
        total = per_speaker.sum(axis=0)
        point = stat_vector(total)
        draws = speaker_bootstrap(per_speaker, rng)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        n_spk = [int(np.sum(per_speaker[:, k, REC] > 0)) for k in range(len(LEVELS))]

        for k, L in enumerate(LEVELS):
            t = total[k]
            level_rows.append({
                "model": model, "condition": condition, "syllables": f"{L}{'+' if L == LEVELS[-1] else ''}",
                "recordings": int(t[REC]), "speakers": n_spk[k], "expected_phones": int(t[EXP]),
                "substitutions": int(t[SUB]), "deletions": int(t[DEL]), "insertions": int(t[INS]),
                "PER_pct": round(point[k], 2), "PER_ci_low": round(lo[k], 2), "PER_ci_high": round(hi[k], 2),
                "expected_vowels": int(t[VEXP]), "vowel_err_pct": round(point[4 + k], 2),
                "vowel_ci_low": round(lo[4 + k], 2), "vowel_ci_high": round(hi[4 + k], 2),
                "expected_consonants": int(t[CEXP]), "consonant_err_pct": round(point[8 + k], 2),
                "consonant_ci_low": round(lo[8 + k], 2), "consonant_ci_high": round(hi[8 + k], 2),
            })

        names = {S_PER: "PER slope (pct points per syllable)",
                 S_VOW: "vowel error slope", S_CON: "consonant error slope",
                 D_VC: "vowel minus consonant slope", CURV: "PER curvature (quadratic term)"}
        for idx, name in names.items():
            trend_rows.append({
                "model": model, "condition": condition, "measure": name,
                "estimate": round(point[idx], 3), "ci_low": round(np.nanpercentile(draws[:, idx], 2.5), 3),
                "ci_high": round(np.nanpercentile(draws[:, idx], 97.5), 3),
                "p_two_sided": round(two_sided_p(draws[:, idx]), 4),
                "speakers": len(per_speaker), "recordings": int(total[:, REC].sum()),
            })

        if condition == "clean":
            plot_group(model, condition, total, point, lo, hi, n_spk)

        print(f"{model} | {condition}: recordings {int(total[:, REC].sum())}, speakers {len(per_speaker)}, "
              f"PER slope {point[S_PER]:+.2f} [{trend_rows[-5]['ci_low']:+.2f}, {trend_rows[-5]['ci_high']:+.2f}] "
              f"vowel-minus-consonant {point[D_VC]:+.2f} p={trend_rows[-2]['p_two_sided']:.3f}")

    write_csv(OUT_DIR / "word_length_by_level.csv", level_rows)
    write_csv(OUT_DIR / "word_length_trends.csv", trend_rows)
    print(f"\nWrote {OUT_DIR / 'word_length_by_level.csv'}, {OUT_DIR / 'word_length_trends.csv'}, "
          f"and clean-recording plots in {OUT_DIR}/")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_group(model, condition, total, point, lo, hi, n_spk) -> None:
    """Left: PER vs syllables. Right: vowel and consonant error rates vs syllables on one axis."""
    x = np.array(LEVELS, float)
    labels = ["1", "2", "3", "4+"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.errorbar(x, point[PER_I], yerr=[point[PER_I] - lo[PER_I], hi[PER_I] - point[PER_I]],
                 marker="o", capsize=4, color="#2E6DA4")
    for xi, yi, nr in zip(x, point[PER_I], total[:, REC]):
        ax1.annotate(f"n={int(nr)}", (xi, yi), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax1.set_xticks(x, labels)
    ax1.set_xlabel("Syllables in expected word")
    ax1.set_ylabel("Phone error rate, PER (%)")
    ax1.set_title("Overall PER (95% speaker-bootstrap CI)")

    ax2.errorbar(x + 0.03, point[VOW_I], yerr=[point[VOW_I] - lo[VOW_I], hi[VOW_I] - point[VOW_I]],
                 marker="o", capsize=4, color="#2E6DA4", label="Vowels")
    ax2.errorbar(x - 0.03, point[CON_I], yerr=[point[CON_I] - lo[CON_I], hi[CON_I] - point[CON_I]],
                 marker="s", capsize=4, color="#555555", label="Consonants")
    ax2.set_xticks(x, labels)
    ax2.set_xlabel("Syllables in expected word")
    ax2.set_ylabel("Sub + del rate, per expected phone (%)")
    ax2.set_title("Vowels vs consonants")
    ax2.legend(frameon=False)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"{model} | {condition}")
    fig.tight_layout()
    safe = f"{model}_{condition}".replace("/", "-").replace(" ", "_")
    fig.savefig(OUT_DIR / f"word_length_{safe}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
