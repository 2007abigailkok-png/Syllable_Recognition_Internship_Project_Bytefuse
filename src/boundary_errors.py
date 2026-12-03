"""Do phoneme errors cluster near syllable boundaries?

Analyses the CACHED transcriptions in results/transcriptions/ only (no audio is run).
For each recording, the heard phonemes are aligned, using the checker's own cleaning and
aligner, with the sounds the speaker was PLANNED to say (src.checker.phoneme_errors): the
deliberately wrong sounds of the recording plan for mistake recordings, and the closest
accepted pronunciation (chosen by src.checker.check) for correct recordings. So an "error"
is a mistake by the MODEL: a deliberate mistake that the model reports faithfully is not one.
Every reference phone is tagged with its distance, in phones, from the nearest internal
syllable boundary of the planned sounds (0 = the phone touches a boundary). A planned
weak-syllable deletion has one syllable fewer than the word, so it has one boundary fewer.
Word length (the syllable count used for grouping and strata) is still the target word's.

Results are reported SEPARATELY for each model and recording condition (never pooled).

Run from the project root:
    uv run python -m src.boundary_errors                   # clean recordings only
    uv run python -m src.boundary_errors --all-conditions  # also noisy recordings
    uv run python -m src.boundary_errors --dictionary both

Outputs in results/:
    boundary_errors_phones.csv    one row per reference phone
    boundary_errors_gaps.csv      one row per gap between phones (insertions)
    boundary_errors_summary.csv   one row per model x condition
    boundary_errors_<model>_<condition>.png  error rate by distance and by relative position
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.checker import GROUP_OF, check, clean_symbol, drop_coda_r, phoneme_errors
from src.labels import read_labels

CACHE_DIR = Path("results/transcriptions")   # same folder src.evaluate caches into
OUT_DIR = Path("results")
# Speaker and filename inside a noisy path, e.g. .../real/<speaker>/<stem>/snr_10/<file>
NOISY_RE = re.compile(r"([^/]+)/(?:[^/]+/)?snr_\d+/(.+)$")
N_BOOT = 1000


# =====================================================================
# Reference phones and syllable boundaries
# =====================================================================

def reference_phones(syllables) -> tuple[list[str], list[int]]:
    """Reference phones and their syllable index, cleaned exactly as checker._compare does."""
    phones, syl_of = [], []
    for k, syl in enumerate(syllables):
        for p in syl.ipa:
            for c in clean_symbol(p):
                phones.append(c)
                syl_of.append(k)
    keep = drop_coda_r(phones)
    return [phones[i] for i in keep], [syl_of[i] for i in keep]


def clean_heard(tokens: list[str]) -> list[str]:
    """Heard phones, cleaned exactly as checker._compare does."""
    raw = [c for tok in tokens for c in clean_symbol(tok)]
    return [raw[i] for i in drop_coda_r(raw)]


def boundaries_of(syl_of: list[int]) -> list[int]:
    """Internal boundaries: index b where phone b starts a new syllable."""
    return [b for b in range(1, len(syl_of)) if syl_of[b] != syl_of[b - 1]]


def phone_distance(i: int, boundaries: list[int]) -> int:
    """Phones between phone i and its nearest boundary. 0 = touches a boundary."""
    return min((i - b) if i >= b else (b - 1 - i) for b in boundaries)


# =====================================================================
# Per-recording analysis
# =====================================================================

def analyse(label: dict, heard: str, dictionary: str, strict: bool) -> dict | None:
    """Align one recording with the sounds the speaker was planned to say; return its error table.
    `label` is the recording's row of labels.csv (word, kind, said_ipa)."""
    try:
        c = check(label["word"], heard.split(), strict=strict, dictionary=dictionary)
    except KeyError:
        return None                                   # word missing from the dictionary
    # Planned sounds: said_ipa for mistake recordings, check()'s closest pronunciation for correct ones.
    p = phoneme_errors(label["word"], label["kind"], label["said_ipa"], heard.split(),
                       strict=strict, dictionary=dictionary, checked=c)
    expected = p.reference
    syl_of = p.reference_syllables
    steps = p.steps

    phone_err: dict[int, str] = {}        # reference index -> "sub" or "del"
    gap_ins: Counter = Counter()          # gap index (before reference phone g) -> insertions
    consumed = 0                          # reference phones passed so far
    for kind, i, _ in steps:
        if kind == "ins":
            gap_ins[consumed] += 1
            continue
        if kind != "match":
            phone_err[i] = kind
        consumed = i + 1

    n = len(expected)
    n_errors = len(phone_err) + sum(gap_ins.values())
    return {
        "n_phones": n,
        "n_syl": c.syllable_count,
        "boundaries": boundaries_of(syl_of),
        "phone_err": phone_err,
        "gap_ins": gap_ins,
        # For correct recordings the reference is check()'s own, so the count must agree with it
        "consistent": n_errors == len(c.differences) if label["kind"] == "correct" else True,
    }


# =====================================================================
# Statistics
# =====================================================================

def mh_ratio(x1, e1, x0, e0) -> float:
    """Mantel-Haenszel risk ratio: error risk near boundaries / elsewhere, per syllable stratum.
    x1/e1 = near phones/errors, x0/e0 = other phones/errors (arrays over strata)."""
    N = x1 + x0
    ok = N > 0
    num = np.sum(e1[ok] * x0[ok] / N[ok])
    den = np.sum(e0[ok] * x1[ok] / N[ok])
    return float(num / den) if den > 0 else float("nan")


def bootstrap_ci(per_rec: np.ndarray, rng) -> tuple[float, float]:
    """95% CI from resampling RECORDINGS (errors within a recording are not independent).
    per_rec has shape (recordings, strata, 4) = near phones, near errors, far phones, far errors."""
    R = per_rec.shape[0]
    stats = []
    for _ in range(N_BOOT):
        tot = per_rec[rng.integers(0, R, R)].sum(axis=0)
        stats.append(mh_ratio(tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3]))
    return tuple(np.nanpercentile(stats, [2.5, 97.5]))


def rate(errors: int, phones: int) -> str:
    return f"{100 * errors / phones:5.1f}%" if phones else "  n/a"


def err(r: dict) -> bool:
    return r["error"] in ("sub", "del")


# =====================================================================
# Summary for ONE model + condition
# =====================================================================

BINS = [("0 (touches boundary)", lambda d: d == 0), ("1", lambda d: d == 1),
        ("2", lambda d: d == 2), ("3+", lambda d: d >= 3)]
STRATA = [2, 3]   # syllable counts; 3 means "3 or more"


def summarise(model: str, condition: str, phones: list[dict], gaps: list[dict],
              recs: dict) -> dict:
    """Print the summary for one model + condition, save its plot, and return a summary row."""
    title = f"{model} | {condition}"
    multi = [r for r in phones if r["distance"] != ""]
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(f"Reference phones: {len(phones)}; in multi-syllable words: {len(multi)}")

    print("\n1. Phone error rate (substitutions + deletions) by distance from nearest boundary")
    print("   distance               phones  errors   rate")
    dist_rates = []
    for label_, test in BINS:
        sel = [r for r in multi if test(int(r["distance"]))]
        e = sum(err(r) for r in sel)
        dist_rates.append(100 * e / len(sel) if sel else 0.0)
        print(f"   {label_:<22} {len(sel):>6} {e:>7}  {rate(e, len(sel))}")

    print("\n2. Boundary-adjacent (distance 0) vs elsewhere (distance >= 1), by syllable count")
    per_stratum = {}
    for s in STRATA:
        in_s = [r for r in multi if min(int(r["n_syllables"]), 3) == s]
        nn = [r for r in in_s if r["distance"] == 0]
        ff = [r for r in in_s if r["distance"] != 0]
        per_stratum[s] = (len(nn), sum(err(r) for r in nn), len(ff), sum(err(r) for r in ff))
        p = per_stratum[s]
        print(f"   {s}{'+' if s == 3 else ' '} syllables: near {rate(p[1], p[0])} ({p[1]}/{p[0]})  "
              f"elsewhere {rate(p[3], p[2])} ({p[3]}/{p[2]})")
    arr = np.array([per_stratum[s] for s in STRATA], dtype=float)
    rr = mh_ratio(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
    # Recording-level bootstrap within this model + condition only.
    mat = np.zeros((len(recs), len(STRATA), 4))
    for ri, cells in enumerate(recs.values()):
        for si, s in enumerate(STRATA):
            if s in cells:
                mat[ri, si] = cells[s]
    lo, hi = bootstrap_ci(mat, np.random.default_rng(0)) if len(recs) else (np.nan, np.nan)
    print(f"\n   Mantel-Haenszel risk ratio (near / elsewhere, adjusted for syllable count): "
          f"{rr:.2f}  95% CI [{lo:.2f}, {hi:.2f}]")

    print("\n3. Error rate by relative position in the word (deciles, multi-syllable words)")
    deciles = defaultdict(lambda: [0, 0])
    for r in multi:
        d = min(int(float(r["rel_pos"]) * 10), 9)
        deciles[d][0] += 1
        deciles[d][1] += err(r)
    decile_rates = []
    for d in range(10):
        p, e = deciles[d]
        decile_rates.append(100 * e / p if p else np.nan)
        print(f"   {d / 10:.1f}-{(d + 1) / 10:.1f}  {p:>6} phones  {rate(e, p)}")

    print("\n4. Insertions per gap (gap classes, multi-syllable words)")
    ins_per_gap = {}
    for cls in ("boundary", "interior", "edge"):
        sel = [r for r in gaps if r["gap_class"] == cls and r["n_syllables"] != "1"]
        ins = sum(int(r["insertions"]) for r in sel)
        ins_per_gap[cls] = ins / len(sel) if sel else float("nan")
        print(f"   {cls:<9} gaps {len(sel):>6}  insertions {ins:>5}  per gap {ins_per_gap[cls]:.4f}")

    # ---- plot: single hue, one axis per panel, recessive grid, direct labels ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    bars = ax1.bar(["0", "1", "2", "3+"], dist_rates, color="#2E6DA4", width=0.6)
    for b, v in zip(bars, dist_rates):
        ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_xlabel("Phones from nearest syllable boundary")
    ax1.set_ylabel("Substitution + deletion rate (%)")
    ax1.set_title("Error rate by distance from boundary")

    ax2.plot([d / 10 + 0.05 for d in range(10)], decile_rates, marker="o", color="#2E6DA4")
    ax2.set_xlabel("Relative position in word")
    ax2.set_ylabel("Substitution + deletion rate (%)")
    ax2.set_title("Error rate by relative position")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    safe = f"{model}_{condition}".replace("/", "-").replace(" ", "_")
    fig.savefig(OUT_DIR / f"boundary_errors_{safe}.png", dpi=150)
    plt.close(fig)

    return {
        "model": model, "condition": condition,
        "phones": len(phones), "multi_syllable_phones": len(multi),
        "near_rate_pct": round(100 * sum(err(r) for r in multi if r["distance"] == 0)
                               / max(1, sum(r["distance"] == 0 for r in multi)), 2),
        "elsewhere_rate_pct": round(100 * sum(err(r) for r in multi if r["distance"] != 0)
                                    / max(1, sum(r["distance"] != 0 for r in multi)), 2),
        "mh_risk_ratio": round(rr, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
        "insertions_per_boundary_gap": round(ins_per_gap["boundary"], 4),
        "insertions_per_interior_gap": round(ins_per_gap["interior"], 4),
    }


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dictionary", choices=["cmu", "lwazi", "both"], default="cmu",
                        help="which pronunciations count as correct (default: cmu, as in evaluate.py)")
    parser.add_argument("--strict", action="store_true", help="strict vowel matching")
    parser.add_argument("--all-conditions", action="store_true",
                        help="include noisy-recording caches (default: clean recordings only)")
    args = parser.parse_args()

    labels = {r["file"]: r for r in read_labels()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    phone_rows, gap_rows = [], []
    per_rec = {}                          # "model|condition|file" -> {stratum: [x1, e1, x0, e0]}
    n_skipped = n_inconsistent = 0
    cache_files = sorted(CACHE_DIR.glob("*.csv"))

    for cache in cache_files:
        stem = cache.stem
        noisy = "_noisy_" in stem
        if noisy and not args.all_conditions:
            continue
        model = stem.split("_noisy_")[0]
        condition = stem.split("_noisy_")[1] if noisy else "clean"
        for r in csv.DictReader(cache.open(encoding="utf-8")):
            # Map the cached path back to its label row (noisy copies share the original's word).
            if noisy:
                m = NOISY_RE.search(r["file"])
                if not m:
                    n_skipped += 1
                    continue
                key = f"data/recordings/{m.group(1)}/{m.group(2)}"
            else:
                key = r["file"]
            label = labels.get(key)
            if label is None:
                n_skipped += 1
                continue
            res = analyse(label, r["heard"], args.dictionary, args.strict)
            if res is None:
                n_skipped += 1
                continue
            n_inconsistent += not res["consistent"]

            n, n_syl, bounds = res["n_phones"], res["n_syl"], res["boundaries"]
            rec_id = f"{model}|{condition}|{key}"
            meta = {"model": model, "condition": condition, "file": key,
                    "word": label["word"], "n_phones": n, "n_syllables": n_syl}

            # One row per reference phone.
            for i in range(n):
                dist = phone_distance(i, bounds) if bounds else None
                phone_rows.append({**meta, "index": i,
                                   "rel_pos": round(i / (n - 1), 4) if n > 1 else 0.0,
                                   "distance": "" if dist is None else dist,
                                   "error": res["phone_err"].get(i, "")})
                if dist is not None:   # stratum = syllable count, capped at 3
                    s = min(n_syl, 3)
                    cell = per_rec.setdefault(rec_id, defaultdict(lambda: [0, 0, 0, 0]))[s]
                    near = dist == 0
                    cell[0 if near else 2] += 1
                    cell[1 if near else 3] += int(i in res["phone_err"])

            # One row per gap (gap g sits before reference phone g; 0 and n are word edges).
            for g in range(n + 1):
                cls = "edge" if g in (0, n) else ("boundary" if g in bounds else "interior")
                gap_rows.append({**meta, "gap": g, "gap_class": cls,
                                 "insertions": res["gap_ins"].get(g, 0)})

    if not phone_rows:
        print("No recordings could be analysed.")
        return

    def write(path: Path, rows: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write(OUT_DIR / "boundary_errors_phones.csv", phone_rows)
    write(OUT_DIR / "boundary_errors_gaps.csv", gap_rows)

    print(f"Cache files: {len(cache_files)}, skipped entries: {n_skipped}, "
          f"check() vs aligner disagreements: {n_inconsistent}")

    # One separate analysis per model x condition (no pooling across models).
    groups = sorted({(r["model"], r["condition"]) for r in phone_rows})
    summary = []
    for model, condition in groups:
        phones = [r for r in phone_rows if r["model"] == model and r["condition"] == condition]
        gaps = [r for r in gap_rows if r["model"] == model and r["condition"] == condition]
        recs = {k: v for k, v in per_rec.items() if k.split("|")[:2] == [model, condition]}
        summary.append(summarise(model, condition, phones, gaps, recs))

    write(OUT_DIR / "boundary_errors_summary.csv", summary)
    print(f"\nWrote per-model/condition summary to {OUT_DIR / 'boundary_errors_summary.csv'}, "
          f"plots to {OUT_DIR}/boundary_errors_<model>_<condition>.png, "
          f"and phone/gap tables to {OUT_DIR}.")


if __name__ == "__main__":
    main()
