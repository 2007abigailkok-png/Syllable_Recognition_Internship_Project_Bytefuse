"""Word-edge vs internal-syllable-boundary phoneme errors, by model and word length.

Re-uses the cached alignments (boundary_errors.analyse) on clean recordings with the
CMU dictionary (the default of evaluate.py, boundary_errors.py and the report). No
models are run and no existing files are modified. The reference is the sounds the speaker
was PLANNED to say (the recording plan for mistake recordings, the closest accepted
pronunciation for correct ones), so a deliberate mistake that the model reports faithfully
is not an error. Word length is still the target word's syllable count.

Phone categories (mutually exclusive, so every reference phone is counted once):
    word_initial          phone 0
    word_final            last phone (n - 1)
    before_boundary       last phone of a syllable that is followed by an internal boundary
    after_boundary        first phone of a syllable that follows an internal boundary
    flanked_by_boundaries phone that is both right after one boundary and right before
                          the next (single-phone syllable inside a word). Kept separate
                          so it is not counted in both before_ and after_boundary.
    interior              all other phones (not at a word edge, not next to a boundary)
A 1-phone word counts as word_initial only.

Gap categories (insertions; gap g sits before reference phone g, g = 0..n):
    word_edge          g = 0 or g = n
    internal_boundary  g is an internal syllable boundary
    syllable_interior  any other gap
Gap counts per recording come from the same definitions, so the insertion rate is
insertions / gaps in that class.

Run from the project root:
    uv run python -m src.phoneme_position_refined

Output: results/phoneme_position_refined.csv
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.boundary_errors import CACHE_DIR, analyse
from src.labels import read_labels

OUT_PATH = Path("results/phoneme_position_refined.csv")
DICTIONARY = "cmu"
MAX_LEN = 4
PHONE_CATS = ["word_initial", "after_boundary", "before_boundary",
              "flanked_by_boundaries", "word_final", "interior"]
GAP_CATS = ["word_edge", "internal_boundary", "syllable_interior"]
SMALL_N = 30                                   # flag cells with fewer reference phones/gaps


def length_label(n_syl: int) -> str:
    return "4+" if n_syl >= MAX_LEN else str(n_syl)


def phone_category(i: int, n: int, bounds: list[int]) -> str:
    starts = {0} | set(bounds)
    ends = {b - 1 for b in bounds} | {n - 1}
    if i == 0:
        return "word_initial"
    if i == n - 1:
        return "word_final"
    after = i in bounds
    before = (i + 1) in bounds
    if after and before:
        return "flanked_by_boundaries"
    if after:
        return "after_boundary"
    if before:
        return "before_boundary"
    return "interior"


def gap_category(g: int, n: int, bounds: list[int]) -> str:
    if g in (0, n):
        return "word_edge"
    if g in bounds:
        return "internal_boundary"
    return "syllable_interior"


def rate(num: int, den: int):
    return round(100 * num / den, 2) if den else None


def main() -> None:
    labels = {r["file"]: r for r in read_labels()}
    phone = defaultdict(Counter)     # (model, L, cat) -> counts
    gap = defaultdict(Counter)       # (model, L, gcat) -> counts
    recs = defaultdict(set)          # (model, L) -> recording ids

    for cache in sorted(CACHE_DIR.glob("*.csv")):
        if "_noisy_" in cache.stem:
            continue
        model = cache.stem
        for r in csv.DictReader(cache.open(encoding="utf-8")):
            label = labels.get(r["file"])
            if label is None:
                continue
            res = analyse(label, r["heard"], DICTIONARY, strict=False)
            if res is None:
                continue
            n, bounds, L = res["n_phones"], res["boundaries"], length_label(res["n_syl"])
            recs[(model, L)].add(r["file"])

            for i in range(n):
                cat = phone_category(i, n, bounds)
                c = phone[(model, L, cat)]
                c["phones"] += 1
                kind = res["phone_err"].get(i)
                if kind:
                    c[kind] += 1

            for g in range(n + 1):
                gcat = gap_category(g, n, bounds)
                c = gap[(model, L, gcat)]
                c["gaps"] += 1
                c["insertions"] += res["gap_ins"].get(g, 0)

    rows = []
    for (model, L), _ in sorted(recs.items()):
        for cat in PHONE_CATS:
            c = phone[(model, L, cat)]
            sd = c["sub"] + c["del"]
            rows.append({"model": model, "syllables": L, "row_type": "phone", "category": cat,
                         "recordings": len(recs[(model, L)]), "denominator": c["phones"],
                         "substitutions": c["sub"], "deletions": c["del"],
                         "insertions": "", "sub_rate_pct": rate(c["sub"], c["phones"]),
                         "del_rate_pct": rate(c["del"], c["phones"]),
                         "sub_del_rate_pct": rate(sd, c["phones"]),
                         "insertion_rate_per_gap": "",
                         "small_sample": c["phones"] < SMALL_N})
        for gcat in GAP_CATS:
            c = gap[(model, L, gcat)]
            rows.append({"model": model, "syllables": L, "row_type": "gap", "category": gcat,
                         "recordings": len(recs[(model, L)]), "denominator": c["gaps"],
                         "substitutions": "", "deletions": "", "insertions": c["insertions"],
                         "sub_rate_pct": "", "del_rate_pct": "", "sub_del_rate_pct": "",
                         "insertion_rate_per_gap": round(c["insertions"] / c["gaps"], 4) if c["gaps"] else None,
                         "small_sample": c["gaps"] < SMALL_N})

    # Console summary: boundary-adjacent vs interior, sub+del rate, per model and length.
    print(f"{'model':<40}{'L':>3} {'bound-adj (err/n)':>20} {'interior (err/n)':>20} {'ratio':>7}")
    for model in sorted({m for m, _ in recs}):
        for L in ["1", "2", "3", "4+"]:
            adj = [phone[(model, L, c)] for c in ("after_boundary", "before_boundary", "flanked_by_boundaries")]
            ia = phone[(model, L, "interior")]
            ne = sum(c["sub"] + c["del"] for c in adj)
            nn = sum(c["phones"] for c in adj)
            ie = ia["sub"] + ia["del"]
            rb, ri = rate(ne, nn), rate(ie, ia["phones"])
            ratio = round(rb / ri, 2) if rb and ri else None
            print(f"{model:<40}{L:>3} {str(rb)+'% ('+str(ne)+'/'+str(nn)+')':>20} "
                  f"{str(ri)+'% ('+str(ie)+'/'+str(ia['phones'])+')':>20} {str(ratio):>7}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_PATH} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
