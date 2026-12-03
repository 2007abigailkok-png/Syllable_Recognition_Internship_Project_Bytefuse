"""Phoneme error position by word length (syllable count) and model.

Cached transcriptions only (results/transcriptions/, clean recordings). Re-uses
boundary_errors.analyse() for the alignment, so substitutions, deletions and
insertions come from the same aligner as src.checker.phoneme_errors(). The reference is
the sounds the speaker was PLANNED to say (the recording plan for mistake recordings, the
closest accepted pronunciation for correct ones), so a deliberate mistake that the model
reports faithfully is not an error. The population and dictionary match
error_by_length.py: clean recordings, "both" dictionary (CMU or Lwazi accepted).
Word length is the target word's syllable count.

Position classes (from error_position.position): beginning, within, end, single.
Word length: 1, 2, 3, 4+ syllables.

Insertion attribution: an insertion in gap g (between reference phones g-1 and g)
is attributed to reference phone g, i.e. the phone it precedes. A word-final
insertion (g = n) is attributed to the last phone. The gap class (boundary /
interior / edge) of the insertion is also reported.

Denominator: reference phones in the cell. Rates are reported as
  sub+del rate   = (sub + del) / phones
  total rate     = (sub + del + ins) / phones   (can exceed 100%)

Run from the project root:
    uv run python -m src.phoneme_position_by_length

Output: results/phoneme_position_by_length.csv (one row per model x length x position)
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.boundary_errors import CACHE_DIR, analyse
from src.checker import phoneme_errors
from src.error_position import position
from src.labels import read_labels, said_ipa_by_plan_id

OUT_PATH = Path("results/phoneme_position_by_length.csv")
POSITIONS = ["beginning", "within", "end", "single"]
LENGTHS = ["1", "2", "3", "4+"]
DICTIONARY = "both"          # matches error_by_length.py (checks_*_all_both.csv)
MAX_LEN = 4


def length_label(n_syl: int) -> str:
    return "4+" if n_syl >= MAX_LEN else str(n_syl)


def main() -> None:
    labels = {r["file"]: r for r in read_labels()}
    # cells[model][length][position] -> Counter
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    recs = defaultdict(lambda: defaultdict(set))          # model -> length -> recording ids
    totals = defaultdict(Counter)                         # model -> aligner totals
    skipped = Counter()

    for cache in sorted(CACHE_DIR.glob("*.csv")):
        if "_noisy_" in cache.stem:
            continue
        model = cache.stem
        for r in csv.DictReader(cache.open(encoding="utf-8")):
            label = labels.get(r["file"])
            if label is None:
                skipped[model] += 1
                continue
            res = analyse(label, r["heard"], DICTIONARY, strict=False)
            if res is None:
                skipped[model] += 1
                continue
            n, bounds, n_syl = res["n_phones"], res["boundaries"], res["n_syl"]
            L = length_label(n_syl)
            recs[model][L].add(r["file"])
            starts_or_ends = lambda i: (i in bounds) or ((i + 1) in bounds)

            for i in range(n):
                pos = position(i, n, bounds)
                c = cells[model][L][pos]
                c["phones"] += 1
                c["internal_boundary_phones"] += starts_or_ends(i)
                kind = res["phone_err"].get(i)
                if kind:
                    c[kind] += 1
                    c["errors"] += 1
                    c["internal_boundary_errors"] += starts_or_ends(i)

            for g, k in res["gap_ins"].items():
                i = min(g, n - 1)                          # phone the insertion precedes
                pos = position(i, n, bounds)
                c = cells[model][L][pos]
                c["ins"] += k
                gap_cls = "edge" if g in (0, n) else ("boundary" if g in bounds else "interior")
                c[f"ins_{gap_cls}"] += k

            totals[model]["sub"] += sum(1 for v in res["phone_err"].values() if v == "sub")
            totals[model]["del"] += sum(1 for v in res["phone_err"].values() if v == "del")
            totals[model]["ins"] += sum(res["gap_ins"].values())

    # Validation against the checks files (same population): totals should agree. The checks files'
    # own substitutions/deletions/insertions columns are against the CORRECT word, so the planned-sounds
    # counts are recomputed here from each file's heard sounds with src.checker.phoneme_errors().
    planned_ipa = said_ipa_by_plan_id()
    checks_totals = {}
    for path in sorted(Path("results").glob("checks_*_all_both.csv")):
        model = path.stem.removeprefix("checks_").removesuffix("_all_both")
        t = Counter()
        for r in csv.DictReader(path.open(encoding="utf-8")):
            p = phoneme_errors(r["word"], r["kind"], planned_ipa.get(r["plan_id"], ""), r["heard_raw"].split(),
                               strict=False, dictionary=DICTIONARY)
            t["sub"] += p.substitutions
            t["del"] += p.deletions
            t["ins"] += p.insertions
            t["recordings"] += 1
        checks_totals[model] = t

    rows = []
    print(f"{'model':<46} {'len':>3} {'position':<10} {'phones':>7} {'sub':>5} {'del':>5} "
          f"{'ins':>5} {'sub+del%':>9} {'tot%':>7}")
    for model in sorted(cells):
        for L in LENGTHS:
            for pos in POSITIONS:
                c = cells[model][L][pos]
                ph = c["phones"]
                sd = c["sub"] + c["del"]
                r_sd = round(100 * sd / ph, 2) if ph else None
                r_tot = round(100 * (sd + c["ins"]) / ph, 2) if ph else None
                rows.append({
                    "model": model, "syllables": L, "position": pos,
                    "recordings": len(recs[model][L]), "reference_phones": ph,
                    "substitutions": c["sub"], "deletions": c["del"], "insertions": c["ins"],
                    "sub_del_rate_pct": r_sd, "total_error_rate_pct": r_tot,
                    "insertions_at_boundary_gaps": c["ins_boundary"],
                    "insertions_at_interior_gaps": c["ins_interior"],
                    "insertions_at_edge_gaps": c["ins_edge"],
                    "internal_boundary_phones": c["internal_boundary_phones"],
                    "internal_boundary_errors": c["internal_boundary_errors"],
                })
                print(f"{model:<46} {L:>3} {pos:<10} {ph:>7} {c['sub']:>5} {c['del']:>5} "
                      f"{c['ins']:>5} {str(r_sd):>9} {str(r_tot):>7}")

    print("\nValidation (all lengths, aligner here vs checks_*_all_both.csv):")
    for model in sorted(totals):
        a, b = totals[model], checks_totals.get(model)
        if b is None:
            print(f"  {model}: no checks file")
            continue
        ok = (a["sub"], a["del"], a["ins"]) == (b["sub"], b["del"], b["ins"])
        print(f"  {model}: aligner sub/del/ins={a['sub']}/{a['del']}/{a['ins']}  "
              f"checks={b['sub']}/{b['del']}/{b['ins']}  {'MATCH' if ok else 'DIFFER'}  "
              f"(skipped cache rows: {skipped[model]}, recordings in checks: {b['recordings']})")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
