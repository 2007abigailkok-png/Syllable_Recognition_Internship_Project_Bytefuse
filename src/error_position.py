"""Where do phoneme errors fall within a syllable: beginning, middle or end?

Reuses boundary_errors.analyse (same cached transcriptions, same checker alignment) and
its syllable boundaries. The reference is the sounds the speaker was PLANNED to say (the
recording plan for mistake recordings, the closest accepted pronunciation for correct ones),
so the errors counted are the model's, not the speaker's deliberate mistakes.
Each reference phone is classed by its position in its syllable:
    beginning  first phone of a multi-phone syllable
    end        last phone of a multi-phone syllable
    within     neither first nor last
    single     the only phone of its syllable
Only substitutions and deletions are counted (insertions sit between phones, not on one).

Clean recordings, cmu dictionary by default, one model at a time (never pooled).

Run from the project root:
    uv run python -m src.error_position

Outputs in results/:
    error_position_summary.csv        one row per model x position
    error_position_distribution.csv   share of each model's errors per position, and
                                      error rate per position
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.boundary_errors import CACHE_DIR, analyse
from src.labels import read_labels

OUT_DIR = Path("results")
POSITIONS = ["beginning", "within", "end", "single"]


def position(i: int, n: int, boundaries: list[int]) -> str:
    starts = {0} | set(boundaries)                       # phones that open a syllable
    ends = {b - 1 for b in boundaries} | {n - 1}          # phones that close a syllable
    first, last = i in starts, i in ends
    if first and last:
        return "single"
    if first:
        return "beginning"
    if last:
        return "end"
    return "within"


def main() -> None:
    labels = {r["file"]: r for r in read_labels()}
    counts = defaultdict(lambda: defaultdict(lambda: Counter()))  # model -> position -> counts

    for cache in sorted(CACHE_DIR.glob("*.csv")):
        if "_noisy_" in cache.stem:
            continue                                      # clean recordings only
        model = cache.stem
        for r in csv.DictReader(cache.open(encoding="utf-8")):
            label = labels.get(r["file"])
            if label is None:
                continue
            res = analyse(label, r["heard"], "cmu", strict=False)
            if res is None:
                continue
            n, bounds = res["n_phones"], res["boundaries"]
            for i in range(n):
                pos = position(i, n, bounds)
                c = counts[model][pos]
                c["phones"] += 1
                if i in res["phone_err"]:
                    c[res["phone_err"][i]] += 1           # "sub" or "del"

    rows = []
    for model in sorted(counts):
        total_err = sum(counts[model][p]["sub"] + counts[model][p]["del"] for p in POSITIONS)
        print(f"\n{model}  (clean, cmu)  total sub+del: {total_err}")
        print("  position    phones   sub   del   errors  share of errors  error rate")
        for pos in POSITIONS:
            c = counts[model][pos]
            err = c["sub"] + c["del"]
            share = 100 * err / total_err if total_err else 0.0
            rate = 100 * err / c["phones"] if c["phones"] else 0.0
            print(f"  {pos:<10} {c['phones']:>7} {c['sub']:>5} {c['del']:>5} {err:>8} "
                  f"{share:>14.1f}% {rate:>10.1f}%")
            rows.append({"model": model, "position": pos, "phones": c["phones"],
                         "substitutions": c["sub"], "deletions": c["del"], "errors": err,
                         "share_of_errors_pct": round(share, 2),
                         "error_rate_pct": round(rate, 2)})

    path = OUT_DIR / "error_position_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
