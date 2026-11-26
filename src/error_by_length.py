"""False negatives and false positives by word length (syllable count).

Uses the per-recording check files results/checks_<model>_all_both.csv (clean recordings,
the same files src.evaluate writes) and the same syllable-level definitions as
evaluate.score():
    false negative = syllable is truly wrong but the model did not flag it
    false positive = syllable is truly right but the model flagged it

Word length = number of syllables (capped at 4 for "4+"). Results are reported
separately for each model (never pooled).

Run from the project root:
    uv run python -m src.error_by_length

Output: results/error_by_length.csv (one row per model x word length)
"""

import csv
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path("results")
OUT_PATH = RESULTS_DIR / "error_by_length.csv"
MAX_LEN = 4


def as_ints(s: str) -> set[int]:
    return {int(x) for x in s.split(";") if x}


def count_by_length(path: Path) -> dict[int, dict[str, int]]:
    """Syllable-level tp/fn/fp/tn plus recording count, per word length."""
    cells = defaultdict(lambda: defaultdict(int))
    for r in csv.DictReader(path.open(encoding="utf-8")):
        length = min(int(r["n_syllables"]), MAX_LEN)
        truth = as_ints(r["true_wrong_syllables"])
        pred = as_ints(r["pred_wrong_syllables"])
        cells[length]["recordings"] += 1
        for syl in range(1, int(r["n_syllables"]) + 1):
            if syl in truth and syl in pred:
                cells[length]["tp"] += 1
            elif syl in truth:
                cells[length]["fn"] += 1
            elif syl in pred:
                cells[length]["fp"] += 1
            else:
                cells[length]["tn"] += 1
    return cells


def rate(num: int, den: int) -> float | None:
    return round(100 * num / den, 2) if den else None


def main() -> None:
    rows = []
    for path in sorted(RESULTS_DIR.glob("checks_*_all_both.csv")):
        model = path.stem.removeprefix("checks_").removesuffix("_all_both")
        cells = count_by_length(path)
        print(f"\n{model}  (clean recordings, cmu+lwazi accepted)")
        print("  syl  recs  syllables  FN(missed)  FN rate   FP(false alarm)  FP rate")
        for length in sorted(cells):
            c = cells[length]
            fn_rate = rate(c["fn"], c["tp"] + c["fn"])
            fp_rate = rate(c["fp"], c["fp"] + c["tn"])
            label = f"{length}{'+' if length == MAX_LEN else ' '}"
            print(f"  {label:<4} {c['recordings']:>5} {c['tp'] + c['fn'] + c['fp'] + c['tn']:>10} "
                  f"{c['fn']:>11} {str(fn_rate):>8}% {c['fp']:>15} {str(fp_rate):>7}%")
            rows.append({"model": model, "syllables": label.strip(), "recordings": c["recordings"],
                         "syllable_slots": c["tp"] + c["fn"] + c["fp"] + c["tn"],
                         "true_wrong": c["tp"] + c["fn"], "false_negatives": c["fn"],
                         "fn_rate_pct": fn_rate, "true_right": c["fp"] + c["tn"],
                         "false_positives": c["fp"], "fp_rate_pct": fp_rate})

    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
