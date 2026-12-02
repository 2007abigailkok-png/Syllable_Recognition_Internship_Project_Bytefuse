"""Look inside an evaluation: WHERE does a model go wrong?

Reads a results/checks_*.csv file made by src/evaluate.py and prints:
  1. scores by word length (number of syllables)
  2. what the false alarms are (on correctly-said words): kinds and most common changes
and saves the tables as CSVs next to it.

    uv run python -m src.analyse results/checks_wav2vec2-lv-60-espeak-cv-ft_tts.csv
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from src.evaluate import score


def by_length(rows: list[dict]) -> list[dict]:
    table = []
    for n in sorted({r["n_syllables"] for r in rows}):
        group = [r for r in rows if r["n_syllables"] == n]
        correct = [r for r in group if r["kind"] == "correct"]
        s = score(group)
        table.append({
            "syllables": n, "clips": len(group),
            "catch_rate": round(s["catch_rate"], 3) if s["catch_rate"] is not None else "",
            "false_alarm_rate_per_syllable": round(s["false_alarm_rate"], 3),
            "correct_words_passed": round(sum(not r["pred_wrong_syllables"] for r in correct) / len(correct), 3),
        })
    return table


def false_alarms(rows: list[dict]) -> tuple[Counter, Counter]:
    """Every difference found on a correctly-said word is a false alarm."""
    kinds, changes = Counter(), Counter()
    for r in rows:
        if r["kind"] != "correct" or not r["differences"]:
            continue
        for d in r["differences"].split(" | "):
            parts = d.split(" ", 1)
            if len(parts) < 2:      # malformed difference string: skip rather than raise IndexError
                continue
            change = parts[1].split(" [")[0]          # e.g. "t→d"
            kind = "deleted" if "→∅" in change else "inserted" if change.startswith("∅→") else "substituted"
            kinds[kind] += 1
            changes[change] += 1
    return kinds, changes


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/checks_wav2vec2-lv-60-espeak-cv-ft_tts.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    for r in rows:
        r["n_syllables"] = int(r["n_syllables"])
    print(f"Analysing {path} ({len(rows)} clips)\n")

    length_table = by_length(rows)
    print("1. BY WORD LENGTH")
    print(f"  {'syl':>3} {'clips':>6} {'catch':>7} {'false alarms/syl':>17} {'correct words passed':>21}")
    for t in length_table:
        catch = "n/a" if t["catch_rate"] == "" else f"{t['catch_rate']:.0%}"   # n/a: no mistakes in this data
        print(f"  {t['syllables']:>3} {t['clips']:>6} {catch:>7} "
              f"{t['false_alarm_rate_per_syllable']:>17.0%} {t['correct_words_passed']:>21.0%}")

    kinds, changes = false_alarms(rows)
    total = sum(kinds.values())
    print(f"\n2. FALSE ALARMS ON CORRECTLY-SAID WORDS ({total} differences)")
    for k, n in kinds.most_common():
        print(f"  {k:<12} {n:>4}  ({n / total:.0%})")
    print("  Most common changes (expected→heard):")
    for c, n in changes.most_common(15):
        print(f"    {c:<10} {n:>4}")

    stem = path.stem.replace("checks_", "")
    with (path.parent / f"by_length_{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=length_table[0].keys()); w.writeheader(); w.writerows(length_table)
    with (path.parent / f"false_alarms_{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["change", "count"]); w.writerows(changes.most_common())
    print(f"\nSaved results/by_length_{stem}.csv and results/false_alarms_{stem}.csv")


if __name__ == "__main__":
    main()
