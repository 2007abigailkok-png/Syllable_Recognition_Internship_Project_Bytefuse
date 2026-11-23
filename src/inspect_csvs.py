from pathlib import Path
import csv

RESULTS = Path("results")

for p in sorted(RESULTS.glob("checks_*_all*.csv")):
    with p.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        print(f"\nFILE: {p.name}")
        print(f"COLUMNS: {reader.fieldnames}")
