
"""Run src.analyse on every checks_*.csv file in results/.

uv run python src.analyse_all.py
"""

import subprocess
import sys
from pathlib import Path

# Find the project root (the directory containing this script)
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Find all evaluation check files
files = sorted(RESULTS.glob("checks_*.csv"))

print(f"Found {len(files)} checks files.\n")

successful = []
failed = []

for i, file in enumerate(files, start=1):
    print(f"\n{'=' * 70}")
    print(f"[{i}/{len(files)}] Analysing {file.name}")
    print("=" * 70)

    result = subprocess.run(
        [sys.executable, "-m", "src.analyse", str(file)],
        cwd=ROOT,
    )

    if result.returncode == 0:
        successful.append(file.name)
    else:
        failed.append(file.name)
        print(f"\nFAILED: {file.name} (exit code {result.returncode})")

# Final summary
print("\n" + "=" * 70)
print("BATCH ANALYSIS SUMMARY")
print("=" * 70)

print(f"\nTotal files: {len(files)}")
print(f"Successful:  {len(successful)}")
print(f"Failed:      {len(failed)}")

if successful:
    print("\nSUCCESSFUL FILES:")
    for name in successful:
        print(f"  ✓ {name}")

if failed:
    print("\nFAILED FILES:")
    for name in failed:
        print(f"  ✗ {name}")

print("\nBatch analysis complete.")
