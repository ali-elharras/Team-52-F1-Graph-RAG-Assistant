"""Prints the qualitative-sheet items for the two human raters. Scores are filled in by hand in the CSV.

Fluency rubric: 1 = unreadable, 2 = hard to follow, 3 = understandable but awkward,
4 = clear with small flaws, 5 = natural and clear. Causal flag: yes if a feature is presented as a cause.

Usage: python print_sheet.py [--tag final]"""
import argparse

import pandas as pd

from config import APP_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="final")
sheet = pd.read_csv(APP_DIR / "results" / f"qualitative_sheet_{ap.parse_args().tag}.csv")

print(__doc__.split("Usage")[0])
for number, row in enumerate(sheet.itertuples(), 1):
    print(f"--- {number}/{len(sheet)} | {row.intent} | {row.model}\nQ: {row.question}\nA: {row.answer}\n")
