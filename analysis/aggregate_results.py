"""Aggregate E0-E3 metrics into a markdown table."""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd


def main():
    rows = []
    for exp_dir in sorted(Path("outputs").glob("e*")):
        mfile = exp_dir / "metrics.json"
        if mfile.exists():
            m = json.loads(mfile.read_text())
            rows.append({"experiment": exp_dir.name, **m})
    df = pd.DataFrame(rows)
    print(df.to_markdown(index=False))
    df.to_csv("outputs/summary.csv", index=False)


if __name__ == "__main__":
    main()