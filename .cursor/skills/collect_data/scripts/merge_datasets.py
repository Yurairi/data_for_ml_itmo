#!/usr/bin/env python3
"""Merge data/hf/hf_dataset.csv + data/web/web_dataset.csv → data/raw/merged_dataset.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REQUIRED = ("text", "label", "source", "collected_at")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("error: pip install pandas", file=sys.stderr)
        return 1

    root = (args.project_root or Path.cwd()).resolve()
    hf_path = root / "data" / "hf" / "hf_dataset.csv"
    web_path = root / "data" / "web" / "web_dataset.csv"
    out_dir = root / "data" / "raw"
    out_path = out_dir / "merged_dataset.csv"

    if not hf_path.is_file():
        print(f"error: missing {hf_path}", file=sys.stderr)
        return 2
    if not web_path.is_file():
        print(f"error: missing {web_path}", file=sys.stderr)
        return 3

    hf = pd.read_csv(hf_path, encoding="utf-8")
    web = pd.read_csv(web_path, encoding="utf-8")

    for name, df in ("hf", hf), ("web", web):
        miss = [c for c in REQUIRED if c not in df.columns]
        if miss:
            print(f"error: {name} missing columns {miss}", file=sys.stderr)
            return 4

    merged = pd.concat([hf, web], ignore_index=True)
    before = len(merged)
    norm = merged["text"].fillna("").astype(str).str.strip().str.lower()
    dup = norm.duplicated(keep="first")
    merged = merged.loc[~dup].reset_index(drop=True)
    after = len(merged)

    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Merged {before} rows → {after} after dedup (dropped {before - after}) → {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
