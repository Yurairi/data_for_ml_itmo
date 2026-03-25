#!/usr/bin/env python3
"""Normalize label strings: canonical map, synonyms, lowercase/trim."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from clean_common import (
    backup_original_if_needed,
    clean_dir,
    default_input_csv,
    ensure_clean_dirs,
    load_dataset,
    log_step,
    project_root,
)

CANONICAL = {
    "наука и техника",
    "спорт",
    "политика",
    "экономика",
    "культура",
    "технологии",
    "здоровье",
    "мир",
    "разное",
    "other",
}

LABEL_ALIASES: dict[str, str] = {
    # rus_news_classifier (HF) + RSS темы
    "climate": "наука и техника",
    "conflicts": "мир",
    "society": "разное",
    "gloss": "разное",
    "travel": "разное",
    "страна": "мир",
    "биология": "наука и техника",
    "biology": "наука и техника",
    "science": "наука и техника",
    "научный": "наука и техника",
    "наука": "наука и техника",
    "tech": "наука и техника",
    "technology": "технологии",
    "техника": "наука и техника",
    "it": "технологии",
    "спорт": "спорт",
    "sports": "спорт",
    "sport": "спорт",
    "футбол": "спорт",
    "политика": "политика",
    "politics": "политика",
    "political": "политика",
    "экономика": "экономика",
    "economy": "экономика",
    "finance": "экономика",
    "финансы": "экономика",
    "культура": "культура",
    "culture": "культура",
    "здоровье": "здоровье",
    "health": "здоровье",
    "мир": "мир",
    "world": "мир",
    "international": "мир",
    "разное": "разное",
    "misc": "разное",
    "other": "other",
    "прочее": "разное",
}


def _norm_key(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _synonym_by_substring(key: str) -> str | None:
    if not key:
        return None
    if "наук" in key or "science" in key or "biology" in key or "биолог" in key:
        return "наука и техника"
    if "спорт" in key or "sport" in key or "футбол" in key or "хоккей" in key:
        return "спорт"
    if "полит" in key or "politic" in key:
        return "политика"
    if "эконом" in key or "finance" in key or "финанс" in key:
        return "экономика"
    if "культур" in key or "culture" in key:
        return "культура"
    if "технолог" in key or key in ("it", "tech", "ai"):
        return "технологии"
    if "здоров" in key or "health" in key or "медицин" in key:
        return "здоровье"
    return None


def cell_to_canonical(v) -> str:
    if pd.isna(v):
        return "other"
    orig = str(v)
    key = _norm_key(orig)
    if key in LABEL_ALIASES:
        return LABEL_ALIASES[key]
    sub = _synonym_by_substring(key)
    if sub:
        return sub
    if key in CANONICAL:
        return key
    for c in sorted(CANONICAL, key=len, reverse=True):
        if c in key or key in c:
            return c
    return key if key else "other"


def normalize_labels(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    out = df.copy()
    out[label_col] = out[label_col].map(cell_to_canonical)
    return out


def run(
    input_path: Path,
    output_csv: Path,
    report_path: Path,
    backup: bool,
) -> None:
    log_step(f"label_normalizer start input={input_path}")
    ensure_clean_dirs()
    df = load_dataset(input_path)
    n_before = df["label"].nunique(dropna=False)
    if backup:
        backup_original_if_needed(df, clean_dir() / "backup_original.csv")

    df_out = normalize_labels(df)
    n_after = df_out["label"].nunique(dropna=False)

    mapping_lines: list[str] = []
    seen: set[str] = set()
    for val in df["label"].unique():
        key = "__nan__" if pd.isna(val) else str(val)
        if key in seen:
            continue
        seen.add(key)
        new_l = cell_to_canonical(val)
        mapping_lines.append(f"  {repr(val)} -> {new_l}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Label normalization report\n")
        f.write(f"Unique labels before: {n_before}\n")
        f.write(f"Unique labels after: {n_after}\n\n")
        f.write("Merged / mapped categories (old -> new):\n")
        for line in sorted(mapping_lines):
            f.write(line + "\n")
    log_step(f"label_normalizer done -> {output_csv}")
    print(f"Wrote {output_csv} and {report_path}")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    p = argparse.ArgumentParser(description="Normalize dataset labels.")
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input CSV/Parquet (default: data/raw/merged_dataset.csv)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV (default: data/clean/normalized_labels.csv)",
    )
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report path (default: data/clean/label_mapping_report.txt)",
    )
    p.add_argument("--no-backup", action="store_true", help="Skip backup_original.csv")
    args = p.parse_args(argv)
    root = project_root()
    inp = args.input or default_input_csv()
    if not inp.is_absolute():
        inp = root / inp
    out = args.output or (root / "data" / "clean" / "normalized_labels.csv")
    if not out.is_absolute():
        out = root / out
    rep = args.report or (root / "data" / "clean" / "label_mapping_report.txt")
    if not rep.is_absolute():
        rep = root / rep
    run(inp, out, rep, backup=not args.no_backup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
