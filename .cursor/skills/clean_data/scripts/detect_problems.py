#!/usr/bin/env python3
"""Quality diagnostics: missing, duplicates, length outliers, class imbalance."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from clean_common import (
    char_lengths,
    class_balance_score,
    default_input_csv,
    eda_viz_dir,
    ensure_clean_dirs,
    iqr_bounds,
    load_dataset,
    log_step,
    project_root,
)

REPORT_COLS = ("text", "label", "source", "collected_at")
DPI = 300


def _safe_zscore(arr: np.ndarray) -> np.ndarray:
    m = np.nanmean(arr)
    s = np.nanstd(arr)
    if s == 0 or np.isnan(s):
        return np.zeros_like(arr, dtype=float)
    return (arr - m) / s


def diagnose(df: pd.DataFrame, report_path: Path, viz_dir: Path) -> dict:
    viz_dir.mkdir(parents=True, exist_ok=True)
    n, ncol = len(df), len(df.columns)
    lines: list[str] = []
    lines.append("Quality report")
    lines.append("=" * 60)
    lines.append(f"Rows: {n}, Columns: {ncol}")
    lines.append("")

    # --- Missing ---
    lines.append("## Missing values")
    miss = df[list(REPORT_COLS)].isna().sum()
    for c in REPORT_COLS:
        cnt = int(miss.get(c, 0))
        pct = 100.0 * cnt / n if n else 0.0
        lines.append(f"  {c}: {cnt} ({pct:.2f}%)")
    lines.append("Recommendations: impute or drop critical nulls in text/label before training.")
    lines.append("")

    # Heatmap (sample rows for readability)
    sample_n = min(n, 2000)
    sub = df[list(REPORT_COLS)].head(sample_n)
    miss_mat = sub.isna().astype(int)
    plt.figure(figsize=(10, max(4, sample_n // 400)))
    sns.heatmap(miss_mat.T, cbar=False, cmap="YlOrRd")
    plt.title("Missing values (1=missing), sample of rows")
    plt.tight_layout()
    plt.savefig(viz_dir / "missing_heatmap.png", dpi=DPI)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.barplot(x=miss.index, y=miss.values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("NaN count")
    plt.title("Missing values by column")
    plt.tight_layout()
    plt.savefig(viz_dir / "missing_bar.png", dpi=DPI)
    plt.close()

    # --- Duplicates ---
    lines.append("## Duplicates")
    full_dup = int(df.duplicated().sum())
    text_dup = int(df.duplicated(subset=["text"], keep=False).sum()) if "text" in df.columns else 0
    lines.append(f"  Full row duplicates: {full_dup} ({100 * full_dup / n:.2f}%)" if n else "  Full row duplicates: 0")
    lines.append(
        f"  Rows involved in duplicate text (any): {text_dup} ({100 * text_dup / n:.2f}%)" if n else "  text dup: 0"
    )
    dup_examples = df[df.duplicated(subset=["text"], keep=False)].head(20)
    lines.append("  Examples (duplicate text, up to 20 rows):")
    for _, row in dup_examples.iterrows():
        t = str(row.get("text", ""))[:120].replace("\n", " ")
        lines.append(f"    - {t!r} | label={row.get('label')!r}")
    lines.append("")

    # --- Length outliers ---
    lines.append("## Text length outliers (characters)")
    ch = char_lengths(df["text"]).astype(float)
    lo_iqr, hi_iqr = iqr_bounds(ch.values, 1.5)
    lo_soft, hi_soft = iqr_bounds(ch.values, 3.0)
    out_iqr = ((ch < lo_iqr) | (ch > hi_iqr)).sum()
    z = np.abs(_safe_zscore(ch.values))
    out_z = (z > 3).sum()
    lines.append(f"  char length Q1-1.5IQR={lo_iqr:.1f}, Q3+1.5IQR={hi_iqr:.1f}")
    lines.append(f"  Outliers (IQR 1.5): {int(out_iqr)} ({100 * out_iqr / n:.2f}%)" if n else "  IQR: 0")
    lines.append(f"  Outliers (|z|>3): {int(out_z)}")
    worst = df.assign(_ch=ch).sort_values("_ch", ascending=False).head(5)
    lines.append("  Longest text samples (truncated):")
    for _, row in worst.iterrows():
        lines.append(f"    len={int(row['_ch'])} :: {str(row['text'])[:100]!r}...")
    lines.append("")

    plt.figure(figsize=(8, 4))
    sns.boxplot(y=ch.replace([np.inf, -np.inf], np.nan).dropna())
    plt.ylabel("Characters")
    plt.title("Text length (chars)")
    plt.tight_layout()
    plt.savefig(viz_dir / "length_boxplot.png", dpi=DPI)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.histplot(ch.replace([np.inf, -np.inf], np.nan).dropna(), bins=50, kde=True)
    plt.axvline(lo_iqr, color="red", ls="--", label="IQR bounds")
    plt.axvline(hi_iqr, color="red", ls="--")
    plt.legend()
    plt.title("Text length distribution + IQR bounds")
    plt.tight_layout()
    plt.savefig(viz_dir / "length_hist.png", dpi=DPI)
    plt.close()

    # --- Class imbalance ---
    lines.append("## Class imbalance")
    vc = df["label"].fillna("__missing__").value_counts()
    props = vc / vc.sum()
    rare_5 = props[props < 0.05]
    lines.append(f"  Classes: {len(vc)}")
    lines.append(f"  Imbalance ratio (max/min count): {vc.max() / max(vc.min(), 1):.2f}")
    gbs = class_balance_score(vc.values.astype(float))
    lines.append(f"  Class balance score (1 - Gini): {gbs:.4f}")
    lines.append(f"  Classes with share < 5%: {len(rare_5)}")
    lines.append("")

    plt.figure(figsize=(10, 4))
    sns.barplot(x=vc.index.astype(str), y=vc.values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Count")
    plt.title("Class frequencies")
    plt.tight_layout()
    plt.savefig(viz_dir / "class_bar.png", dpi=DPI)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.pie(vc.values, labels=vc.index.astype(str), autopct="%1.1f%%")
    plt.title("Class distribution")
    plt.tight_layout()
    plt.savefig(viz_dir / "class_pie.png", dpi=DPI)
    plt.close()

    plt.figure(figsize=(10, 4))
    sns.barplot(x=vc.index.astype(str), y=np.log1p(vc.values))
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("log(1 + count)")
    plt.title("Class frequencies (log scale)")
    plt.tight_layout()
    plt.savefig(viz_dir / "class_bar_log.png", dpi=DPI)
    plt.close()

    # --- Rare labels ---
    lines.append("## Rare labels (<1% or <3 samples)")
    rare = props[(props < 0.01) | (vc < 3)]
    for lab, p in rare.items():
        lines.append(f"  {lab!r}: n={int(vc[lab])}, p={100 * float(p):.2f}%")
    if rare.empty:
        lines.append("  (none)")
    lines.append("")
    lines.append("## Visualizations")
    lines.append(f"  Saved under: {viz_dir}/")
    lines.append("    missing_heatmap.png, missing_bar.png")
    lines.append("    length_boxplot.png, length_hist.png")
    lines.append("    class_bar.png, class_pie.png, class_bar_log.png")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "n": n,
        "missing": miss.to_dict(),
        "full_dup": full_dup,
        "text_dup_rows": text_dup,
        "outliers_iqr": int(out_iqr),
        "char_lo_iqr": lo_iqr,
        "char_hi_iqr": hi_iqr,
        "char_lo_soft": lo_soft,
        "char_hi_soft": hi_soft,
        "class_balance_score": gbs,
        "n_classes": int(len(vc)),
    }


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    p = argparse.ArgumentParser(description="Detect data quality problems.")
    p.add_argument("--input", type=Path, default=None, help="Input CSV/Parquet")
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output report (default: data/clean/quality_report_before.txt)",
    )
    p.add_argument(
        "--viz-dir",
        type=Path,
        default=None,
        help="Visualization directory (default: data/clean/eda_visualizations)",
    )
    args = p.parse_args(argv)
    root = project_root()
    inp = args.input or default_input_csv()
    if not inp.is_absolute():
        inp = root / inp
    ensure_clean_dirs()
    rep = args.report or (root / "data" / "clean" / "quality_report_before.txt")
    if not rep.is_absolute():
        rep = root / rep
    vdir = args.viz_dir or eda_viz_dir()
    if not vdir.is_absolute():
        vdir = root / vdir
    log_step(f"detect_problems input={inp}")
    df = load_dataset(inp)
    diagnose(df, rep, Path(vdir))
    log_step(f"detect_problems report -> {rep}")
    print(f"Wrote {rep} and plots in {vdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
