"""Shared paths, I/O, metrics, and logging for clean_data scripts."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLS = ("text", "label", "source", "collected_at")
OPTIONAL_META = ("text_was_missing", "label_imputed", "length_winsorized")


def project_root() -> Path:
    """Repository root: directory that contains `.cursor/skills/`."""
    p = Path(__file__).resolve().parent
    for _ in range(16):
        if (p / ".cursor" / "skills").is_dir():
            return p
        if p.parent == p:
            break
        p = p.parent
    raise RuntimeError("Could not find project root (no .cursor/skills)")


def default_input_csv() -> Path:
    return project_root() / "data" / "raw" / "merged_dataset.csv"


def clean_dir() -> Path:
    d = project_root() / "data" / "clean"
    d.mkdir(parents=True, exist_ok=True)
    return d


def eda_viz_dir() -> Path:
    d = clean_dir() / "eda_visualizations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleaning_log_path() -> Path:
    return clean_dir() / "cleaning_log.txt"


def log_step(message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {message}\n"
    p = cleaning_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)


def load_dataset(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    for c in REQUIRED_COLS:
        if c not in df.columns:
            df[c] = np.nan
    return df


def char_lengths(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.len()


def word_lengths(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.split().str.len()


def iqr_bounds(values: np.ndarray, k: float = 1.5) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def gini_coefficient(counts: np.ndarray) -> float:
    """Gini inequality on nonnegative counts (0 = perfect equality)."""
    arr = np.sort(np.asarray(counts, dtype=float))
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    n = arr.size
    total = arr.sum()
    if total <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float(((2 * idx - n - 1) * arr).sum() / (n * total))


def class_balance_score(counts: np.ndarray) -> float:
    return 1.0 - gini_coefficient(counts)


def backup_original_if_needed(df: pd.DataFrame, dest: Path | None = None) -> Path:
    dest = dest or (clean_dir() / "backup_original.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return dest


def eda_clean_dir() -> Path:
    d = project_root() / "eda_clean"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_clean_dirs() -> None:
    clean_dir()
    eda_viz_dir()
    eda_clean_dir()


