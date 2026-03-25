"""Shared paths, I/O, and helpers for annotate_data scripts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT_CANDIDATES = (
    "data/clean/cleaned_dataset_default.csv",
    "data/cleaned_dataset_default.csv",
)
LABELED_SUBDIR = "data/labeled"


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


def labeled_dir() -> Path:
    d = project_root() / LABELED_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_input_path() -> Path:
    root = project_root()
    for rel in DEFAULT_INPUT_CANDIDATES:
        p = root / rel
        if p.exists():
            return p
    return root / DEFAULT_INPUT_CANDIDATES[0]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_csv(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def ensure_text_column(df: pd.DataFrame, text_column: str) -> None:
    if text_column not in df.columns:
        raise ValueError(f"Missing text column {text_column!r}. Columns: {list(df.columns)}")


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def gini_coefficient(counts: np.ndarray) -> float:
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
