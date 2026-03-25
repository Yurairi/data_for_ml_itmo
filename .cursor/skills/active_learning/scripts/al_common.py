"""Shared helpers for active learning scripts (paths, split, fit, query, metrics)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import unique_labels


def project_root() -> Path:
    # .../project/.cursor/skills/active_learning/scripts/this_file -> parents[4]
    return Path(__file__).resolve().parents[4]


def al_dir(root: Path | None = None) -> Path:
    r = root or project_root()
    return r / "data" / "al"


def ensure_al_dirs(root: Path | None = None) -> Path:
    base = al_dir(root)
    (base / "iterations").mkdir(parents=True, exist_ok=True)
    (base / "learning_curves").mkdir(parents=True, exist_ok=True)
    return base


def ensure_out_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "iterations").mkdir(parents=True, exist_ok=True)
    (out_dir / "learning_curves").mkdir(parents=True, exist_ok=True)
    return out_dir


def load_labeled_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"CSV must contain columns 'text' and 'label': {path}")
    df = df.copy()
    df["text"] = df["text"].astype(str).fillna("")
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"].str.len() > 0]
    df = df.reset_index(drop=True)
    return df


def stratified_or_random_split(
    df: pd.DataFrame,
    *,
    test_size: float,
    train_size: int | None,
    random_state: int,
    stratify_col: str = "label",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = df[stratify_col]
    try:
        if train_size is not None:
            a, b = train_test_split(
                df,
                train_size=train_size,
                random_state=random_state,
                stratify=y,
            )
        else:
            a, b = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state,
                stratify=y,
            )
    except ValueError:
        if train_size is not None:
            a, b = train_test_split(df, train_size=train_size, random_state=random_state)
        else:
            a, b = train_test_split(df, test_size=test_size, random_state=random_state)
    return a, b


def initialize_al_split(
    df: pd.DataFrame,
    *,
    test_size: float,
    initial_labeled: int,
    random_state: int,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_out_dir(out_dir)
    if len(df) < initial_labeled + 10:
        raise ValueError(
            f"Dataset too small for initial_labeled={initial_labeled} and a held-out test set."
        )
    train_df, test_df = stratified_or_random_split(
        df, test_size=test_size, train_size=None, random_state=random_state
    )
    if len(train_df) <= initial_labeled:
        raise ValueError("Train pool smaller than initial_labeled after test split.")
    labeled_pool, unlabeled_pool = stratified_or_random_split(
        train_df,
        test_size=None,
        train_size=initial_labeled,
        random_state=random_state + 1,
    )
    labeled_pool.to_csv(out_dir / "labeled_pool_initial.csv", index=False)
    unlabeled_pool.to_csv(out_dir / "unlabeled_pool.csv", index=False)
    test_df.to_csv(out_dir / "test_set.csv", index=False)
    return labeled_pool, unlabeled_pool, test_df


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2))


def make_classifier(random_state: int = 42) -> LogisticRegression:
    # sklearn >= 1.7: multi_class/solver pairing simplified; lbfgs handles multiclass.
    return LogisticRegression(max_iter=1000, random_state=random_state, solver="lbfgs")


def fit_tfidf_lr(
    labeled: pd.DataFrame,
    *,
    random_state: int = 42,
) -> tuple[LogisticRegression, TfidfVectorizer]:
    vec = make_vectorizer()
    X = vec.fit_transform(labeled["text"].astype(str))
    clf = make_classifier(random_state=random_state)
    clf.fit(X, labeled["label"].astype(str))
    return clf, vec


def save_model_artifacts(
    clf: LogisticRegression,
    vec: TfidfVectorizer,
    *,
    model_path: Path,
    vectorizer_path: Path,
    metadata_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    joblib.dump(vec, vectorizer_path)
    meta = {
        "classifier": "LogisticRegression",
        "vectorizer": "TfidfVectorizer",
        "max_features": 5000,
        "ngram_range": [1, 2],
        "solver": "lbfgs",
    }
    if extra_meta:
        meta.update(extra_meta)
    if metadata_path:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


def load_clf_vec(model_path: Path, vectorizer_path: Path) -> tuple[LogisticRegression, TfidfVectorizer]:
    clf = joblib.load(model_path)
    vec = joblib.load(vectorizer_path)
    return clf, vec


def query_indices(
    clf: LogisticRegression,
    vec: TfidfVectorizer,
    unlabeled: pd.DataFrame,
    *,
    strategy: str,
    n_samples: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positional indices in unlabeled, scores for selected rows)."""
    texts = unlabeled["text"].astype(str).tolist()
    X = vec.transform(texts)
    proba = clf.predict_proba(X)
    n = min(n_samples, len(unlabeled))
    if n <= 0:
        return np.array([], dtype=int), np.array([])

    if strategy == "entropy":
        scores_all = -(proba * np.log(proba + 1e-10)).sum(axis=1)
        order = np.argsort(scores_all)
        idx = order[-n:]
        sel_scores = scores_all[idx]
    elif strategy == "margin":
        sp = np.sort(proba, axis=1)
        if sp.shape[1] < 2:
            margin = np.zeros(len(unlabeled))
        else:
            margin = sp[:, -1] - sp[:, -2]
        order = np.argsort(margin)
        idx = order[:n]
        sel_scores = margin[idx]
    elif strategy == "random":
        rng = np.random.default_rng(random_seed)
        idx = np.sort(rng.choice(len(unlabeled), size=n, replace=False))
        sel_scores = np.full(n, np.nan)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r} (use entropy, margin, random)")

    return idx, sel_scores


def evaluate_clf(
    clf: LogisticRegression,
    vec: TfidfVectorizer,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    X_te = vec.transform(test_df["text"].astype(str))
    y_te = test_df["label"].astype(str)
    y_pred = clf.predict(X_te)
    cm_labels = [str(x) for x in unique_labels(y_te, y_pred)]
    cm = confusion_matrix(y_te, y_pred, labels=cm_labels)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "f1_macro": float(f1_score(y_te, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_te, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_te, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_te, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": cm_labels,
        "classification_report": classification_report(
            y_te, y_pred, output_dict=True, zero_division=0
        ),
    }
    return metrics


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
