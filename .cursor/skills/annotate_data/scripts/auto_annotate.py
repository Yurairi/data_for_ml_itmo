#!/usr/bin/env python3
"""Auto-label texts with sklearn (supervised) or transformers zero-shot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from annotate_common import (
    default_input_path,
    labeled_dir,
    load_csv,
    project_root,
    ensure_text_column,
    utc_now_iso,
    write_json,
)


def _load_candidate_labels(spec_path: Path, df: pd.DataFrame) -> list[str]:
    if spec_path.exists():
        with open(spec_path, encoding="utf-8") as f:
            spec = json.load(f)
        return [c["name"] for c in spec.get("classes", []) if c.get("name")]
    labels = df["label"].dropna().astype(str).str.strip()
    labels = labels[labels.str.len() > 0]
    return sorted(labels.unique().tolist())


def _supervised_predict(
    texts: list[str],
    y_train: np.ndarray,
    train_texts: list[str],
    classes: list[str],
) -> tuple[list[str | None], list[float], str]:
    le = LabelEncoder()
    le.fit(classes)
    y_enc = le.transform(y_train)
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=1, max_df=0.9),
            ),
            ("clf", LogisticRegression(max_iter=200, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(train_texts, y_enc)
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(texts)
        best_idx = proba.argmax(axis=1)
        conf = proba.max(axis=1).tolist()
        labels = le.inverse_transform(best_idx).tolist()
    else:
        pred = pipe.predict(texts)
        labels = le.inverse_transform(pred).tolist()
        conf = [1.0] * len(labels)
    return [str(x) for x in labels], [float(x) for x in conf], "sklearn_tfidf_logreg"


def _zero_shot_predict(
    texts: list[str],
    candidate_labels: list[str],
    model_name: str,
    batch_size: int,
) -> tuple[list[str | None], list[float], str]:
    from transformers import pipeline

    clf = pipeline(
        "zero-shot-classification",
        model=model_name,
        device=-1,
    )
    preds: list[str | None] = []
    confs: list[float] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for text in batch:
            out = clf(text, candidate_labels, multi_label=False)
            best = out["labels"][0]
            score = float(out["scores"][0])
            preds.append(str(best))
            confs.append(score)
    return preds, confs, model_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-annotate texts; write CSVs under data/labeled/.")
    parser.add_argument("--input", type=Path, default=None, help="Input CSV")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--spec", type=Path, default=None, help="annotation_specification.json")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument(
        "--model",
        default="facebook/bart-large-mnli",
        help="HF model for zero-shot (if not enough supervised labels).",
    )
    parser.add_argument("--min-supervised", type=int, default=15, help="Min labeled rows to train TF-IDF model.")
    parser.add_argument("--zero-shot-batch-size", type=int, default=1)
    args = parser.parse_args()

    root = project_root()
    inp = Path(args.input) if args.input else default_input_path()
    if not inp.is_absolute():
        inp = root / inp

    spec_path = args.spec if args.spec else labeled_dir() / "annotation_specification.json"
    if not spec_path.is_absolute():
        spec_path = root / spec_path

    df = load_csv(inp)
    ensure_text_column(df, args.text_column)

    if "label" not in df.columns:
        df["label"] = np.nan

    texts = df[args.text_column].fillna("").astype(str).tolist()
    candidates = _load_candidate_labels(spec_path, df)
    if not candidates:
        raise SystemExit("No candidate labels: run generate_spec.py or pass labels in data/spec.")

    y_raw = df["label"].astype(str).str.strip()
    y_raw = y_raw.replace("", np.nan).replace("nan", np.nan)
    labeled_mask = y_raw.notna()
    n_labeled = int(labeled_mask.sum())

    model_used: str
    confidences: list[float]
    raw_preds: list[str]

    if n_labeled >= args.min_supervised:
        train_texts = [texts[i] for i in range(len(texts)) if labeled_mask.iloc[i]]
        y_train = y_raw[labeled_mask].tolist()
        # restrict to labels present in training
        present = sorted(set(y_train))
        raw_preds, confidences, model_used = _supervised_predict(texts, np.array(y_train), train_texts, present)
    else:
        raw_preds, confidences, model_used = _zero_shot_predict(
            texts, candidates, args.model, args.zero_shot_batch_size
        )

    auto_labels: list[str | float] = []
    for lab, conf in zip(raw_preds, confidences, strict=True):
        if conf >= args.threshold and lab:
            auto_labels.append(lab)
        else:
            auto_labels.append(np.nan)

    out_df = df.copy()
    out_df["auto_label"] = auto_labels
    out_df["confidence"] = confidences

    out_dir = labeled_dir()
    main_csv = out_dir / "auto_labeled_dataset.csv"
    conf_csv = out_dir / "confidence_scores.csv"
    meta_path = out_dir / "auto_annotate_meta.json"

    out_df.to_csv(main_csv, index=False)
    scores_df = pd.DataFrame(
        {
            "row_index": np.arange(len(out_df)),
            "auto_label": out_df["auto_label"],
            "confidence": out_df["confidence"],
            "threshold": args.threshold,
        }
    )
    scores_df.to_csv(conf_csv, index=False)

    coverage = float(np.mean(np.array(confidences) >= args.threshold))
    labeled_auto = int(pd.Series(auto_labels).notna().sum())
    dist = (
        out_df["auto_label"].dropna().astype(str).value_counts().to_dict()
        if labeled_auto
        else {}
    )

    meta = {
        "input": str(inp),
        "model_used": model_used,
        "threshold": args.threshold,
        "coverage": coverage,
        "n_auto_labeled": labeled_auto,
        "n_total": len(out_df),
        "class_distribution_auto": dist,
        "n_supervised_train": n_labeled,
        "utc": utc_now_iso(),
    }

    if n_labeled >= args.min_supervised and n_labeled >= 10:
        idx_list = list(np.where(labeled_mask.to_numpy())[0])
        train_t = [texts[i] for i in idx_list]
        train_y = y_raw[labeled_mask].tolist()
        if len(set(train_y)) >= 2:
            try:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    train_t, train_y, test_size=0.2, random_state=42, stratify=train_y
                )
            except ValueError:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    train_t, train_y, test_size=0.2, random_state=42
                )
            classes_h = sorted(set(y_tr) | set(y_va))
            le_h = LabelEncoder().fit(classes_h)
            pipe_h = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=1, max_df=0.9),
                    ),
                    ("clf", LogisticRegression(max_iter=200, class_weight="balanced", random_state=42)),
                ]
            )
            pipe_h.fit(X_tr, le_h.transform(y_tr))
            pred_labels = le_h.inverse_transform(pipe_h.predict(X_va))
            meta["holdout_accuracy"] = float(accuracy_score(y_va, pred_labels))

    write_json(meta_path, meta)
    print(f"Wrote {main_csv}")
    print(f"Wrote {conf_csv}")
    print(f"Wrote {meta_path} (model={model_used}, coverage~{coverage:.2%})")


if __name__ == "__main__":
    main()
