#!/usr/bin/env python3
"""Train TF-IDF + LogisticRegression on a labeled pool (active learning fit step)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from al_common import (
    al_dir,
    ensure_out_dir,
    fit_tfidf_lr,
    load_labeled_csv,
    project_root,
    save_model_artifacts,
)


def main() -> None:
    root = project_root()
    default_al = al_dir(root)
    p = argparse.ArgumentParser(description="AL fit: TF-IDF + LogisticRegression")
    p.add_argument(
        "--labeled",
        type=Path,
        default=default_al / "labeled_pool_current.csv",
        help="CSV with columns text,label",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=default_al,
        help="Directory for model, vectorizer, metadata",
    )
    p.add_argument("--random-seed", type=int, default=42)
    args = p.parse_args()

    labeled_path = args.labeled if args.labeled.is_absolute() else root / args.labeled
    out = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    ensure_out_dir(out)

    df = load_labeled_csv(labeled_path)
    if len(df) < 2:
        raise SystemExit("Need at least 2 labeled rows to fit.")

    clf, vec = fit_tfidf_lr(df, random_state=args.random_seed)
    save_model_artifacts(
        clf,
        vec,
        model_path=out / "current_model.pkl",
        vectorizer_path=out / "vectorizer.pkl",
        metadata_path=out / "model_metadata.json",
        extra_meta={"n_labeled": len(df)},
    )
    print(f"Saved model to {out / 'current_model.pkl'} ({len(df)} samples).")


if __name__ == "__main__":
    main()
