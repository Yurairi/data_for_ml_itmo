#!/usr/bin/env python3
"""Select rows for manual review: uncertainty + stratified + diversity (TF-IDF k-means)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from annotate_common import labeled_dir, load_csv, project_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Write human_review_queue.csv under data/labeled/.")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument(
        "--uncertainty-fraction",
        type=float,
        default=0.2,
        help="Fraction of lowest-confidence rows to include.",
    )
    parser.add_argument("--uncertainty-cap", type=int, default=200)
    parser.add_argument("--per-class", type=int, default=15, help="Stratified: up to N lowest-confidence per class.")
    parser.add_argument("--diversity-clusters", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    np.random.seed(args.seed)

    root = project_root()
    inp = args.input or (labeled_dir() / "auto_labeled_dataset.csv")
    if not Path(inp).is_absolute():
        inp = root / inp

    df = load_csv(inp).reset_index(drop=True)
    if args.text_column not in df.columns:
        raise SystemExit(f"Missing column {args.text_column!r}")
    if "confidence" not in df.columns:
        raise SystemExit("Input must include confidence column.")

    texts = df[args.text_column].fillna("").astype(str).tolist()
    conf = df["confidence"].astype(float)
    auto = df["auto_label"] if "auto_label" in df.columns else pd.Series([np.nan] * len(df))

    reasons: dict[int, str] = {}

    n_unc = min(args.uncertainty_cap, max(1, int(len(df) * args.uncertainty_fraction)))
    for i in conf.nsmallest(n_unc).index.astype(int).tolist():
        reasons[int(i)] = "low_confidence"

    pred_key = auto.fillna("__missing__").astype(str)
    for _, grp in df.groupby(pred_key, dropna=False):
        k_take = min(args.per_class, len(grp))
        sub = grp.nsmallest(k_take, "confidence")
        for i in sub.index.astype(int).tolist():
            reasons.setdefault(int(i), "stratified_low_confidence")

    k = min(args.diversity_clusters, max(2, len(df) // 5))
    if k >= 2 and len(texts) >= k:
        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1, max_df=0.95)
        try:
            X = vec.fit_transform(texts)
            km = MiniBatchKMeans(n_clusters=k, random_state=args.seed, batch_size=256, n_init=3)
            lab = km.fit_predict(X)
            centers = km.cluster_centers_
            for c in range(k):
                mask = lab == c
                if not np.any(mask):
                    continue
                idxs = np.flatnonzero(mask)
                sub = X[idxs]
                sim = sub @ centers[c].T
                best_local = int(idxs[int(np.argmax(sim))])
                reasons.setdefault(best_local, "diversity_cluster")
        except ValueError:
            pass

    rows_out = []
    for loc in sorted(reasons):
        row = df.iloc[loc]
        rec = {
            "text": row.get(args.text_column, ""),
            "auto_label": row.get("auto_label", np.nan),
            "confidence": row.get("confidence", np.nan),
            "reason_for_review": reasons[loc],
        }
        if "source" in df.columns:
            rec["source"] = row.get("source", np.nan)
        rows_out.append(rec)

    out = pd.DataFrame(rows_out)
    out_path = labeled_dir() / "human_review_queue.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
