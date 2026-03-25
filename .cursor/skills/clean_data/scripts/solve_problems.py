#!/usr/bin/env python3
"""Apply cleaning strategies: conservative, aggressive, intelligent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from clean_common import (
    char_lengths,
    ensure_clean_dirs,
    iqr_bounds,
    load_dataset,
    log_step,
    project_root,
)

STRATEGIES = ("conservative", "aggressive", "intelligent")


def _parse_times(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _char_series(df: pd.DataFrame) -> pd.Series:
    return char_lengths(df["text"]).astype(float)


def _drop_near_duplicates_tfidf(
    df: pd.DataFrame,
    threshold: float = 0.95,
    max_features: int = 8000,
    max_rows: int = 12000,
) -> pd.DataFrame:
    if len(df) <= 1:
        return df
    work = df.reset_index(drop=True)
    if len(work) > max_rows:
        log_step(f"intelligent near-dup: subsampling {max_rows}/{len(work)} rows for TF-IDF")
        head = work.iloc[:max_rows].copy()
        tail = work.iloc[max_rows:].copy()
        head = _drop_near_duplicates_tfidf(head, threshold, max_features, max_rows=len(head))
        return pd.concat([head, tail], ignore_index=True)
    texts = work["text"].fillna("").astype(str)
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(texts)
    nn = NearestNeighbors(metric="cosine", n_neighbors=min(2, X.shape[0]), algorithm="brute")
    nn.fit(X)
    dist, idx = nn.kneighbors(X, return_distance=True)
    if idx.shape[1] < 2:
        return work
    sim = 1.0 - dist[:, 1]
    neighbor = idx[:, 1].astype(int)
    drop = set()
    for i in range(len(work)):
        j = int(neighbor[i])
        if i == j:
            continue
        if sim[i] >= threshold:
            drop.add(max(i, j))
    keep = [i for i in range(len(work)) if i not in drop]
    return work.iloc[keep].reset_index(drop=True)


def _predict_missing_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    has_t = out["text"].notna() & (out["text"].astype(str).str.len() > 0)
    has_l = out["label"].notna() & (out["label"].astype(str).str.len() > 0)
    train_mask = has_t & has_l
    pred_mask = has_t & ~has_l
    if pred_mask.sum() == 0 or train_mask.sum() < 3:
        out.loc[pred_mask, "label"] = out.loc[train_mask, "label"].mode(dropna=True).iloc[0] if train_mask.any() else "other"
        return out
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
    X_train = vec.fit_transform(out.loc[train_mask, "text"].astype(str))
    y_train = out.loc[train_mask, "label"].astype(str)
    clf = LogisticRegression(max_iter=200, n_jobs=-1)
    clf.fit(X_train, y_train)
    X_pred = vec.transform(out.loc[pred_mask, "text"].astype(str))
    out.loc[pred_mask, "label"] = clf.predict(X_pred)
    return out


def _random_oversample_by_class(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    vc = df["label"].value_counts()
    if len(vc) < 2:
        return df
    max_n = int(vc.max())
    parts: list[pd.DataFrame] = []
    for _, sub in df.groupby("label"):
        need = max_n - len(sub)
        if need <= 0:
            parts.append(sub)
            continue
        extra = sub.sample(n=need, replace=True, random_state=random_state)
        parts.append(pd.concat([sub, extra], ignore_index=True))
    return pd.concat(parts, ignore_index=True)


def _smote_balance_text(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    if len(df) > 25000:
        log_step(f"intelligent: skip SMOTE (N={len(df)}>25000), keep class distribution")
        return df
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        log_step("intelligent: imblearn not installed, skipping SMOTE; using random oversample")
        return _random_oversample_by_class(df, random_state=random_state)

    texts = df["text"].fillna("").astype(str)
    vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    y = df["label"].astype(str).values
    min_cls = int(pd.Series(y).value_counts().min())
    if min_cls < 2:
        return _random_oversample_by_class(df, random_state=random_state)
    k = max(1, min(5, min_cls - 1))
    sm = SMOTE(random_state=random_state, k_neighbors=k)
    try:
        Xr, yr = sm.fit_resample(X, y)
    except ValueError:
        return df
    Xr = Xr.tocsr()
    nn = NearestNeighbors(metric="cosine", n_neighbors=1, algorithm="brute")
    nn.fit(X)
    rows = []
    for i in range(Xr.shape[0]):
        _, ind = nn.kneighbors(Xr[i], return_distance=True)
        src_i = int(ind[0, 0])
        row = df.iloc[src_i].copy()
        row["label"] = yr[i]
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def clean_dataset(
    df: pd.DataFrame,
    strategy: str,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    out = df.copy()
    log_step(f"solve_problems strategy={strategy} rows_in={len(out)}")

    if strategy == "conservative":
        out = out.dropna(subset=["text", "label"])
        out = out.drop_duplicates()
        out = out.drop_duplicates(subset=["text"], keep="first")
        ch = _char_series(out)
        _, hi = iqr_bounds(ch.values, 3.0)
        out = out.assign(_ch=ch)
        out = out[out["_ch"] <= hi]
        out = out.drop(columns=["_ch"])

    elif strategy == "aggressive":
        out = out.copy()
        if "text_was_missing" not in out.columns:
            out["text_was_missing"] = out["text"].isna()
        out["text"] = out["text"].fillna("[MISSING_TEXT]")
        mode_lab = out["label"].mode(dropna=True)
        mode_val = mode_lab.iloc[0] if len(mode_lab) else "other"
        if "label_imputed" not in out.columns:
            out["label_imputed"] = out["label"].isna()
        out["label"] = out["label"].fillna(mode_val)
        out["source"] = out["source"].fillna("unknown")
        out = out.drop_duplicates()
        out = out.drop_duplicates(subset=["text"], keep="first")
        ch = _char_series(out)
        lo, hi = iqr_bounds(ch.values, 1.5)
        out = out.assign(_ch=ch)
        out = out[(out["_ch"] >= lo) & (out["_ch"] <= hi)]
        out = out.drop(columns=["_ch"])
        vc = out["label"].value_counts()
        rare = vc[vc < 0.01 * len(out)].index
        out["label"] = out["label"].replace({r: "other" for r in rare})

    else:  # intelligent
        out = out.copy()
        out["collected_at"] = _parse_times(out["collected_at"])
        out = out.sort_values("collected_at", na_position="last")
        out["text"] = out["text"].ffill().bfill()
        out = out.dropna(subset=["text"])
        out = _predict_missing_labels(out)
        out = _drop_near_duplicates_tfidf(out)
        ch = _char_series(out)
        lo, hi = iqr_bounds(ch.values, 1.5)
        if "length_winsorized" not in out.columns:
            out["length_winsorized"] = False

        def clip_text(t: str, lo_b: float, hi_b: float) -> tuple[str, bool]:
            s = "" if pd.isna(t) else str(t)
            n = len(s)
            flag = False
            if n > hi_b:
                s = s[: int(hi_b)]
                flag = True
            if n < lo_b and lo_b > 0:
                s = s + " " * (int(lo_b) - n)
                flag = True
            return s, flag

        clipped = [clip_text(t, lo, hi) for t in out["text"]]
        out["text"] = [c[0] for c in clipped]
        out["length_winsorized"] = out["length_winsorized"] | pd.Series([c[1] for c in clipped], index=out.index)
        out = _smote_balance_text(out)

    out = out.reset_index(drop=True)
    log_step(f"solve_problems strategy={strategy} rows_out={len(out)}")
    if output_path is not None:
        outp = Path(output_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(outp, index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    p = argparse.ArgumentParser(description="Clean dataset with a strategy.")
    p.add_argument("--input", type=Path, required=True, help="Input CSV/Parquet")
    p.add_argument(
        "--strategy",
        choices=STRATEGIES,
        required=True,
        help="conservative | aggressive | intelligent",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV (default: data/clean/cleaned_dataset_<strategy>.csv)",
    )
    args = p.parse_args(argv)
    root = project_root()
    inp = args.input
    if not inp.is_absolute():
        inp = root / inp
    out = args.output
    if out is None:
        out = root / "data" / "clean" / f"cleaned_dataset_{args.strategy}.csv"
    elif not out.is_absolute():
        out = root / out
    ensure_clean_dirs()
    df = load_dataset(inp)
    clean_dataset(df, args.strategy, output_path=out)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
