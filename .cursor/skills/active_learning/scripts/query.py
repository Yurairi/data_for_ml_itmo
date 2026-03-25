#!/usr/bin/env python3
"""Select informative unlabeled samples (entropy, margin, or random)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from al_common import al_dir, load_clf_vec, load_labeled_csv, project_root, query_indices


def main() -> None:
    root = project_root()
    default_al = al_dir(root)
    p = argparse.ArgumentParser(description="AL query: sample selection")
    p.add_argument("--model", type=Path, default=default_al / "current_model.pkl")
    p.add_argument("--vectorizer", type=Path, default=default_al / "vectorizer.pkl")
    p.add_argument(
        "--unlabeled",
        type=Path,
        default=default_al / "unlabeled_pool.csv",
        help="Pool to rank / sample from",
    )
    p.add_argument("--strategy", choices=("entropy", "margin", "random"), default="entropy")
    p.add_argument("-n", "--n-samples", type=int, default=50)
    p.add_argument("--iteration", type=int, default=0)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Default: data/al/iterations/query_results_{iteration}.csv",
    )
    p.add_argument("--out-scores-json", type=Path, default=None)
    args = p.parse_args()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    model_p = resolve(args.model)
    vec_p = resolve(args.vectorizer)
    unlabeled_p = resolve(args.unlabeled)
    clf, vec = load_clf_vec(model_p, vec_p)
    pool = load_labeled_csv(unlabeled_p)

    idx, scores = query_indices(
        clf,
        vec,
        pool,
        strategy=args.strategy,
        n_samples=args.n_samples,
        random_seed=args.random_seed + args.iteration * 10007,
    )

    selected = pool.iloc[idx].copy()
    selected.insert(0, "al_score", scores)
    selected.insert(0, "al_strategy", args.strategy)
    selected.insert(0, "al_iteration", args.iteration)

    if args.out_csv is None:
        out_csv = default_al / "iterations" / f"query_results_{args.iteration}.csv"
    else:
        out_csv = resolve(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_csv, index=True, index_label="source_row_index")
    print(f"Wrote {len(selected)} rows to {out_csv}")

    if args.out_scores_json is None:
        scores_json = default_al / "iterations" / f"query_scores_{args.iteration}.json"
    else:
        scores_json = resolve(args.out_scores_json)
    payload = {
        "strategy": args.strategy,
        "iteration": args.iteration,
        "indices": idx.tolist(),
        "scores": [float(x) if x == x else None for x in scores.tolist()],  # NaN -> None
    }
    scores_json.parent.mkdir(parents=True, exist_ok=True)
    with open(scores_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote scores to {scores_json}")


if __name__ == "__main__":
    main()
