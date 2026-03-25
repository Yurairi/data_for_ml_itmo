#!/usr/bin/env python3
"""Full active learning loop: init split, per-strategy fit/query/eval, summary + report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import joblib
import pandas as pd

from al_common import (
    al_dir,
    ensure_out_dir,
    evaluate_clf,
    fit_tfidf_lr,
    initialize_al_split,
    load_labeled_csv,
    project_root,
    query_indices,
    save_model_artifacts,
    write_json,
)
from report import run_report


def _compact_metrics(m: dict) -> dict:
    keys = (
        "accuracy",
        "f1_macro",
        "precision_macro",
        "recall_macro",
        "f1_weighted",
    )
    return {k: m[k] for k in keys if k in m}


def main() -> None:
    root = project_root()
    default_al = al_dir(root)
    p = argparse.ArgumentParser(description="AL full cycle")
    p.add_argument(
        "--dataset",
        type=Path,
        default=root / "data/labeled/auto_labeled_dataset.csv",
    )
    p.add_argument("--initial", type=int, default=50, dest="initial_labeled")
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--step", type=int, default=50, dest="samples_per_iteration")
    p.add_argument(
        "--strategies",
        nargs="+",
        default=["entropy", "margin", "random"],
    )
    p.add_argument("--test-split", type=float, default=0.2, dest="test_split")
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=default_al)
    p.add_argument("--target-metric", default="f1_macro")
    p.add_argument("--target-value", type=float, default=0.75)
    args = p.parse_args()

    dataset_path = args.dataset if args.dataset.is_absolute() else root / args.dataset
    out = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    ensure_out_dir(out)
    it_dir = out / "iterations"
    it_dir.mkdir(parents=True, exist_ok=True)

    df = load_labeled_csv(dataset_path)
    try:
        ds_rel = str(dataset_path.relative_to(root))
    except ValueError:
        ds_rel = str(dataset_path)
    cfg = {
        "experiment_name": "active_learning_experiment",
        "dataset": ds_rel,
        "test_split": args.test_split,
        "initial_labeled": args.initial_labeled,
        "iterations": args.iterations,
        "samples_per_iteration": args.samples_per_iteration,
        "strategies": args.strategies,
        "model_type": "logistic_regression",
        "feature_extraction": "tfidf",
        "random_seed": args.random_seed,
        "target_metric": args.target_metric,
    }
    write_json(out / "al_config.json", cfg)

    labeled_init, unlabeled_init, test_df = initialize_al_split(
        df,
        test_size=args.test_split,
        initial_labeled=args.initial_labeled,
        random_state=args.random_seed,
        out_dir=out,
    )
    test_df.to_csv(out / "test_set.csv", index=False)
    labeled_init.to_csv(out / "labeled_pool_current.csv", index=False)

    summary: dict[str, list[dict]] = {s: [] for s in args.strategies}
    initial_saved = False

    for strategy in args.strategies:
        labeled = pd.read_csv(out / "labeled_pool_initial.csv", encoding="utf-8")
        labeled["text"] = labeled["text"].astype(str)
        labeled["label"] = labeled["label"].astype(str)
        unlabeled = pd.read_csv(out / "unlabeled_pool.csv", encoding="utf-8")
        unlabeled["text"] = unlabeled["text"].astype(str)
        unlabeled["label"] = unlabeled["label"].astype(str)

        for al_round in range(args.iterations + 1):
            clf, vec = fit_tfidf_lr(labeled, random_state=args.random_seed)
            if not initial_saved and al_round == 0:
                save_model_artifacts(
                    clf,
                    vec,
                    model_path=out / "initial_model.pkl",
                    vectorizer_path=out / "vectorizer_initial.pkl",
                    metadata_path=out / "model_metadata_initial.json",
                    extra_meta={"stage": "initial", "n_labeled": len(labeled)},
                )
                initial_saved = True

            save_model_artifacts(
                clf,
                vec,
                model_path=it_dir / f"model__{strategy}__iter_{al_round}.pkl",
                vectorizer_path=it_dir / f"vectorizer__{strategy}__iter_{al_round}.pkl",
                metadata_path=it_dir / f"model_metadata__{strategy}__iter_{al_round}.json",
                extra_meta={
                    "strategy": strategy,
                    "iteration": al_round,
                    "n_labeled": len(labeled),
                },
            )
            save_model_artifacts(
                clf,
                vec,
                model_path=out / "current_model.pkl",
                vectorizer_path=out / "vectorizer.pkl",
                metadata_path=out / "model_metadata.json",
                extra_meta={"strategy": strategy, "iteration": al_round},
            )

            metrics = evaluate_clf(clf, vec, test_df)
            row = {
                **_compact_metrics(metrics),
                "n_labeled": len(labeled),
                "iteration": al_round,
                "strategy": strategy,
            }
            summary[strategy].append(row)
            write_json(it_dir / f"metrics__{strategy}__iter_{al_round}.json", metrics)

            if al_round >= args.iterations:
                break

            idx, scores = query_indices(
                clf,
                vec,
                unlabeled,
                strategy=strategy,
                n_samples=args.samples_per_iteration,
                random_seed=args.random_seed + al_round * 10007,
            )
            if len(idx) == 0:
                break
            picked = unlabeled.iloc[idx].copy()
            picked.insert(0, "al_score", scores)
            picked.insert(0, "al_strategy", strategy)
            picked.insert(0, "al_round", al_round)
            picked.to_csv(it_dir / f"query_results__{strategy}__iter_{al_round}.csv", index=True)

            labeled = pd.concat([labeled, picked.drop(columns=["al_round", "al_strategy", "al_score"], errors="ignore")], ignore_index=True)
            unlabeled = unlabeled.drop(unlabeled.index[idx]).reset_index(drop=True)

        joblib.dump(
            {"classifier": clf, "vectorizer": vec},
            it_dir / f"bundle__{strategy}__final.pkl",
        )

    write_json(out / "metrics_summary.json", summary)

    best_strategy = None
    best_f1 = -1.0
    for s in args.strategies:
        last = summary[s][-1]
        if last["f1_macro"] > best_f1:
            best_f1 = last["f1_macro"]
            best_strategy = s

    if best_strategy:
        b = joblib.load(it_dir / f"bundle__{best_strategy}__final.pkl")
        joblib.dump(b["classifier"], out / "final_model.pkl")
        joblib.dump(b["vectorizer"], out / "final_vectorizer.pkl")

    run_report(
        out / "metrics_summary.json",
        out,
        target_metric=args.target_metric,
        target_value=args.target_value,
    )

    try:
        out_rel = str(out.relative_to(root))
    except ValueError:
        out_rel = str(out)
    final_md = out / "FINAL_REPORT.md"
    final_md.write_text(
        "\n".join(
            [
                "# Отчёт об эксперименте активного обучения (автогенерация)",
                "",
                f"- Датасет: `{cfg['dataset']}`",
                f"- Стратегии: {', '.join(args.strategies)}",
                f"- Начальный пул: {args.initial_labeled}, итераций запроса: {args.iterations}, шаг: {args.samples_per_iteration}",
                f"- Лучшая стратегия по финальному F1 (macro): **{best_strategy}** ({best_f1:.4f})",
                "",
                "## Файлы",
                "",
                f"- Сводка метрик: `{out_rel}/metrics_summary.json`",
                f"- Кривые: `{out_rel}/learning_curves/`",
                f"- Экономия данных: `efficiency_report.md`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Done. Summary: {out / 'metrics_summary.json'}")
    print(f"Final model (best {best_strategy}): {out / 'final_model.pkl'}")


if __name__ == "__main__":
    main()
