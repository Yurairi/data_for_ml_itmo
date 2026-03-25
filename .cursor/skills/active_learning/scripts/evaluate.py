#!/usr/bin/env python3
"""Evaluate current AL model on a fixed test set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import numpy as np

from al_common import al_dir, evaluate_clf, load_clf_vec, load_labeled_csv, project_root, write_json


def _plot_confusion(cm: list[list[int]], labels: list[str], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="black", fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    root = project_root()
    default_al = al_dir(root)
    p = argparse.ArgumentParser(description="AL evaluate: test metrics")
    p.add_argument("--model", type=Path, default=default_al / "current_model.pkl")
    p.add_argument("--vectorizer", type=Path, default=default_al / "vectorizer.pkl")
    p.add_argument("--test", type=Path, default=default_al / "test_set.csv")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--iteration", type=int, default=0)
    p.add_argument("--plot-cm", action="store_true", help="Save confusion matrix PNG next to metrics JSON")
    args = p.parse_args()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    clf, vec = load_clf_vec(resolve(args.model), resolve(args.vectorizer))
    test_df = load_labeled_csv(resolve(args.test))
    metrics = evaluate_clf(clf, vec, test_df)

    out_json = args.out_json
    if out_json is None:
        out_json = default_al / "iterations" / f"metrics_iter_{args.iteration}.json"
    else:
        out_json = resolve(out_json)

    write_json(out_json, metrics)
    print(f"Wrote metrics to {out_json}")
    print(
        f"accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f} "
        f"precision_macro={metrics['precision_macro']:.4f} recall_macro={metrics['recall_macro']:.4f}"
    )

    if args.plot_cm:
        cm = np.array(metrics["confusion_matrix"])
        labels = metrics.get("confusion_matrix_labels") or []
        cm_path = out_json.with_name(out_json.stem + "_confusion_matrix.png")
        _plot_confusion(cm, labels, cm_path)
        print(f"Wrote {cm_path}")


if __name__ == "__main__":
    main()
