#!/usr/bin/env python3
"""Build annotation_specification.json and .md from the cleaned dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from annotate_common import (
    default_input_path,
    labeled_dir,
    load_csv,
    project_root,
    ensure_text_column,
    write_json,
)


def _norm_label(s: object) -> str:
    t = str(s).strip()
    if not t or t.lower() in ("nan", "none", ""):
        return ""
    return t


def _top_tfidf_terms(texts: list[str], k: int = 8) -> list[str]:
    if not texts:
        return []
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1, max_df=0.95)
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return []
    feats = np.array(vec.get_feature_names_out())
    mean = np.asarray(X.mean(axis=0)).ravel()
    idx = np.argsort(mean)[::-1][:k]
    return [str(feats[i]) for i in idx if mean[i] > 0]


def _build_class_entry(
    name: str,
    df: pd.DataFrame,
    text_column: str,
    examples_per_side: int,
) -> dict:
    key = "_norm_label" if "_norm_label" in df.columns else "label"
    pos = df[df[key].astype(str) == name][text_column].dropna().astype(str)
    pos_list = [t for t in pos.tolist() if t.strip()]
    pos_sample = pos_list[: max(examples_per_side * 2, 5)]

    neg_pool = df[df[key].astype(str) != name][text_column].dropna().astype(str)
    neg_list = [t for t in neg_pool.tolist() if t.strip()]
    neg_sample = neg_list[:examples_per_side * 2]

    terms = _top_tfidf_terms(pos_list[:500])
    terms_s = ", ".join(terms[:6]) if terms else "(no stable keywords)"

    definition = (
        f"Класс «{name}»: тексты, относящиеся к этой теме по смыслу. "
        f"Характерные маркеры (TF-IDF по обучающей выборке): {terms_s}."
    )
    criteria = [
        f"Текст в основном про тему «{name}»",
        "Доминирующий смысл совпадает с определением класса",
    ]
    if terms:
        criteria.append(f"Часто встречаются термины: {', '.join(terms[:4])}")

    sorted_pos = sorted(pos_list, key=len)
    edge_cases = []
    if sorted_pos:
        edge_cases.append(sorted_pos[len(sorted_pos) // 4])
        edge_cases.append(sorted_pos[3 * len(sorted_pos) // 4])
    edge_cases = [e[:500] for e in edge_cases if e][:3]

    positive_examples = pos_sample[: max(3, examples_per_side)]
    negative_examples = neg_sample[: max(3, examples_per_side)]

    return {
        "name": name,
        "definition": definition,
        "criteria": criteria,
        "positive_examples": positive_examples[:5],
        "negative_examples": negative_examples[:5],
        "edge_cases": edge_cases or ["(add manually after review)"],
    }


def specification_to_markdown(spec: dict) -> str:
    lines = [
        "# Спецификация разметки",
        "",
        f"**Задача:** {spec.get('task', '')}",
        f"**Описание:** {spec.get('description', '')}",
        f"**Модальность:** {spec.get('modality', 'text')}",
        "",
        "## Классы",
        "",
    ]
    for c in spec.get("classes", []):
        lines.append(f"### {c.get('name', '')}")
        lines.append("")
        lines.append(c.get("definition", ""))
        lines.append("")
        lines.append("**Критерии:**")
        for cr in c.get("criteria", []):
            lines.append(f"- {cr}")
        lines.append("")
        lines.append("**Положительные примеры:**")
        for ex in c.get("positive_examples", []):
            lines.append(f"- {ex[:400]}")
        lines.append("")
        lines.append("**Отрицательные примеры:**")
        for ex in c.get("negative_examples", []):
            lines.append(f"- {ex[:400]}")
        lines.append("")
        lines.append("**Граничные случаи:**")
        for ex in c.get("edge_cases", []):
            lines.append(f"- {ex[:400]}")
        lines.append("")
    lines.append("## Инструкция для аннотатора")
    lines.append("")
    lines.append(spec.get("annotation_guidelines", ""))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate annotation specification JSON + MD.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=f"CSV input (default: {default_input_path()})",
    )
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--examples-per-class", type=int, default=4)
    parser.add_argument(
        "--labels",
        default="",
        help="Comma-separated class names when column label is empty (zero-shot prep).",
    )
    args = parser.parse_args()

    inp = Path(args.input) if args.input else default_input_path()
    root = project_root()
    if not inp.is_absolute():
        inp = root / inp

    df = load_csv(inp)
    ensure_text_column(df, args.text_column)

    if "label" not in df.columns:
        df["label"] = np.nan

    raw_labels = [_norm_label(x) for x in df["label"].tolist()]
    df["_norm_label"] = raw_labels
    unique = sorted({x for x in raw_labels if x})

    if not unique and args.labels.strip():
        unique = [s.strip() for s in args.labels.split(",") if s.strip()]

    if not unique:
        raise SystemExit(
            "No labels found. Add a non-empty 'label' column or pass --labels class_a,class_b,..."
        )

    classes = [
        _build_class_entry(name, df, args.text_column, args.examples_per_class)
        for name in unique
    ]

    try:
        source_dataset = str(inp.relative_to(root))
    except ValueError:
        source_dataset = str(inp)

    spec = {
        "task": "multiclass_text_classification",
        "description": f"Классификация текстов по меткам: {', '.join(unique)}",
        "modality": "text",
        "source_dataset": source_dataset,
        "classes": classes,
        "annotation_guidelines": (
            "1) Прочитайте текст целиком.\n"
            "2) Выберите один класс, который лучше всего отражает основную тему.\n"
            "3) При смешанных темах выбирайте класс доминирующей темы.\n"
            "4) Ошибки: поспешный выбор по одному ключевому слову; игнорирование контекста.\n"
            "5) Спорные случаи: отмечайте в LabelStudio комментарием или оставляйте для обсуждения."
        ),
    }

    out_dir = labeled_dir()
    json_path = out_dir / "annotation_specification.json"
    md_path = out_dir / "annotation_specification.md"
    write_json(json_path, spec)
    md_path.write_text(specification_to_markdown(spec), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
