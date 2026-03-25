#!/usr/bin/env python3
"""Compute quality metrics from auto_labeled_dataset.csv; optional golden set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from annotate_common import labeled_dir, load_csv, project_root, write_json, gini_coefficient


def _agreement_pct(a: list[str], b: list[str]) -> float:
    if not a:
        return 0.0
    return 100.0 * float(sum(x == y for x, y in zip(a, b, strict=True)) / len(a))


def _kappa_pair(y_true: list[str], y_pred: list[str]) -> float | None:
    if len(y_true) < 2:
        return None
    try:
        return float(cohen_kappa_score(y_true, y_pred))
    except ValueError:
        return None


def _confidence_block(conf: pd.Series) -> dict:
    c = conf.dropna().astype(float)
    if c.empty:
        return {"mean": None, "median": None, "std": None}
    return {
        "mean": float(c.mean()),
        "median": float(c.median()),
        "std": float(c.std(ddof=0)),
    }


def _class_wise_confidence(df: pd.DataFrame) -> dict[str, float]:
    if "auto_label" not in df.columns or "confidence" not in df.columns:
        return {}
    sub = df.dropna(subset=["auto_label", "confidence"])
    if sub.empty:
        return {}
    return {str(k): float(v) for k, v in sub.groupby(sub["auto_label"].astype(str))["confidence"].mean().items()}


def _threshold_analysis(confidences: np.ndarray, base: float) -> dict:
    out = {"threshold": base, "samples_above": int(np.sum(confidences >= base))}
    gains = {}
    for t in (0.6, 0.5):
        if t != base:
            gains[str(t)] = int(np.sum(confidences >= t))
    out["potential_gain_if_lower"] = gains
    return out


def build_report_md(
    metrics: dict,
    input_csv: str,
    n_samples: int,
    spec_link: str,
) -> str:
    qm = metrics.get("quality_metrics", {})
    ld = metrics.get("label_distribution", {})
    cov = metrics.get("coverage", {})
    lines = [
        "# Отчёт об автоматической разметке данных",
        "",
        "## 1. Общая информация",
        f"- Датасет: `{input_csv}`",
        f"- Количество образцов: {n_samples}",
        "- Модальность: текст",
        f"- Cohen's κ (где применимо): {qm.get('cohens_kappa')}",
        f"- % agreement: {qm.get('percent_agreement')}",
        "",
        "## 2. Качество авторазметки",
        f"- Средняя уверенность: {qm.get('confidence_distribution', {}).get('mean')}",
        f"- Автоматически размечено: {cov.get('auto_labeled')} ({cov.get('total')} всего)",
        f"- Требует ручной проверки: {cov.get('needs_review')}",
        "",
        "## 3. Распределение меток (auto_label)",
        "",
        "| Класс | Количество |",
        "|--------|------------|",
    ]
    for k, v in sorted(ld.items(), key=lambda x: -x[1]):
        lines.append(f"| {k} | {v} |")
    lines.extend(
        [
            "",
            "## 4. Файлы результата",
            f"- Спецификация: `{spec_link}`",
            "- Авторазмеченный датасет: `auto_labeled_dataset.csv`",
            "- Экспорт LabelStudio: `labelstudio_export.json`",
            "- Метрики качества: `quality_metrics.json`",
            "- Очередь ручной проверки: `human_review_queue.csv`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write quality_metrics.json (+ optional report).")
    parser.add_argument(
        "--auto-labeled",
        type=Path,
        default=None,
        help="auto_labeled_dataset.csv (default: data/labeled/auto_labeled_dataset.csv)",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="Optional CSV with columns text + expert_label (or label) for agreement.",
    )
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--write-report", action="store_true", help="Write annotation_report.md")
    args = parser.parse_args()

    root = project_root()
    auto_path = args.auto_labeled or (labeled_dir() / "auto_labeled_dataset.csv")
    if not Path(auto_path).is_absolute():
        auto_path = root / auto_path
    df = load_csv(auto_path)

    confidences = df["confidence"].to_numpy(dtype=float) if "confidence" in df.columns else np.array([])
    has_auto = df["auto_label"].notna() if "auto_label" in df.columns else pd.Series([False] * len(df))
    needs_review = (~has_auto) | (
        df["confidence"] < args.threshold if "confidence" in df.columns else pd.Series([True] * len(df))
    )

    y_true: list[str] = []
    y_pred: list[str] = []
    if args.golden:
        gpath = Path(args.golden)
        if not gpath.is_absolute():
            gpath = root / gpath
        gold = load_csv(gpath)
        expert_col = "expert_label" if "expert_label" in gold.columns else "label"
        if expert_col not in gold.columns:
            raise SystemExit("Golden CSV needs expert_label or label column.")
        if len(gold) == len(df):
            for i in range(len(df)):
                ev = str(gold.iloc[i][expert_col]).strip()
                av = str(df.iloc[i].get("auto_label", "")).strip()
                if ev and ev.lower() != "nan" and av and av.lower() != "nan":
                    y_true.append(ev)
                    y_pred.append(av)
        elif "text" in df.columns and "text" in gold.columns:
            m = df.merge(gold, on="text", how="inner", suffixes=("", "_gold"))
            for _, row in m.iterrows():
                ev = str(row[expert_col]).strip()
                av = str(row.get("auto_label", "")).strip()
                if ev and ev.lower() != "nan" and av and av.lower() != "nan":
                    y_true.append(ev)
                    y_pred.append(av)
        else:
            raise SystemExit(
                "Golden set: use same row count/order as auto_labeled, or include matching `text` column."
            )
    elif "label" in df.columns:
        for _, row in df.iterrows():
            lv = row["label"]
            av = row.get("auto_label", np.nan)
            if pd.notna(lv) and str(lv).strip() and pd.notna(av) and str(av).strip():
                y_true.append(str(lv).strip())
                y_pred.append(str(av).strip())

    kappa = _kappa_pair(y_true, y_pred) if y_true else None
    pct_agree = _agreement_pct(y_true, y_pred) if y_true else None

    auto_series = df["auto_label"].dropna().astype(str) if "auto_label" in df.columns else pd.Series(dtype=str)
    label_dist = auto_series.value_counts().to_dict() if not auto_series.empty else {}
    counts = np.array(list(label_dist.values()), dtype=float) if label_dist else np.array([])

    metrics = {
        "quality_metrics": {
            "cohens_kappa": kappa,
            "percent_agreement": pct_agree,
            "confidence_distribution": _confidence_block(df["confidence"]) if "confidence" in df.columns else {},
            "class_wise_confidence": _class_wise_confidence(df),
            "label_distribution_gini": float(gini_coefficient(counts)) if counts.size else None,
        },
        "label_distribution": {str(k): int(v) for k, v in label_dist.items()},
        "coverage": {
            "auto_labeled": int(has_auto.sum()),
            "needs_review": int(needs_review.sum()),
            "total": len(df),
        },
        "threshold_analysis": _threshold_analysis(confidences, args.threshold) if confidences.size else {},
    }

    out_dir = labeled_dir()
    write_json(out_dir / "quality_metrics.json", metrics)
    print(f"Wrote {out_dir / 'quality_metrics.json'}")

    if args.write_report:
        try:
            inp_rel = str(auto_path.relative_to(root))
        except ValueError:
            inp_rel = str(auto_path)
        md = build_report_md(metrics, inp_rel, len(df), "annotation_specification.md")
        (out_dir / "annotation_report.md").write_text(md, encoding="utf-8")
        print(f"Wrote {out_dir / 'annotation_report.md'}")


if __name__ == "__main__":
    main()
