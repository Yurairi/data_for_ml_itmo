#!/usr/bin/env python3
"""Compare cleaning strategies; write comparison_report.md and strategy_rationale.txt."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from clean_common import (
    char_lengths,
    class_balance_score,
    default_input_csv,
    ensure_clean_dirs,
    iqr_bounds,
    load_dataset,
    log_step,
    project_root,
)

STRATEGIES = ("conservative", "aggressive", "intelligent")


def _excess_duplicates(df: pd.DataFrame) -> int:
    return len(df) - len(df.drop_duplicates())


def _partial_text_dup_excess(df: pd.DataFrame) -> int:
    if "text" not in df.columns:
        return 0
    return len(df) - len(df.drop_duplicates(subset=["text"], keep="first"))


def _iqr_outlier_mask(df: pd.DataFrame) -> pd.Series:
    ch = char_lengths(df["text"]).astype(float)
    lo, hi = iqr_bounds(ch.values, 1.5)
    return (ch < lo) | (ch > hi)


def metrics_for(df: pd.DataFrame) -> dict:
    vc = df["label"].fillna("__na__").value_counts()
    ch = char_lengths(df["text"]).astype(float)
    return {
        "n": len(df),
        "class_balance_score": class_balance_score(vc.values.astype(float)),
        "len_std": float(np.nanstd(ch.values)),
        "dup_excess": _excess_duplicates(df),
        "text_dup_excess": _partial_text_dup_excess(df),
        "outliers_iqr": int(_iqr_outlier_mask(df).sum()),
    }


def compare(
    baseline_path: Path,
    cleaned_paths: dict[str, Path],
    report_md: Path,
    rationale_txt: Path,
    default_out: Path | None,
) -> str:
    base = load_dataset(baseline_path)
    m0 = metrics_for(base)
    n0 = max(m0["n"], 1)

    rows = []
    for name in STRATEGIES:
        p = cleaned_paths.get(name)
        if p is None or not p.exists():
            rows.append(
                {
                    "strategy": name,
                    "retention_pct": float("nan"),
                    "class_balance": float("nan"),
                    "length_stability": float("nan"),
                    "outlier_removal_pct": float("nan"),
                    "dup_removal_pct": float("nan"),
                }
            )
            continue
        df = load_dataset(p)
        m1 = metrics_for(df)
        retention = 100.0 * m1["n"] / n0
        len_stab = (m1["len_std"] / m0["len_std"]) if m0["len_std"] > 1e-9 else 1.0
        out_b = m0["outliers_iqr"]
        out_a = m1["outliers_iqr"]
        out_removed = max(0, out_b - out_a)
        out_pct = 100.0 * out_removed / n0
        dup_b = m0["dup_excess"] + m0["text_dup_excess"]
        dup_a = m1["dup_excess"] + m1["text_dup_excess"]
        dup_removed = max(0, dup_b - dup_a)
        dup_pct = 100.0 * dup_removed / n0
        rows.append(
            {
                "strategy": name,
                "retention_pct": retention,
                "class_balance": m1["class_balance_score"],
                "length_stability": len_stab,
                "outlier_removal_pct": out_pct,
                "dup_removal_pct": dup_pct,
            }
        )

    df_rows = pd.DataFrame(rows)
    valid = df_rows.dropna(subset=["retention_pct"])
    best: str | None = None
    if not valid.empty:
        pool = valid[valid["retention_pct"] >= 75.0]
        if pool.empty:
            pool = valid
        pick = pool.sort_values(
            ["class_balance", "retention_pct"],
            ascending=[False, False],
        ).iloc[0]
        best = str(pick["strategy"])

    lines_md = [
        "# Сравнение стратегий чистки",
        "",
        "Метрики относительно **исходного** датасета (baseline).",
        "",
        "| Стратегия | Retention | Class Balance | Length Stability | Outlier Removal | Duplicate Removal |",
        "|-----------|-----------|---------------|------------------|-----------------|-------------------|",
    ]
    for r in rows:
        lines_md.append(
            f"| {r['strategy']} | "
            f"{r['retention_pct']:.1f}% | "
            f"{r['class_balance']:.4f} | "
            f"{r['length_stability']:.4f} | "
            f"{r['outlier_removal_pct']:.1f}% | "
            f"{r['dup_removal_pct']:.1f}% |"
        )
    lines_md.append("")
    lines_md.append(f"**Рекомендуемая стратегия (эвристика):** `{best}`")
    lines_md.append("")
    lines_md.append(
        "- Retention: доля сохранённых строк относительно baseline.\n"
        "- Class Balance: 1 − Gini по частотам классов (выше — равномернее).\n"
        "- Length Stability: std(длина) после / std(длина) до.\n"
        "- Outlier / Duplicate removal: снижение числа IQR-выбросов и избыточных дубликатов относительно baseline, нормированное на N baseline."
    )
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines_md) + "\n", encoding="utf-8")

    winner = best or "intelligent"
    rationale = f"""# Обоснование выбора стратегии: {winner.upper()}

## Контекст задачи
- Тема: текстовая классификация (колонки text / label).
- Цель: обучение модели на очищенных данных.
- Целевая метрика: macro F1 (ориентир для мультикласса).

## Критерии выбора (авто)
- Среди стратегий с retention ≥ 75% выбирается максимальный Class Balance Score, затем retention.
- Если все дают retention < 75%, выбирается лучший баланс без порога.

## Сравнение (см. comparison_report.md)
Таблица метрик сохранена в `data/clean/comparison_report.md`.

## Компромиссы
- **Conservative:** меньше искажений, выше сохранность редких классов, но сильнее страдает баланс.
- **Aggressive:** сильнее режет хвосты и редкие классы (→ other), выше риск потери семантики.
- **Intelligent:** дороже по вычислениям; возможны синтетические/склеенные тексты при SMOTE и усечение по winsorization.

## Рекомендации по пост-обработке
- Проверить редкие классы и ошибки имputation/SMOTE на выборке.
- Модели: LogisticRegression / LinearSVC на TF-IDF; при ресурсах — fine-tune трансформера.

## Итог
Автовыбор: **{winner}** — см. численные метрики в comparison_report.md.
"""
    rationale_txt.write_text(rationale, encoding="utf-8")

    if default_out and best:
        src = cleaned_paths.get(best)
        if src and src.exists():
            shutil.copy2(src, default_out)
            log_step(f"compare_strategies copied default -> {default_out}")

    log_step(f"compare_strategies wrote {report_md} and {rationale_txt}")
    return best or ""


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    p = argparse.ArgumentParser(description="Compare cleaning strategies.")
    p.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Baseline CSV (default: data/clean/backup_original.csv or merged_dataset)",
    )
    p.add_argument("--no-default-copy", action="store_true", help="Do not write cleaned_dataset_default.csv")
    args = p.parse_args(argv)
    root = project_root()
    ensure_clean_dirs()
    base = args.baseline
    if base is None:
        cand = root / "data" / "clean" / "backup_original.csv"
        base = cand if cand.exists() else default_input_csv()
    if not base.is_absolute():
        base = root / base

    cleaned = {
        s: root / "data" / "clean" / f"cleaned_dataset_{s}.csv" for s in STRATEGIES
    }
    report_md = root / "data" / "clean" / "comparison_report.md"
    rationale_txt = root / "data" / "clean" / "strategy_rationale.txt"
    default_out = None if args.no_default_copy else (root / "data" / "clean" / "cleaned_dataset_default.csv")

    best = compare(base, cleaned, report_md, rationale_txt, default_out)
    print(f"Wrote {report_md}, {rationale_txt}")
    if best:
        print(f"Selected strategy: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
