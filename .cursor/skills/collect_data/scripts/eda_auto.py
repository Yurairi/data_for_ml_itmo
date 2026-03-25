#!/usr/bin/env python3
"""SKILL: EDA for data/raw/merged_dataset.csv → stdout + report + figures."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

REQUIRED_COLS = ("text", "label", "source", "collected_at")


def char_word_stats(series, name: str, buf: io.StringIO) -> None:
    s = series.dropna()
    if s.empty:
        buf.write(f"\n{name}: (no data)\n")
        return
    buf.write(f"\n{name} (min/max/mean/median/std):\n")
    buf.write(f"  min={s.min()} max={s.max()} mean={s.mean():.2f} median={s.median():.2f} std={s.std():.2f}\n")


def word_len_series(text_series):
    return text_series.fillna("").astype(str).str.split().str.len()


def save_plots(
    df,
    char_len,
    word_len,
    ts,
    cats,
    labels_char,
    wcats,
    wlabels,
    plots_dir: Path,
    buf: io.StringIO,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )

    def _save(name: str) -> None:
        p = plots_dir / name
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(p)

    # 1) Источники
    fig, ax = plt.subplots()
    vc_src = df["source"].value_counts(dropna=False)
    ax.bar(vc_src.index.astype(str), vc_src.values, color=["#4C72B0", "#DD8452"][: len(vc_src)])
    ax.set_title("Записи по источнику (source)")
    ax.set_ylabel("Количество")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    _save("01_source_counts.png")

    # 2) Топ меток (общий)
    fig, ax = plt.subplots(figsize=(10, max(4, min(24, 0.35 * min(30, df["label"].astype(str).nunique())))))
    vc_lab = df["label"].astype(str).value_counts().head(30)
    y = np.arange(len(vc_lab))
    ax.barh(y, vc_lab.values, color="#55A868")
    ax.set_yticks(y)
    ax.set_yticklabels(vc_lab.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Количество")
    ax.set_title("Топ-30 классов (label)")
    fig.tight_layout()
    _save("02_label_top30.png")

    # 3) Гистограмма длины в символах (до ~99 перцентиля для читаемости)
    hi_c = float(char_len.quantile(0.99)) if len(char_len) else 0
    hi_c = max(hi_c, 1)
    fig, ax = plt.subplots()
    clip = char_len.clip(upper=hi_c * 1.02)
    ax.hist(clip, bins=60, color="#8172B3", edgecolor="white", linewidth=0.5)
    ax.set_title(f"Длина текста (символы), ось X до ~99% ({hi_c:.0f} симв.)")
    ax.set_xlabel("Символов")
    ax.set_ylabel("Частота")
    fig.tight_layout()
    _save("03_char_length_hist.png")

    # 4) Гистограмма длины в словах
    hi_w = float(word_len.quantile(0.99)) if len(word_len) else 0
    hi_w = max(hi_w, 1)
    fig, ax = plt.subplots()
    clip_w = word_len.clip(upper=hi_w * 1.02)
    ax.hist(clip_w, bins=50, color="#CCB974", edgecolor="white", linewidth=0.5)
    ax.set_title(f"Длина текста (слова), ось X до ~99% ({hi_w:.0f} слов)")
    ax.set_xlabel("Слов")
    ax.set_ylabel("Частота")
    fig.tight_layout()
    _save("04_word_length_hist.png")

    # 5) Бины символов
    fig, ax = plt.subplots()
    cvc = cats.value_counts().reindex(labels_char, fill_value=0)
    ax.bar(cvc.index.astype(str), cvc.values, color="#64B5CD")
    ax.set_title("Распределение по длине (символы, бины)")
    ax.set_ylabel("Количество")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    _save("05_char_bins.png")

    # 6) Бины слов
    fig, ax = plt.subplots()
    wvc = wcats.value_counts().reindex(wlabels, fill_value=0)
    ax.bar(wvc.index.astype(str), wvc.values, color="#E59866")
    ax.set_title("Распределение по длине (слова, бины)")
    ax.set_ylabel("Количество")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    _save("06_word_bins.png")

    # 7) Средняя / медиана символов по источнику
    tmp = df.assign(_cl=char_len)
    g = tmp.groupby("source").agg(mean_chars=("_cl", "mean"), median_chars=("_cl", "median"))
    fig, ax = plt.subplots()
    x = np.arange(len(g))
    w = 0.35
    ax.bar(x - w / 2, g["mean_chars"], width=w, label="Среднее", color="#4C72B0")
    ax.bar(x + w / 2, g["median_chars"], width=w, label="Медиана", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(g.index.astype(str))
    ax.set_ylabel("Символов")
    ax.set_title("Длина текста по источнику")
    ax.legend()
    fig.tight_layout()
    _save("07_chars_by_source.png")

    # 8) Временная шкала collected_at (по дням UTC)
    valid = ts.dropna()
    if len(valid) >= 2:
        fig, ax = plt.subplots(figsize=(10, 4))
        per_day = valid.dt.floor("D").value_counts().sort_index()
        ax.plot(per_day.index, per_day.values, marker="o", color="#937860", linewidth=1.5)
        ax.set_title("Записи по дате сбора (collected_at, UTC, по дням)")
        ax.set_ylabel("Количество")
        fig.autofmt_xdate()
        fig.tight_layout()
        _save("08_collected_by_day.png")
    else:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Недостаточно дат для графика", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        _save("08_collected_by_day.png")

    buf.write("\n6. Сохранённые графики\n")
    for p in saved:
        buf.write(f"   {p}\n")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None, help="Project root (default: cwd)")
    parser.add_argument(
        "--merged",
        type=Path,
        default=None,
        help="Merged CSV (default: <root>eda/merged_dataset.csv)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report path (default: <root>eda/eda_report.txt)",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Directory for PNG figures (default: <root>/eda)",
    )
    parser.add_argument("--no-plots", action="store_true", help="Only text report, no figures")
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("error: pip install pandas", file=sys.stderr)
        return 1

    root = (args.project_root or Path.cwd()).resolve()
    merged_path = (args.merged or root / "data" / "raw" / "merged_dataset.csv").resolve()
    report_path = (args.report or root / "data" / "raw" / "eda_report.txt").resolve()
    plots_dir = (args.plots_dir or root / "eda").resolve()

    if not merged_path.is_file():
        print(f"error: missing {merged_path}", file=sys.stderr)
        return 2

    df = pd.read_csv(merged_path, encoding="utf-8")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print(f"error: missing columns {missing}", file=sys.stderr)
        return 3

    buf = io.StringIO()
    buf.write("=== EDA: merged_dataset (SKILL) ===\n\n")

    # 1) General
    buf.write("1. Общая статистика\n")
    buf.write(f"   Всего записей: {len(df)}\n")
    buf.write("   По источникам (source):\n")
    buf.write(df["source"].value_counts(dropna=False).to_string() + "\n")
    ts = pd.to_datetime(df["collected_at"], utc=True, errors="coerce")
    buf.write(f"   Диапазон collected_at (UTC, распознанные): {ts.min()} … {ts.max()}\n")

    # 2) Labels
    buf.write("\n2. Распределение классов (label)\n")
    vc = df["label"].astype(str).value_counts(dropna=False)
    buf.write("   Абсолютные частоты (top 30):\n")
    buf.write(vc.head(30).to_string() + "\n")
    if len(vc) > 30:
        buf.write(f"   … всего уникальных меток: {len(vc)}\n")
    buf.write("\n   Относительные частоты (top 30):\n")
    rel = (vc / len(df)).head(30)
    buf.write(rel.to_string() + "\n")

    buf.write("\n   По источникам:\n")
    for src in sorted(df["source"].dropna().unique()):
        sub = df[df["source"] == src]
        buf.write(f"\n   --- source={src} ({len(sub)} rows) ---\n")
        buf.write(sub["label"].astype(str).value_counts().head(20).to_string() + "\n")

    # 3) Lengths
    char_len = df["text"].fillna("").astype(str).str.len()
    word_len = word_len_series(df["text"])
    buf.write("\n3. Длины текстов\n")
    char_word_stats(char_len, "Символы", buf)
    bins = [0, 100, 500, 1000, float("inf")]
    labels_char = ["0-100", "100-500", "500-1000", "1000+"]
    cats = pd.cut(char_len, bins=bins, labels=labels_char, right=False)
    buf.write("   Символы — бины (0-100, 100-500, 500-1000, 1000+):\n")
    buf.write("   " + cats.value_counts().reindex(labels_char, fill_value=0).to_string() + "\n")

    char_word_stats(word_len, "Слова", buf)
    wbins = [0, 20, 50, 100, float("inf")]
    wlabels = ["0-20", "20-50", "50-100", "100+"]
    wcats = pd.cut(word_len, bins=wbins, labels=wlabels, right=False)
    buf.write(f"   Слова — бины (доп.): {wcats.value_counts().reindex(wlabels, fill_value=0).to_dict()}\n")

    # 4) Compare sources
    buf.write("\n4. Сравнение источников\n")
    tmp = df.assign(_cl=char_len, _wl=word_len)
    g = tmp.groupby("source").agg(mean_chars=("_cl", "mean"), median_chars=("_cl", "median"))
    buf.write(g.to_string() + "\n")

    buf.write("\n   Дисбаланс классов (entropy proxy — число классов / доля топ-1):\n")
    for src in sorted(df["source"].dropna().unique()):
        sub = df[df["source"] == src]["label"].astype(str)
        vc_s = sub.value_counts()
        top1 = vc_s.iloc[0] / len(sub) if len(sub) else 0
        buf.write(f"   {src}: уникальных меток={len(vc_s)}, доля самого частого класса={top1:.3f}\n")

    set_by_src: dict[str, set[str]] = {}
    for src in df["source"].dropna().unique():
        set_by_src[str(src)] = set(df.loc[df["source"] == src, "label"].astype(str).unique())
    keys = list(set_by_src.keys())
    if len(keys) >= 2:
        a, b = keys[0], keys[1]
        inter = set_by_src[a] & set_by_src[b]
        buf.write(f"\n   Пересечение меток ({a} ∩ {b}): {len(inter)} общих\n")
        buf.write(f"   Примеры: {sorted(list(inter))[:25]}\n")

    # 5) Anomalies
    buf.write("\n5. Выбросы и аномалии\n")
    empty = (df["text"].fillna("").astype(str).str.strip() == "").sum()
    buf.write(f"   Пустые тексты: {empty}\n")
    bad_label = df["label"].isna() | (df["label"].astype(str).str.strip() == "")
    buf.write(f"   Пустые/NaN метки: {int(bad_label.sum())}\n")
    hi = char_len.quantile(0.999)
    extreme = int((char_len > hi).sum())
    buf.write(f"   Экстремально длинные (>{hi:.0f} симв., top 0.1% порог): {extreme}\n")

    if not args.no_plots:
        try:
            save_plots(df, char_len, word_len, ts, cats, labels_char, wcats, wlabels, plots_dir, buf)
        except ImportError:
            print("warning: pip install matplotlib numpy — графики пропущены", file=sys.stderr)
        except Exception as e:
            print(f"warning: графики не сохранены: {e}", file=sys.stderr)

    report = buf.getvalue()
    print(report, end="")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"Report saved → {report_path}", file=sys.stderr)
    if not args.no_plots:
        print(f"Figures dir → {plots_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
